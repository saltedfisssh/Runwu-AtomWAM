"""World-Action Model (WAM) neural backbone and checkpoint loader for Runwu-AtomWAM."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

# Re-export decoupled history & codec helpers so callers importing from `wam_backbone` remain compatible.
from .codecs import (
    ACTIVE_ACTION_INDICES,
    GRIPPER_INDICES,
    QUESTION,
    TEXT_LAYOUT,
    BoundedLRU,
    LinearNormalizer,
    SingleFieldLinearNormalizer,
    VLMPromptCodec,
    build_vlm_messages,
    clean_text,
    collate_vlm,
    compose_robodojo_rgb_mosaic,
    convert_normalized_gripper_semantics,
    load_dataset_stats_from_json,
    resize_mosaic_for_vae,
    save_dataset_stats_to_json,
    scatter_action_dims,
)
from .history import (
    HISTORY_SCHEDULE_MS20,
    HISTORY_SCHEDULE_T0_FULLRES,
    MS_REL_BINS_SEC,
    NUM_HISTORY_SLOTS,
    RAW_FPS,
    SLOT0_DEFAULT_MAX_JITTER_FRAMES,
    SLOT0_MIN_T_FRAMES,
    SLOT0_ROPE_TIME,
    VLM_ANCHOR_MIN_GAP_FRAMES,
    VLM_REL_OFFSETS_SEC,
    Episode,
    MSDenseHistorySampler,
    MSVLMHistorySampler,
    eval_dit_history_indices,
    eval_vlm_history_indices,
    ms_bins_sec_to_frames,
    ms_history20_t0_fullres_metadata,
)

logger = logging.getLogger(__name__)

_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# --------------------------------------------------------------------------- neural network modules


class ActionPatchModel(nn.Module):
    def __init__(self, transformer: Any, action_dim: int = 80, state_dim: int = 80, action_scale: float = 1.0):
        super().__init__()
        self.transformer = transformer
        self.proprio_encoder = nn.Linear(
            state_dim,
            transformer.config.joint_attention_dim,
            dtype=next(transformer.parameters()).dtype,
        )
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.repeats = 128 // action_dim

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        repeated = action.repeat_interleave(self.repeats, dim=-1) * self.action_scale
        return F.pad(repeated, (0, 128 - repeated.shape[-1]))

    def decode_action(self, tokens: torch.Tensor) -> torch.Tensor:
        used = tokens[..., : self.action_dim * self.repeats]
        return used.unflatten(-1, (self.action_dim, self.repeats)).mean(-1) / self.action_scale

    def pack_state(self, context: torch.Tensor, text_mask: torch.Tensor, state: torch.Tensor):
        batch, length, dim = context.shape
        counts = text_mask.sum(1)
        valid_rank = text_mask.long().cumsum(1) - 1
        invalid_rank = (~text_mask).long().cumsum(1) - 1
        destinations = torch.where(text_mask, valid_rank, counts[:, None] + 1 + invalid_rank)
        packed = context.new_zeros(batch, length + 1, dim)
        packed.scatter_(1, destinations[..., None].expand(batch, length, dim), context)
        packed[torch.arange(batch, device=context.device), counts] = self.proprio_encoder(state)
        mask = torch.arange(length + 1, device=context.device)[None] <= counts[:, None]
        return packed, mask

    @staticmethod
    def attention_mask(text_mask: torch.Tensor, condition_length: int, noisy_length: int, condition_image_mask: torch.Tensor):
        batch, text_length = text_mask.shape
        prefix = text_length + condition_length
        total = prefix + noisy_length
        mask = torch.ones(batch, 1, total, total, dtype=torch.bool, device=text_mask.device)
        mask[:, :, :prefix, prefix:] = False
        mask[:, :, :, :text_length] &= text_mask[:, None, None, :]
        mask[:, :, :, text_length:prefix] &= condition_image_mask[:, None, None, :]
        return mask

    @staticmethod
    def image_ids(height: int, width: int, time: float, device: torch.device | str) -> torch.Tensor:
        ids = torch.zeros(height, width, 4, device=device)
        ids[..., 0] = time
        ids[..., 1] = torch.arange(height, device=device)[:, None]
        ids[..., 2] = torch.arange(width, device=device)[None, :]
        return ids.reshape(-1, 4)

    def forward(
        self,
        reference: torch.Tensor,
        noisy_image: torch.Tensor,
        noisy_action: torch.Tensor,
        context: torch.Tensor,
        text_mask: torch.Tensor,
        state: torch.Tensor,
        timestep: torch.Tensor,
        *,
        reference_ids: torch.Tensor,
        target_ids: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        horizon = noisy_action.shape[1]
        action_ids = reference_ids.new_zeros(horizon, 4)
        action_ids[:, 0] = 20
        action_ids[:, 3] = torch.arange(horizon, device=reference.device)
        image_ids = torch.cat([reference_ids, target_ids, action_ids])

        context, text_mask = self.pack_state(context, text_mask, state)
        text_ids = image_ids.new_zeros(context.shape[1], 4)
        text_ids[:, 3] = torch.arange(context.shape[1], device=reference.device)

        clean_length = reference.shape[1]
        mask = self.attention_mask(text_mask, clean_length, noisy_image.shape[1] + horizon, condition_mask)
        prediction = self.transformer(
            hidden_states=torch.cat([reference, noisy_image, self.encode_action(noisy_action)], dim=1),
            encoder_hidden_states=context,
            timestep=timestep / 1000,
            img_ids=image_ids,
            txt_ids=text_ids,
            joint_attention_kwargs={"attention_mask": mask},
            return_dict=False,
        )[0]
        end = clean_length + noisy_image.shape[1]
        return prediction[:, clean_length:end], self.decode_action(prediction[:, end:])


class VideoVAE(nn.Module):
    def __init__(self, vae: Any):
        super().__init__()
        self.vae = vae
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """[B, 3, T, H, W] in [-1, 1] -> [B, 128, T, H/16, W/16]."""
        from diffusers import Flux2KleinPipeline

        batch, _, frames, height, width = video.shape
        images = video.permute(0, 2, 1, 3, 4).reshape(batch * frames, 3, height, width)
        images = images.to(device=self.vae.device, dtype=self.vae.dtype)
        latent = Flux2KleinPipeline._patchify_latents(self.vae.encode(images).latent_dist.mode())
        latent = F.batch_norm(
            latent,
            self.vae.bn.running_mean,
            self.vae.bn.running_var,
            training=False,
            eps=self.vae.config.batch_norm_eps,
        )
        return latent.unflatten(0, (batch, frames)).permute(0, 2, 1, 3, 4)


class LoRALinear(nn.Module):
    """Pure-PyTorch FP32 LoRA linear wrapper (independent of external peft version)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features, dtype=torch.float32, device=base.weight.device),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device),
            requires_grad=False,
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        return (base_out.to(update.dtype) + update).to(x.dtype)


class VLPromptEncoder(nn.Module):
    """History + current frame + instruction Qwen3-VL feature encoder for the FLUX.2 text stream."""

    def __init__(
        self,
        vl_path: str | Path,
        *,
        qwen_layers: Sequence[int] = (9, 18, 27),
        summary_layers: Sequence[int] = (18, 27, 36),
        lora_rank: int = 64,
        lora_alpha: float = 128.0,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        vl_str = str(vl_path)
        local_only = Path(vl_str).expanduser().is_dir()
        self.processor = AutoProcessor.from_pretrained(vl_str, local_files_only=local_only)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))

        full = Qwen3VLForConditionalGeneration.from_pretrained(
            vl_str,
            dtype=torch_dtype,
            attn_implementation=attn_implementation,
            local_files_only=local_only,
        )
        full.requires_grad_(False)

        self.lora_modules: dict[str, LoRALinear] = {}
        for idx, layer in enumerate(full.model.language_model.layers):
            for parent_name, parent in list(layer.named_modules()):
                for child_name, child in list(parent.named_children()):
                    if child_name in _LORA_TARGETS and isinstance(child, nn.Linear):
                        wrapped = LoRALinear(child, int(lora_rank), float(lora_alpha))
                        setattr(parent, child_name, wrapped)
                        key = f"layers.{idx}.{parent_name}.{child_name}" if parent_name else f"layers.{idx}.{child_name}"
                        self.lora_modules[key] = wrapped

        self.vl_model = full.to(device).eval()
        self.qwen_layers = tuple(int(k) for k in qwen_layers)
        self.summary_layers = tuple(int(k) for k in summary_layers)
        self.text_layout = TEXT_LAYOUT
        self.device = device
        self.torch_dtype = torch_dtype

    @property
    def vl(self) -> Any:
        return self.vl_model.model

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, mod in self.lora_modules.items():
            out[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float32).clone()
            out[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float32).clone()
        return out

    def enable_lora_training(self, *, init_if_zero: bool = True) -> list[nn.Parameter]:
        """Freeze base Qwen3-VL weights and enable gradients on FP32 LoRA parameters only."""
        self.vl_model.requires_grad_(False)
        params: list[nn.Parameter] = []
        has_nonzero = any(
            float(mod.lora_A.detach().abs().max().item()) > 0.0
            or float(mod.lora_B.detach().abs().max().item()) > 0.0
            for mod in self.lora_modules.values()
        )
        for mod in self.lora_modules.values():
            if init_if_zero and not has_nonzero:
                nn.init.kaiming_uniform_(mod.lora_A, a=5.0**0.5)
                nn.init.zeros_(mod.lora_B)
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        return params

    def load_lora_weights(self, adapters: dict[str, torch.Tensor]) -> int:
        expected: dict[str, nn.Parameter] = {}
        for name, mod in self.lora_modules.items():
            expected[f"{name}.lora_A"] = mod.lora_A
            expected[f"{name}.lora_B"] = mod.lora_B
        if set(adapters) != set(expected):
            raise ValueError(
                f"Prepared VLM adapter keys do not match encoder: got {len(adapters)}, expected {len(expected)}"
            )
        with torch.no_grad():
            for key, param in expected.items():
                val = adapters[key]
                if val.dtype != torch.float32 or val.shape != param.shape or not torch.isfinite(val).all():
                    raise ValueError(f"Invalid VLM adapter tensor: {key}")
                param.copy_(val.to(device=param.device, dtype=param.dtype))
        return len(adapters)

    def _image_token_counts(self, grid: torch.Tensor) -> list[int]:
        return ((grid[:, 0] * grid[:, 1] * grid[:, 2]) // (self.merge_size**2)).tolist()

    def _pool_history(self, feats: torch.Tensor, vb: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.merge_size
        chunks = list(feats.split(self._image_token_counts(vb["image_grid_thw"]), dim=0))
        is_hist = vb["image_is_hist"].tolist()
        hist_idx = [i for i, h in enumerate(is_hist) if h]
        if not hist_idx:
            return feats
        g_act = vb["image_grid_thw"].tolist()
        g_llm = vb["image_grid_thw_llm"].tolist()
        ref_act, ref_llm = g_act[hist_idx[0]], g_llm[hist_idx[0]]
        t, h_dim, w_dim = ref_act[0], ref_act[1] // m, ref_act[2] // m
        th, tw = ref_llm[1] // m, ref_llm[2] // m
        x = torch.stack([chunks[i] for i in hist_idx], dim=0)
        n, _, d = x.shape
        x = x.reshape(n * t, h_dim, w_dim, d).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x.float(), (th, tw)).to(feats.dtype)
        x = x.permute(0, 2, 3, 1).reshape(n, t * th * tw, d)
        for j, i in enumerate(hist_idx):
            chunks[i] = x[j]
        return torch.cat(chunks, dim=0)

    def _gather_text(self, hs: tuple[torch.Tensor, ...], vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        pos = vb["instr_pos"]
        valid = pos >= 0
        feats = torch.cat([hs[k] for k in self.qwen_layers], dim=-1)
        text = torch.gather(feats, 1, pos.clamp(min=0).unsqueeze(-1).expand(-1, -1, feats.shape[-1]))
        text = text * valid.unsqueeze(-1).to(text.dtype)
        batch = int(pos.shape[0])
        last = (vb["prompt_len"] - 1).clamp(min=0).to(pos.device)
        rows = torch.arange(batch, device=pos.device)
        summary = torch.cat([hs[k][rows, last] for k in self.summary_layers], dim=-1)
        text = torch.cat([text, summary.unsqueeze(1).to(text.dtype)], dim=1)
        valid = torch.cat([valid, torch.ones(batch, 1, dtype=torch.bool, device=pos.device)], dim=1)
        return text, valid

    def _forward_vlm_impl(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        vl = self.vl
        input_ids, attention_mask = vb["input_ids"], vb["attention_mask"]
        with torch.no_grad():
            inputs_embeds = vl.get_input_embeddings()(input_ids)
            vision = vl.get_image_features(vb["pixel_values"].to(vl.dtype), vb["image_grid_thw"])
            if hasattr(vision, "pooler_output"):
                image_embeds, deepstack = vision.pooler_output, vision.deepstack_features
            else:
                image_embeds, deepstack = vision[0], vision[1]
            if isinstance(image_embeds, (list, tuple)):
                image_embeds = torch.cat(list(image_embeds), dim=0)
            image_embeds = self._pool_history(image_embeds, vb)
            if deepstack is not None:
                deepstack = [
                    self._pool_history(torch.cat(list(d), 0) if isinstance(d, (list, tuple)) else d, vb)
                    for d in deepstack
                ]
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = vl.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            visual_pos_masks = image_mask[..., 0]
            position_ids, _ = vl.get_rope_index(
                input_ids,
                mm_token_type_ids=vb["mm_token_type_ids"],
                image_grid_thw=vb["image_grid_thw_llm"],
                video_grid_thw=None,
                attention_mask=attention_mask,
            )
            cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        if torch.is_grad_enabled():
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)
        out = vl.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack,
            output_hidden_states=True,
        )
        text, valid = self._gather_text(out.hidden_states, vb)
        return text.to(self.torch_dtype), valid

    @torch.no_grad()
    def forward_vlm(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_vlm_impl(vb)

    def forward_vlm_trainable(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_vlm_impl(vb)


# --------------------------------------------------------------------------- shared Full-Res t=0 encoder (train & infer)


def build_t0_fullres_history_ids(
    action_patch_model: ActionPatchModel,
    height: int,
    width: int,
    device: torch.device | str,
    num_slots: int = NUM_HISTORY_SLOTS,
) -> torch.Tensor:
    """4D RoPE IDs for `[slot0_fullres (H/16 * W/16 @ -20.0), slots 1..19 (19 * 16 @ -19..-1)]`."""
    if num_slots != NUM_HISTORY_SLOTS:
        raise ValueError(f"Expected {NUM_HISTORY_SLOTS} history slots, got {num_slots}")
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"Video size {(height, width)} must be divisible by 16")
    h_lat, w_lat = height // 16, width // 16
    slot0_ids = action_patch_model.image_ids(h_lat, w_lat, SLOT0_ROPE_TIME, device)
    rest_ids = torch.cat(
        [action_patch_model.image_ids(4, 4, float(slot - num_slots), device) for slot in range(1, num_slots)],
        dim=0,
    )
    return torch.cat([slot0_ids, rest_ids], dim=0)


def encode_history_t0_fullres(
    vae: VideoVAE,
    action_patch_model: ActionPatchModel,
    history: torch.Tensor,
    valid: torch.Tensor,
    height: int,
    width: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode 20-slot DiT history with FULL-RESOLUTION Slot 0 (`t=0`) + 4x4 pooled Slots 1..19.

    Shared verbatim between training (`train_wam.py`) and inference (`policy.py`):
      - `hist_tokens`: `[B, (H/16)*(W/16) + 19*16, 128]` (`[B, 664, 128]` for `320x288`)
      - `hist_ids`:    `[(H/16)*(W/16) + 19*16, 4]`       (`[664, 4]` for `320x288`)
      - `hist_mask`:   `[B, (H/16)*(W/16) + 19*16]` bool  (`[B, 664]` for `320x288`)
    """
    b = int(history.shape[0])
    if history.shape != (b, NUM_HISTORY_SLOTS, 3, height, width):
        raise ValueError(f"Unexpected history shape {tuple(history.shape)}, expected {(b, NUM_HISTORY_SLOTS, 3, height, width)}")
    if valid.shape != (b, NUM_HISTORY_SLOTS):
        raise ValueError(f"Unexpected history_valid_mask shape {tuple(valid.shape)}, expected {(b, NUM_HISTORY_SLOTS)}")
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"Video size {(height, width)} must be divisible by 16")

    h_lat, w_lat = height // 16, width // 16
    n_full = h_lat * w_lat
    valid_bool = valid.to(device=device, dtype=torch.bool)

    # 1. Slot 0 (`t=0`): Full-resolution VideoVAE latents (zero spatial pooling).
    slot0_tokens = history.new_zeros(b, n_full, 128)
    valid0 = valid_bool[:, 0]
    if bool(valid0.any().item()):
        sel0 = history[:, 0][valid0]
        enc0: list[torch.Tensor] = []
        for start in range(0, len(sel0), 16):
            lat0 = vae.encode(sel0[start : start + 16].unsqueeze(2))[:, :, 0]
            enc0.append(lat0.flatten(2).transpose(1, 2))
        slot0_tokens[valid0] = torch.cat(enc0, dim=0).to(slot0_tokens.dtype)
    slot0_mask = valid_bool[:, 0:1].repeat_interleave(n_full, dim=1)

    # 2. Slots 1..19 (`52s -> 1s`): 4x4 adaptive average pooling -> 19 * 16 = 304 tokens.
    n_rest = NUM_HISTORY_SLOTS - 1
    pooled_rest = history.new_zeros(b * n_rest, 16, 128)
    valid_rest = valid_bool[:, 1:]
    flat_valid_rest = valid_rest.reshape(-1)
    if bool(flat_valid_rest.any().item()):
        sel_rest = history[:, 1:].reshape(b * n_rest, 3, height, width)[flat_valid_rest]
        enc_rest: list[torch.Tensor] = []
        for start in range(0, len(sel_rest), 16):
            lat_r = vae.encode(sel_rest[start : start + 16].unsqueeze(2))[:, :, 0]
            enc_rest.append(
                F.adaptive_avg_pool2d(lat_r.float(), (4, 4)).to(lat_r.dtype).flatten(2).transpose(1, 2)
            )
        pooled_rest[flat_valid_rest] = torch.cat(enc_rest, dim=0).to(pooled_rest.dtype)
    rest_tokens = pooled_rest.reshape(b, n_rest * 16, 128)
    rest_mask = valid_rest.repeat_interleave(16, dim=1)

    hist_tokens = torch.cat([slot0_tokens, rest_tokens], dim=1)
    hist_ids = build_t0_fullres_history_ids(action_patch_model, height, width, device, num_slots=NUM_HISTORY_SLOTS)
    hist_mask = torch.cat([slot0_mask, rest_mask], dim=1)
    return hist_tokens, hist_ids, hist_mask


def encode_wam_batch_t0_fullres(
    *,
    batch: dict[str, Any],
    action_model: ActionPatchModel,
    vl_encoder: VLPromptEncoder,
    vae: VideoVAE,
    device: torch.device,
    model_dtype: torch.dtype = torch.bfloat16,
    train_vlm_lora: bool = False,
) -> dict[str, torch.Tensor]:
    """Unified `ms20_52s_t0_fullres` batch encoder executed verbatim by both training and inference."""
    vlm = {k: v.to(device, non_blocking=True) for k, v in batch["vlm"].items()}
    if train_vlm_lora:
        context, text_mask = vl_encoder.forward_vlm_trainable(vlm)
    else:
        context, text_mask = vl_encoder.forward_vlm(vlm)

    with torch.no_grad():
        video = batch["video"].to(device, dtype=model_dtype, non_blocking=True)
        b, views, channels, frames, height, width = video.shape
        if (views, channels, frames) != (1, 3, 2):
            raise ValueError(f"Expected hero_top video shape [B, 1, 3, 2, H, W], got {tuple(video.shape)}")
        cur_ref = vae.encode(video[:, 0, :, :1])[:, :, 0].flatten(2).transpose(1, 2)
        target = vae.encode(video[:, 0, :, -1:])[:, :, 0].flatten(2).transpose(1, 2)
        ref_ids = action_model.image_ids(height // 16, width // 16, 10, device)
        target_ids = action_model.image_ids(height // 16, width // 16, 0, device)

        history = batch["history_frames"].to(device, dtype=model_dtype, non_blocking=True)
        valid = batch["history_valid_mask"].to(device, non_blocking=True)
        hist_tokens, hist_ids, hist_mask = encode_history_t0_fullres(
            vae,
            action_model,
            history,
            valid,
            height,
            width,
            device,
        )

        reference = torch.cat([hist_tokens, cur_ref], dim=1)
        reference_ids = torch.cat([hist_ids, ref_ids], dim=0)
        condition_mask = torch.cat(
            [hist_mask, torch.ones(b, cur_ref.shape[1], device=device, dtype=torch.bool)],
            dim=1,
        )
        expected_ref = (height // 16) * (width // 16) * 2 + (NUM_HISTORY_SLOTS - 1) * 16
        if reference.shape[1] != expected_ref or reference_ids.shape != (expected_ref, 4):
            raise RuntimeError(
                f"t0_fullres token contract mismatch: reference={tuple(reference.shape)}, "
                f"reference_ids={tuple(reference_ids.shape)}, expected ref_tokens={expected_ref}"
            )
        action = batch["action"].to(device, dtype=model_dtype, non_blocking=True)
        state = batch["proprio"][:, 0].to(device, dtype=model_dtype, non_blocking=True)

    return {
        "reference": reference,
        "target": target,
        "action": action,
        "context": context.to(dtype=model_dtype),
        "text_mask": text_mask,
        "state": state,
        "reference_ids": reference_ids,
        "target_ids": target_ids,
        "condition_mask": condition_mask,
    }


# --------------------------------------------------------------------------- checkpoint verification & loading


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_history_schedule(meta: dict[str, Any]) -> str | None:
    """Extract canonical `history_schedule` string from `awomo_config.json`."""
    sched = meta.get("history_schedule")
    if isinstance(sched, str) and sched.strip():
        return sched.strip()
    ms = meta.get("ms_history20")
    if isinstance(ms, dict):
        nested = ms.get("history_schedule")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def read_checkpoint_config(
    directory: str | Path,
    *,
    verify_checksums: bool = False,
    require_t0_fullres: bool = False,
) -> dict[str, Any]:
    directory = Path(directory)
    required = {"model.pt", "awomo_config.json", "dataset_stats.json"}
    sums_path = directory / "SHA256SUMS"
    if sums_path.is_file():
        checksums: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or name != Path(name).name or name in checksums:
                raise ValueError("Invalid checkpoint checksum manifest")
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or indirect checkpoint file: {name}")
            if verify_checksums and _file_sha256(path) != digest:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
            checksums[name] = digest
        if not required.issubset(checksums):
            raise ValueError("Incomplete checkpoint bundle in SHA256SUMS")
    else:
        missing = [name for name in sorted(required) if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete checkpoint directory {directory}; missing {missing}")

    config = json.loads((directory / "awomo_config.json").read_text(encoding="utf-8"))
    if config.get("vl_text_layout") != TEXT_LAYOUT:
        raise ValueError(f"Unsupported checkpoint vl_text_layout: {config.get('vl_text_layout')!r}")
    if require_t0_fullres:
        sched = resolve_history_schedule(config)
        if sched != HISTORY_SCHEDULE_T0_FULLRES:
            raise ValueError(
                f"Checkpoint requires history_schedule={HISTORY_SCHEDULE_T0_FULLRES!r}, got {sched!r} "
                f"(refusing silent fallback to pooled/legacy history)"
            )
    return config


def load_wam_checkpoint(
    directory: str | Path,
    *,
    qwen_path: str | Path,
    vae_path: str | Path,
    device: torch.device,
    verify_checksums: bool = False,
    require_t0_fullres: bool = True,
) -> tuple[ActionPatchModel, VLPromptEncoder, VideoVAE, dict[str, Any]]:
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

    directory = Path(directory)
    meta = read_checkpoint_config(
        directory,
        verify_checksums=verify_checksums,
        require_t0_fullres=require_t0_fullres,
    )
    payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or set(payload) != {"dit", "dit_config", "qwen_lora"}:
        raise ValueError("model.pt must contain exactly dit, dit_config, and qwen_lora")

    transformer = Flux2Transformer2DModel.from_config(payload["dit_config"]).to(torch.float32)
    action_model = ActionPatchModel(
        transformer,
        action_dim=int(meta.get("action_dim", 80)),
        state_dim=int(meta.get("state_dim", 80)),
        action_scale=float(meta.get("action_scale", 1.0)),
    )

    saved_dit = payload["dit"]
    current_dit = action_model.state_dict()
    if set(saved_dit) != set(current_dit):
        raise ValueError("Checkpoint DiT keys do not match constructed model")
    for name, tensor in saved_dit.items():
        if tensor.dtype != torch.float32 or tensor.shape != current_dit[name].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid checkpoint DiT tensor: {name}")
    action_model.load_state_dict(saved_dit, strict=True)
    action_model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    lora_cfg = meta.get("vl_lora") or {}
    vl_encoder = VLPromptEncoder(
        qwen_path,
        qwen_layers=meta.get("condition_layers", (9, 18, 27)),
        summary_layers=meta.get("summary_layers", (18, 27, 36)),
        lora_rank=int(lora_cfg.get("rank", 64)),
        lora_alpha=float(lora_cfg.get("alpha", 128)),
        device=str(device),
        torch_dtype=torch.bfloat16,
    )
    vl_encoder.load_lora_weights(payload["qwen_lora"])
    vl_encoder.eval().requires_grad_(False)

    vae_str = str(vae_path)
    vae_local = Path(vae_str).expanduser().is_dir()
    vae_raw = AutoencoderKLFlux2.from_pretrained(vae_str, torch_dtype=torch.bfloat16, local_files_only=vae_local)
    vae = VideoVAE(vae_raw).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    return action_model, vl_encoder, vae, meta
