"""Standalone HTTP JSON inference server for the Runwu-AtomWAM Event-Memory Planner."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
from PIL import Image
import torch
from torch import nn

from .planner_protocol import (
    KEEP_TOKEN,
    UPDATE_TOKEN,
    build_event_memory_prompt,
    parse_event_memory_output,
    register_decision_tokens,
)

IMG_SIZE = (448, 336)  # (W, H)
MIN_PIXELS = 135_168
MAX_PIXELS = 157_696


def _configure_image_pixels(processor: Any, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> None:
    ip = processor.image_processor
    ip.size["shortest_edge"] = int(min_pixels)
    ip.size["longest_edge"] = int(max_pixels)
    for k, v in (("min_pixels", min_pixels), ("max_pixels", max_pixels)):
        if hasattr(ip, k):
            setattr(ip, k, int(v))


def _resolve_adapter_dir(adapter_dir: Path) -> Path:
    root = Path(adapter_dir).expanduser().resolve()
    if (root / "adapter" / "adapter_config.json").is_file():
        return root / "adapter"
    if (root / "adapter_config.json").is_file():
        return root
    raise FileNotFoundError(f"Planner adapter directory missing adapter_config.json: {root}")


def _build_event_messages(images: list[Image.Image], frame_labels: list[str], prompt_text: str) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for idx, (img, lbl) in enumerate(zip(images, frame_labels)):
        content.append({"type": "text", "text": f"<frame {idx}> ({lbl}): "})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": "\n" + prompt_text})
    return [{"role": "user", "content": content}]


@torch.no_grad()
def _sync_special_token_rows(causal_model: nn.Module, token_ids: dict[str, int], adapter_dir: Path) -> None:
    rows_path = adapter_dir / "special_tokens_rows.pt"
    if not rows_path.is_file():
        raise FileNotFoundError(f"Missing special_tokens_rows.pt in planner adapter directory: {adapter_dir}")
    saved = torch.load(rows_path, map_location="cpu", weights_only=True)
    saved_ids = saved["token_ids"]
    keep_id = int(token_ids[KEEP_TOKEN])
    update_id = int(token_ids[UPDATE_TOKEN])
    if int(saved_ids[KEEP_TOKEN]) != keep_id or int(saved_ids[UPDATE_TOKEN]) != update_id:
        raise ValueError(f"Special token id mismatch: saved={saved_ids} vs tokenizer={token_ids}")

    emb_w = causal_model.get_input_embeddings().weight
    lm_w = causal_model.lm_head.weight
    tied = bool(saved.get("tied", emb_w.data_ptr() == lm_w.data_ptr()))
    embed_rows = saved["embed_rows"].to(device=emb_w.device, dtype=emb_w.dtype)
    emb_w[keep_id].copy_(embed_rows[0])
    emb_w[update_id].copy_(embed_rows[1])
    if not tied:
        lm_rows = saved["lm_head_rows"].to(device=lm_w.device, dtype=lm_w.dtype)
        lm_w[keep_id].copy_(lm_rows[0])
        lm_w[update_id].copy_(lm_rows[1])


def load_planner_model(
    *,
    base_model: str | Path,
    adapter_dir: str | Path,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, int]]:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    resolved_adapter = _resolve_adapter_dir(Path(adapter_dir))
    base_str = str(base_model)
    base_is_local = Path(base_str).expanduser().is_dir()

    base, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_str,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": str(device)},
        local_files_only=base_is_local,
        output_loading_info=True,
    )
    bad = {k: v for k, v in loading.items() if v}
    if bad:
        raise RuntimeError(f"Base planner loading issues: {bad}")
    base.requires_grad_(False)

    proc_src = str(resolved_adapter) if (resolved_adapter / "tokenizer_config.json").is_file() else base_str
    proc_local = Path(proc_src).expanduser().is_dir()
    processor = AutoProcessor.from_pretrained(proc_src, local_files_only=proc_local)
    processor.tokenizer.padding_side = "right"
    _configure_image_pixels(processor, MIN_PIXELS, MAX_PIXELS)
    token_ids = register_decision_tokens(processor.tokenizer)

    _sync_special_token_rows(base, token_ids, resolved_adapter)

    peft_model = PeftModel.from_pretrained(
        base,
        str(resolved_adapter),
        is_trainable=False,
        local_files_only=True,
    )
    merged = peft_model.merge_and_unload() if hasattr(peft_model, "merge_and_unload") else peft_model
    merged.eval()
    merged.config.use_cache = True
    if hasattr(merged.config, "text_config"):
        merged.config.text_config.use_cache = True
    for k in ("temperature", "top_p", "top_k"):
        if hasattr(merged.generation_config, k):
            setattr(merged.generation_config, k, None)
    return merged, processor, token_ids


class PlannerServerEngine:
    def __init__(
        self,
        *,
        base_model: str | Path,
        adapter_dir: str | Path,
        device: str = "cuda:0",
        update_logit_bias: float = -1.6,
        max_new_tokens: int = 128,
        log_jsonl: Path | None = None,
    ) -> None:
        self.base_model = str(base_model)
        self.adapter_dir = _resolve_adapter_dir(Path(adapter_dir))
        self.device = torch.device(device)
        self.update_logit_bias = float(update_logit_bias)
        self.max_new_tokens = int(max_new_tokens)
        self.log_jsonl = Path(log_jsonl).resolve() if log_jsonl is not None else None
        if self.log_jsonl is not None:
            self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        self.model, self.processor, token_ids = load_planner_model(
            base_model=self.base_model,
            adapter_dir=self.adapter_dir,
            device=self.device,
        )
        self.keep_id = int(token_ids[KEEP_TOKEN])
        self.update_id = int(token_ids[UPDATE_TOKEN])

        self.stats: dict[str, Any] = {
            "queries": 0,
            "keep": 0,
            "update": 0,
            "parse_fail": 0,
            "lat_ms_keep": [],
            "lat_ms_update": [],
        }

    def _append_audit_log(self, row: dict[str, Any]) -> None:
        if self.log_jsonl is None:
            return
        try:
            with self.log_jsonl.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
        except OSError:
            pass

    @staticmethod
    def _decode_b64_image(b64_str: str) -> Image.Image:
        raw = base64.b64decode(b64_str)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if rgb.size != IMG_SIZE:
                rgb = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            return rgb.copy()

    @torch.no_grad()
    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        from transformers import LogitsProcessor, LogitsProcessorList

        t0 = time.perf_counter()
        task = str(payload.get("task", ""))
        frames_b64 = payload.get("frames_jpeg_b64") or []
        frame_labels = payload.get("frame_labels") or [f"f{i}" for i in range(len(frames_b64))]
        memory_items = payload.get("event_memory") or []
        prev_active = payload.get("prev_active")

        images = [self._decode_b64_image(b) for b in frames_b64]
        prompt = build_event_memory_prompt(task, memory_items, prev_active)
        msgs = _build_event_messages(images, frame_labels, prompt)

        class _FirstStepGateBias(LogitsProcessor):
            def __init__(self, p_len: int, upd_id: int, bias: float):
                self.p_len = int(p_len)
                self.upd_id = int(upd_id)
                self.bias = float(bias)

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                if input_ids.shape[1] == self.p_len and self.bias != 0.0:
                    scores[:, self.upd_id] = scores[:, self.upd_id] + self.bias
                return scores

        with self._lock:
            inp = self.processor.apply_chat_template(
                msgs,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inp = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in inp.items()}
            prompt_len = int(inp["input_ids"].shape[1])

            eos_ids = [self.keep_id]
            if self.processor.tokenizer.eos_token_id is not None:
                eos_ids.append(int(self.processor.tokenizer.eos_token_id))
            lp = LogitsProcessorList([_FirstStepGateBias(prompt_len, self.update_id, self.update_logit_bias)])

            gen_out = self.model.generate(
                **inp,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                logits_processor=lp,
                return_dict_in_generate=True,
                output_scores=True,
            )
            first_scores = gen_out.scores[0][0]
            margin = float((first_scores[self.update_id] - first_scores[self.keep_id]).item()) - self.update_logit_bias
            pred_ids = gen_out.sequences[0, prompt_len:]

            if pred_ids.numel() > 0 and int(pred_ids[0].item()) == self.keep_id:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                self.stats["queries"] += 1
                self.stats["keep"] += 1
                self.stats["lat_ms_keep"].append(round(lat_ms, 2))
                res = {
                    "decision": "KEEP",
                    "status": None,
                    "memory_op": "NONE",
                    "arm": "unknown",
                    "active": None,
                    "target_uv": [0, 0],
                    "m_target": False,
                    "place_uv": [0, 0],
                    "m_place": False,
                    "logit_margin": round(margin, 4),
                    "latency_ms": round(lat_ms, 2),
                    "raw_text": KEEP_TOKEN,
                }
                self._append_audit_log({
                    "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "step": int(payload.get("step", -1)),
                    "task": task,
                    "frame_labels": list(frame_labels),
                    "event_memory_in": list(memory_items),
                    "prev_active": prev_active,
                    "parse_ok": True,
                    **res,
                })
                return res

            pred_text = self.processor.tokenizer.decode(pred_ids, skip_special_tokens=False)
            for eos_tok in (self.processor.tokenizer.eos_token, "<|im_end|>", "<|endoftext|>"):
                if eos_tok:
                    pred_text = pred_text.replace(eos_tok, "")
            pred_text = pred_text.strip()

        lat_ms = (time.perf_counter() - t0) * 1000.0
        parsed = parse_event_memory_output(pred_text)
        self.stats["queries"] += 1
        if parsed is None:
            self.stats["parse_fail"] += 1
            res = {"text": pred_text, "raw_text": pred_text, "logit_margin": round(margin, 4), "latency_ms": round(lat_ms, 2)}
            self._append_audit_log({
                "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "step": int(payload.get("step", -1)),
                "task": task,
                "frame_labels": list(frame_labels),
                "event_memory_in": list(memory_items),
                "prev_active": prev_active,
                "parse_ok": False,
                **res,
            })
            return res

        self.stats["update"] += 1
        self.stats["lat_ms_update"].append(round(lat_ms, 2))
        parsed["logit_margin"] = round(margin, 4)
        parsed["latency_ms"] = round(lat_ms, 2)
        parsed["raw_text"] = pred_text
        self._append_audit_log({
            "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "step": int(payload.get("step", -1)),
            "task": task,
            "frame_labels": list(frame_labels),
            "event_memory_in": list(memory_items),
            "prev_active": prev_active,
            "parse_ok": True,
            **parsed,
        })
        return parsed

    def get_stats(self) -> dict[str, Any]:
        def _summ(arr: list[float]) -> dict[str, float | None]:
            if not arr:
                return {"n": 0, "p50_ms": None, "p95_ms": None}
            a = np.asarray(arr, dtype=np.float64)
            return {
                "n": int(len(a)),
                "p50_ms": round(float(np.percentile(a, 50)), 2),
                "p95_ms": round(float(np.percentile(a, 95)), 2),
            }

        return {
            "queries": self.stats["queries"],
            "keep": self.stats["keep"],
            "update": self.stats["update"],
            "parse_fail": self.stats["parse_fail"],
            "update_logit_bias": self.update_logit_bias,
            "keep_latency": _summ(self.stats["lat_ms_keep"]),
            "update_latency": _summ(self.stats["lat_ms_update"]),
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Runwu-AtomWAM Event-Memory Planner HTTP Server")
    p.add_argument("--base-model", type=str, required=True, help="Local path or HF model ID for RynnBrain1.1-9B")
    p.add_argument("--adapter-dir", type=Path, required=True, help="Planner LoRA adapter directory")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18903)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--update-logit-bias", type=float, default=-1.6)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--log-jsonl", type=Path, default=None)
    a = p.parse_args(argv)

    engine = PlannerServerEngine(
        base_model=a.base_model,
        adapter_dir=a.adapter_dir,
        device=a.device,
        update_logit_bias=a.update_logit_bias,
        max_new_tokens=a.max_new_tokens,
        log_jsonl=a.log_jsonl,
    )

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "status": "ok",
                        "update_logit_bias": engine.update_logit_bias,
                    },
                )
            elif self.path == "/stats":
                self._send_json(200, engine.get_stats())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/plan":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            out = engine.plan(payload)
            self._send_json(200, out)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((a.host, a.port), _Handler)
    print(
        f"[runwu_planner_server] Listening on http://{a.host}:{a.port} (bias={a.update_logit_bias})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
