"""Event-Memory planner protocol, parser, prompt formatting, and HTTP client for Runwu-AtomWAM."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import logging
import re
import time
from typing import Any, Callable, Sequence
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image
import torch

logger = logging.getLogger(__name__)

KEEP_TOKEN = "<KEEP>"
UPDATE_TOKEN = "<UPDATE>"
SPECIAL_DECISION_TOKENS = (KEEP_TOKEN, UPDATE_TOKEN)

VALID_STATUSES = ("INIT", "COMPLETED", "RETRY", "REVISE")
VALID_ARMS = ("left", "right", "both", "unknown")

_STOPWORDS = {
    "the", "a", "an", "with", "left", "right", "both", "arm", "arms", "hand", "hands",
    "gripper", "grippers", "pick", "up", "place", "put", "move", "press", "push", "pull",
    "grab", "grasp", "hold", "drop", "release", "insert", "stack", "cover", "uncover",
    "into", "onto", "on", "in", "to", "from", "and", "then", "first", "second", "third",
    "fourth", "fifth", "last", "next", "using", "by", "of", "at", "for", "keep", "still",
    "wait", "once", "let", "it", "rebound", "matching",
}

_RE_BRACKET_UV = re.compile(
    r"^(?:none|null|\[\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\]|\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\))$",
    re.IGNORECASE,
)


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


def normalize_subtask_key(text: Any) -> str:
    return clean_text(text).casefold().rstrip(" .;,:!?")


def normalize_arm(arm: Any) -> str:
    s = clean_text(arm).lower()
    if s in {"left", "l", "left_arm", "left_gripper", "left_hand"}:
        return "left"
    if s in {"right", "r", "right_arm", "right_gripper", "right_hand"}:
        return "right"
    if s in {"both", "bimanual", "dual", "left_and_right", "left+right"}:
        return "both"
    return "unknown"


_RE_LEFT_ARM = re.compile(r"\bleft\s+(?:arm|hand|gripper)\b", re.IGNORECASE)
_RE_RIGHT_ARM = re.compile(r"\bright\s+(?:arm|hand|gripper)\b", re.IGNORECASE)
_RE_BOTH_ARMS = re.compile(r"\bboth\s+(?:arms|hands|grippers)\b", re.IGNORECASE)
_RE_HANDOVER = re.compile(r"\b(?:hand\s*over|handover|transfer|pass\b.*\bto\b)\b", re.IGNORECASE)
ANCHOR_RECENT_OFFSETS = (-75, -25)  # -3s, -1s at 25 Hz (plus t=0 init anchor & 0s current)


def sanitize_arm_with_handover(arm: Any, subtask_text: str | None) -> str:
    """Resolve canonical arm label while preserving bimanual handover semantics."""
    arm_n = normalize_arm(arm)
    s = clean_text(subtask_text)
    if not s:
        return arm_n
    if _RE_BOTH_ARMS.search(s):
        return "both"
    has_l = bool(_RE_LEFT_ARM.search(s))
    has_r = bool(_RE_RIGHT_ARM.search(s))
    if has_l and has_r:
        if _RE_HANDOVER.search(s):
            return arm_n if arm_n in {"left", "right", "both"} else "both"
        return "both"
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return arm_n


def build_anchored_frame_indices(t: int) -> tuple[list[int], list[str]]:
    """Build first-frame-anchored visual window [init_0s, -3s, -1s, 0s] without duplicates."""
    t_i = max(0, int(t))
    if t_i == 0:
        return [0], ["0s"]
    frames: list[int] = [0]
    labels: list[str] = ["init_0s"]
    for off in ANCHOR_RECENT_OFFSETS:
        cand = t_i + off
        if 0 < cand < t_i and cand not in frames:
            frames.append(cand)
            labels.append(f"{off // 25}s")
    if t_i not in frames:
        frames.append(t_i)
        labels.append("0s")
    return frames, labels


def build_event_messages(images: Sequence[Image.Image], frame_labels: Sequence[str], prompt_text: str) -> list[dict[str, Any]]:
    """Format multimodal chat messages shared by Event-Memory planner training and serving."""
    content: list[dict[str, Any]] = []
    for idx, (img, lbl) in enumerate(zip(images, frame_labels)):
        content.append({"type": "text", "text": f"<frame {idx}> ({lbl}): "})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": "\n" + prompt_text})
    return [{"role": "user", "content": content}]


def format_keep_target() -> str:
    return KEEP_TOKEN


def format_update_target(
    *,
    status: str,
    memory_op: str,
    arm: str,
    active: str,
    target_uv: Sequence[int | float] | np.ndarray | None,
    m_target: bool,
    place_uv: Sequence[int | float] | np.ndarray | None,
    m_place: bool,
) -> str:
    st = str(status).strip().upper()
    if st not in VALID_STATUSES:
        raise ValueError(f"Invalid status={status!r}, expected one of {VALID_STATUSES}")
    op = clean_text(memory_op) or "NONE"
    arm_n = normalize_arm(arm)
    act = clean_text(active) or "none"
    t_str = format_coord_bracket(target_uv, bool(m_target))
    p_str = format_coord_bracket(place_uv, bool(m_place))
    return (
        f"{UPDATE_TOKEN}\n"
        f"Status: {st}\n"
        f"Memory_Op: {op}\n"
        f"Arm: {arm_n}\n"
        f"Active: {act}\n"
        f"Target_2D: {t_str}\n"
        f"Place_2D: {p_str}"
    )


def format_event_memory(memory_items: Sequence[str]) -> str:
    cleaned = [clean_text(x).replace("\n", " ") for x in memory_items if clean_text(x)]
    if not cleaned:
        return "NONE"
    return "; ".join(f"[{i + 1}] {item}" for i, item in enumerate(cleaned))


def format_coord_bracket(uv: Sequence[float] | np.ndarray | None, valid: bool) -> str:
    if not bool(valid) or uv is None or len(uv) < 2:
        return "none"
    u, v = float(uv[0]), float(uv[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return "none"
    return f"[{max(0, min(999, int(round(u))))},{max(0, min(999, int(round(v))))}]"


def build_event_memory_prompt(
    task_instruction: str,
    memory_items: Sequence[str],
    prev_active: str | None,
) -> str:
    mem_str = format_event_memory(memory_items)
    prev_str = clean_text(prev_active) if clean_text(prev_active) else "NONE"
    return (
        f"Task: {clean_text(task_instruction)}\n"
        f"Event_Memory: {mem_str}\n"
        f"Prev_Active: {prev_str}\n"
        f"Decide {KEEP_TOKEN} or {UPDATE_TOKEN} based on the current observation and Event_Memory."
    )


def format_subtask_prompt(task_text: str, subtask_text: str | None) -> str:
    task_clean = clean_text(task_text)
    sub_clean = clean_text(subtask_text)
    if not sub_clean or sub_clean.lower() == task_clean.lower():
        return task_clean
    return f"{task_clean} Current subtask: {sub_clean}"


def format_grounded_prompt(
    task_text: str,
    subtask_text: str | None,
    target_uv: Sequence[float] | np.ndarray,
    m_target: bool,
    place_uv: Sequence[float] | np.ndarray,
    m_place: bool,
) -> str:
    base = format_subtask_prompt(task_text, subtask_text)
    if not (bool(m_target) or bool(m_place)):
        return base
    obj_s = format_coord_bracket(target_uv, bool(m_target))
    plc_s = format_coord_bracket(place_uv, bool(m_place))
    return f"{base} obj={obj_s} place={plc_s}"


def apply_memory_op(memory_items: Sequence[str], memory_op: str, *, max_items: int = 24) -> list[str]:
    items = [clean_text(x) for x in memory_items if clean_text(x)]
    op = clean_text(memory_op)
    if not op or op.upper() == "NONE":
        return items

    m_app = re.match(r"^APPEND\((.+)\)$", op, flags=re.IGNORECASE)
    if m_app:
        desc = clean_text(m_app.group(1))
        if desc:
            items.append(desc)
            if len(items) > max_items:
                items = items[-max_items:]
        return items

    m_rev = re.match(r"^REVISE\((\d+|last)\s*:\s*(.+)\)$", op, flags=re.IGNORECASE)
    if m_rev:
        idx_raw, desc_raw = m_rev.group(1).lower(), clean_text(m_rev.group(2))
        idx0 = (len(items) - 1) if idx_raw == "last" else (int(idx_raw) - 1)
        if 0 <= idx0 < len(items):
            if desc_raw.upper() in {"DROP", "REMOVE", "RETRY", "UNDO"}:
                items.pop(idx0)
            elif desc_raw:
                items[idx0] = desc_raw
        elif desc_raw and desc_raw.upper() not in {"DROP", "REMOVE", "RETRY", "UNDO"}:
            items.append(desc_raw)
        return items

    return items


def _parse_uv_field(val: str) -> tuple[list[int], bool, bool]:
    s = clean_text(val)
    m = _RE_BRACKET_UV.match(s)
    if not m:
        return [0, 0], False, False
    if s.lower() in {"none", "null"}:
        return [0, 0], False, True
    u_s = m.group(1) if m.group(1) is not None else m.group(3)
    v_s = m.group(2) if m.group(2) is not None else m.group(4)
    u, v = int(u_s), int(v_s)
    if not (0 <= u <= 999 and 0 <= v <= 999):
        return [0, 0], False, False
    return [u, v], True, True


def parse_event_memory_output(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    if not raw:
        return None
    if raw == KEEP_TOKEN or raw == "KEEP":
        return {
            "decision": "KEEP",
            "status": None,
            "memory_op": "NONE",
            "arm": "unknown",
            "active": None,
            "target_uv": [0, 0],
            "m_target": False,
            "place_uv": [0, 0],
            "m_place": False,
        }

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return None
    first = lines[0]
    if first == KEEP_TOKEN:
        return {
            "decision": "KEEP",
            "status": None,
            "memory_op": "NONE",
            "arm": "unknown",
            "active": None,
            "target_uv": [0, 0],
            "m_target": False,
            "place_uv": [0, 0],
            "m_place": False,
        }
    if first not in {UPDATE_TOKEN, "UPDATE"}:
        return None

    fields: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" not in ln:
            return None
        k, v = ln.split(":", 1)
        fields[k.strip().lower()] = v.strip()

    required = ("status", "memory_op", "active", "target_2d", "place_2d")
    if any(k not in fields for k in required):
        return None

    status = fields["status"].upper()
    if status not in VALID_STATUSES:
        return None

    mem_op = clean_text(fields["memory_op"])
    if not (
        mem_op.upper() == "NONE"
        or re.match(r"^APPEND\(.+\)$", mem_op, flags=re.IGNORECASE)
        or re.match(r"^REVISE\((\d+|last)\s*:\s*.+\)$", mem_op, flags=re.IGNORECASE)
    ):
        return None

    arm = normalize_arm(fields.get("arm", "unknown"))
    active = clean_text(fields["active"])
    if not active:
        return None

    t_uv, m_t, ok_t = _parse_uv_field(fields["target_2d"])
    p_uv, m_p, ok_p = _parse_uv_field(fields["place_2d"])
    if not (ok_t and ok_p):
        return None

    return {
        "decision": "UPDATE",
        "status": status,
        "memory_op": mem_op,
        "arm": arm,
        "active": active,
        "target_uv": t_uv,
        "m_target": m_t,
        "place_uv": p_uv,
        "m_place": m_p,
    }


def register_decision_tokens(tokenizer: Any) -> dict[str, int]:
    existing = tokenizer.get_added_vocab()
    to_add = [t for t in SPECIAL_DECISION_TOKENS if t not in existing]
    if to_add:
        cur_extra = list(getattr(tokenizer, "additional_special_tokens", None) or [])
        for t in to_add:
            if t not in cur_extra:
                cur_extra.append(t)
        tokenizer.add_special_tokens({"additional_special_tokens": cur_extra})

    ids: dict[str, int] = {}
    for tok in SPECIAL_DECISION_TOKENS:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"Expected {tok} to encode to 1 token, got {enc}")
        ids[tok] = int(enc[0])
    return ids


def extract_object_identity_tokens(subtask: str | None) -> frozenset[str]:
    s = normalize_subtask_key(subtask or "")
    if not s:
        return frozenset()
    return frozenset(w for w in re.findall(r"[a-z0-9]+", s) if w not in _STOPWORDS and len(w) >= 2)


def is_same_target_object(sub_a: str | None, sub_b: str | None) -> bool:
    ta = extract_object_identity_tokens(sub_a)
    tb = extract_object_identity_tokens(sub_b)
    if not ta or not tb:
        return True
    return len(ta & tb) >= max(1, min(len(ta), len(tb)) // 2)


@dataclass
class EventMemoryState:
    memory_items: list[str] = field(default_factory=list)
    active_subtask: str | None = None
    arm: str = "unknown"
    target_uv: np.ndarray = field(default_factory=lambda: np.zeros((2,), dtype=np.float32))
    m_target: bool = False
    place_uv: np.ndarray = field(default_factory=lambda: np.zeros((2,), dtype=np.float32))
    m_place: bool = False
    last_query_call: int = -10**9
    consecutive_errors: int = 0
    pending_switch_key: str = ""
    pending_switch_count: int = 0
    last_decision: str = "NONE"
    last_status: str | None = None
    last_memory_op: str = "NONE"
    last_planner_latency_ms: float | None = None
    last_rpc_latency_ms: float | None = None
    last_logit_margin: float | None = None
    last_error: str | None = None
    last_raw_text: str | None = None
    last_frame_labels: list[str] = field(default_factory=list)
    planner_queries: int = 0
    keep_count: int = 0
    update_count: int = 0
    parse_fail_count: int = 0
    rpc_error_count: int = 0
    subtask_switches: int = 0
    planner_latencies_ms: list[float] = field(default_factory=list)


class PlannerClient:
    """HTTP JSON client for the Runwu-AtomWAM high-level Event-Memory planner server."""

    def __init__(self, url: str, *, timeout: float = 60.0):
        self.url = str(url).rstrip("/")
        self.timeout = float(timeout)
        parsed = urllib.parse.urlparse(self.url)
        host = (parsed.hostname or "").lower()
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.build_opener()
        )

    @staticmethod
    def _encode_rgb_b64(rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def query(
        self,
        *,
        task: str,
        frames_rgb: list[np.ndarray],
        frame_labels: list[str],
        memory_items: list[str],
        prev_active: str | None,
        step: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        payload = {
            "task": clean_text(task),
            "step": int(step),
            "frames_jpeg_b64": [self._encode_rgb_b64(im) for im in frames_rgb],
            "frame_labels": list(frame_labels),
            "event_memory": list(memory_items),
            "prev_active": prev_active,
        }
        req = urllib.request.Request(
            f"{self.url}/plan",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        rpc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = json.loads(raw)
        if isinstance(data, dict):
            data["rpc_latency_ms"] = rpc_ms
        return data


class EventMemoryController:
    """Periodic Event-Memory planner controller with atomic commits and soft hysteresis."""

    def __init__(
        self,
        *,
        planner_fn: Callable[..., Any],
        refresh_every_calls: int = 3,
        max_consecutive_errors: int = 3,
        switch_confirm_k: int = 2,
    ) -> None:
        self.planner_fn = planner_fn
        self.refresh_every_calls = max(1, int(refresh_every_calls))
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.switch_confirm_k = max(1, int(switch_confirm_k))

    def _commit_parsed(self, state: EventMemoryState, parsed: dict[str, Any]) -> None:
        decision = str(parsed.get("decision", "KEEP")).upper()
        state.last_decision = decision
        state.consecutive_errors = 0
        state.last_error = None
        if decision == "KEEP":
            state.keep_count += 1
            state.last_memory_op = "NONE"
            state.pending_switch_key = ""
            state.pending_switch_count = 0
            return

        state.update_count += 1
        status = str(parsed.get("status", "INIT")).upper()
        new_active = clean_text(parsed.get("active"))
        mem_op = clean_text(parsed.get("memory_op") or "NONE")
        state.last_memory_op = mem_op
        arm = str(parsed.get("arm", "unknown"))
        t_uv = np.asarray(parsed.get("target_uv", [0, 0]), dtype=np.float32).reshape(2)
        m_t = bool(parsed.get("m_target", False))
        p_uv = np.asarray(parsed.get("place_uv", [0, 0]), dtype=np.float32).reshape(2)
        m_p = bool(parsed.get("m_place", False))

        if (
            state.active_subtask
            and new_active
            and status == "REVISE"
            and not is_same_target_object(state.active_subtask, new_active)
            and self.switch_confirm_k > 1
        ):
            cand_key = normalize_subtask_key(new_active)
            if cand_key == state.pending_switch_key:
                state.pending_switch_count += 1
            else:
                state.pending_switch_key = cand_key
                state.pending_switch_count = 1
            if state.pending_switch_count < self.switch_confirm_k:
                return

        prev_norm = normalize_subtask_key(state.active_subtask or "")
        next_active = new_active or state.active_subtask
        next_norm = normalize_subtask_key(next_active or "")
        if prev_norm and next_norm and prev_norm != next_norm:
            state.subtask_switches += 1

        state.memory_items = apply_memory_op(state.memory_items, mem_op)
        state.active_subtask = next_active
        state.arm = arm
        state.target_uv = t_uv if m_t else np.zeros((2,), dtype=np.float32)
        state.m_target = m_t
        state.place_uv = p_uv if m_p else np.zeros((2,), dtype=np.float32)
        state.m_place = m_p
        state.last_status = status
        state.pending_switch_key = ""
        state.pending_switch_count = 0

    def resolve(
        self,
        *,
        task_text: str,
        call_idx: int,
        step: int,
        anchored_frames: list[np.ndarray],
        anchored_labels: list[str],
        state: EventMemoryState,
    ) -> dict[str, Any]:
        task_clean = clean_text(task_text)
        zeros = np.zeros((2,), dtype=np.float32)
        planner_queried = False

        need_query = (state.last_query_call < 0) or ((call_idx - state.last_query_call) >= self.refresh_every_calls)
        if need_query and anchored_frames:
            planner_queried = True
            state.last_query_call = call_idx
            state.planner_queries += 1
            state.last_frame_labels = list(anchored_labels)
            t_q0 = time.perf_counter()
            try:
                devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=devices, enabled=True):
                    resp = self.planner_fn(
                        task=task_clean,
                        frames_rgb=anchored_frames,
                        frame_labels=anchored_labels,
                        memory_items=list(state.memory_items),
                        prev_active=state.active_subtask,
                        step=step,
                    )
                rpc_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
                state.last_rpc_latency_ms = float(resp.get("rpc_latency_ms", rpc_ms)) if isinstance(resp, dict) else rpc_ms
                pl_ms = float(resp.get("latency_ms", state.last_rpc_latency_ms)) if isinstance(resp, dict) else state.last_rpc_latency_ms
                state.last_planner_latency_ms = round(pl_ms, 2)
                state.planner_latencies_ms.append(state.last_planner_latency_ms)
                state.last_logit_margin = (
                    float(resp["logit_margin"])
                    if isinstance(resp, dict) and resp.get("logit_margin") is not None
                    else None
                )
                state.last_raw_text = (
                    str(resp.get("raw_text") or resp.get("text") or "")
                    if isinstance(resp, dict)
                    else str(resp)
                )
                if isinstance(resp, dict) and "decision" in resp:
                    parsed = resp
                elif isinstance(resp, dict) and "text" in resp:
                    parsed = parse_event_memory_output(str(resp["text"]))
                else:
                    parsed = parse_event_memory_output(str(resp))
                if parsed is None:
                    state.consecutive_errors += 1
                    state.parse_fail_count += 1
                    state.last_error = f"parse_fail: {state.last_raw_text[:160]}"
                    logger.warning("Unparseable planner response at step=%d (err=%d)", step, state.consecutive_errors)
                else:
                    self._commit_parsed(state, parsed)
            except Exception as exc:
                rpc_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
                state.last_rpc_latency_ms = rpc_ms
                state.last_planner_latency_ms = rpc_ms
                state.planner_latencies_ms.append(rpc_ms)
                state.consecutive_errors += 1
                state.rpc_error_count += 1
                state.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Planner query error at step=%d (err=%d): %s", step, state.consecutive_errors, exc)

        if state.consecutive_errors >= self.max_consecutive_errors or not state.active_subtask:
            return {
                "prompt": task_clean,
                "target_uv": zeros,
                "m_target": False,
                "place_uv": zeros,
                "m_place": False,
                "allow_cache": True,
                "planner_queried": planner_queried,
            }

        has_pt = bool(state.m_target or state.m_place)
        prompt = format_grounded_prompt(
            task_clean,
            state.active_subtask,
            state.target_uv,
            state.m_target,
            state.place_uv,
            state.m_place,
        )
        return {
            "prompt": prompt,
            "target_uv": state.target_uv.copy(),
            "m_target": state.m_target,
            "place_uv": state.place_uv.copy(),
            "m_place": state.m_place,
            "allow_cache": not has_pt,
            "planner_queried": planner_queried,
        }
