#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import httpx
from tqdm import tqdm

from verl_common import interleave_text_with_videos
from verl_eval import evaluate_predictions


def _import_pyarrow():
    try:
        import pyarrow.parquet as pq
    except Exception as exc:
        raise SystemExit(
            "pyarrow is required to read parquet. Install it first: pip install pyarrow"
        ) from exc
    return pq


def _import_ra_common():
    try:
        from reinforce_anything.utils.common import (
            MODEL_CONFIGS,
            build_headers,
            default_host_from_url,
            normalize_base_url,
            resolve_base_url,
            resolve_closed_api,
            resolve_closed_model_name,
        )

        return {
            "MODEL_CONFIGS": MODEL_CONFIGS,
            "build_headers": build_headers,
            "default_host_from_url": default_host_from_url,
            "normalize_base_url": normalize_base_url,
            "resolve_base_url": resolve_base_url,
            "resolve_closed_api": resolve_closed_api,
            "resolve_closed_model_name": resolve_closed_model_name,
        }
    except Exception:
        pass

    # Try to discover ReinforceAnything/src by walking up from current script.
    # This avoids hard-coding a fixed parent depth which can be fragile.
    script_path = Path(__file__).resolve()
    candidate_srcs: List[Path] = []
    for parent in script_path.parents:
        cand = parent / "ReinforceAnything" / "src"
        if cand.exists():
            candidate_srcs.append(cand)

    for ra_src in candidate_srcs:
        if str(ra_src) not in sys.path:
            sys.path.append(str(ra_src))
        try:
            from reinforce_anything.utils.common import (
                MODEL_CONFIGS,
                build_headers,
                default_host_from_url,
                normalize_base_url,
                resolve_base_url,
                resolve_closed_api,
                resolve_closed_model_name,
            )

            return {
                "MODEL_CONFIGS": MODEL_CONFIGS,
                "build_headers": build_headers,
                "default_host_from_url": default_host_from_url,
                "normalize_base_url": normalize_base_url,
                "resolve_base_url": resolve_base_url,
                "resolve_closed_api": resolve_closed_api,
                "resolve_closed_model_name": resolve_closed_model_name,
            }
        except Exception:
            continue

    def _normalize_base_url(base_url: str) -> str:
        base = (base_url or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base

    def _default_host_from_url(url: str) -> str:
        parsed = urlparse(url or "")
        return parsed.hostname or ""

    def _resolve_base_url(_model: str, default_host: str) -> str:
        explicit_base = _normalize_base_url(
            os.environ.get("VERL_OPEN_BASE_URL", "") or os.environ.get("VLLM_BASE_URL", "")
        )
        if explicit_base:
            return explicit_base
        host = (default_host or "").strip()
        port = (os.environ.get("VERL_OPEN_PORT", "") or os.environ.get("VLLM_PORT", "")).strip()
        if host and port:
            return f"http://{host}:{port}"
        raise ValueError(
            "No open-model base URL configured. Set --default-base-url, VERL_OPEN_BASE_URL, "
            "or provide both --default-host and VERL_OPEN_PORT."
        )

    def _resolve_closed_api(_model: str) -> Tuple[str, str]:
        base = _normalize_base_url(
            os.environ.get("OPENAI_BASE_URL", "") or os.environ.get("VERL_CLOSED_BASE_URL", "")
        )
        key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("VERL_CLOSED_API_KEY", "")
        return base, key

    def _resolve_closed_model_name(model: str) -> str:
        return model

    def _build_headers(_model: str, base_headers: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        return dict(base_headers or {"Content-Type": "application/json"})

    return {
        "MODEL_CONFIGS": {},
        "build_headers": _build_headers,
        "default_host_from_url": _default_host_from_url,
        "normalize_base_url": _normalize_base_url,
        "resolve_base_url": _resolve_base_url,
        "resolve_closed_api": _resolve_closed_api,
        "resolve_closed_model_name": _resolve_closed_model_name,
    }


RA = _import_ra_common()
MODEL_CONFIGS = RA["MODEL_CONFIGS"]
build_headers = RA["build_headers"]
default_host_from_url = RA["default_host_from_url"]
normalize_base_url = RA["normalize_base_url"]
resolve_base_url = RA["resolve_base_url"]
resolve_closed_api = RA["resolve_closed_api"]
resolve_closed_model_name = RA["resolve_closed_model_name"]

MODEL_ALIAS = {
    "gpt5minica": "gpt-5-mini-ca",
    "gpt5mini": "gpt-5-mini-ca",
    "gpt-5-mini": "gpt-5-mini-ca",
}

_DEFAULT_OPEN_BASE_URL_ENV_VARS = ("VERL_OPEN_BASE_URL", "VLLM_BASE_URL")
_DEFAULT_OPEN_HOST_ENV_VARS = ("VERL_DEFAULT_HOST", "VLLM_HOST")


def _first_env_value(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "")
        if value and value.strip():
            return value.strip()
    return ""


def resolve_default_open_base_url(explicit_base_url: Optional[str] = None) -> str:
    base_url = (explicit_base_url or "").strip() or _first_env_value(*_DEFAULT_OPEN_BASE_URL_ENV_VARS)
    return normalize_base_url(base_url) if base_url else ""


def resolve_default_open_host(
    explicit_host: Optional[str] = None,
    *,
    default_base_url: Optional[str] = None,
) -> str:
    host = (explicit_host or "").strip()
    if host:
        return host

    base_url = (default_base_url or "").strip() or resolve_default_open_base_url()
    if base_url:
        parsed = urlparse(base_url)
        if parsed.hostname:
            return parsed.hostname

    return _first_env_value(*_DEFAULT_OPEN_HOST_ENV_VARS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chat_url(base_url: str) -> str:
    return f"{normalize_base_url(base_url)}/v1/chat/completions"


def _safe_model_tag(model: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    tag = re.sub(r"_+", "_", tag).strip("._")
    return tag or "model"


def _to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    chunks.append(item["text"])
                elif isinstance(item.get("content"), str):
                    chunks.append(item["content"])
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join([c for c in chunks if c])
    if content is None:
        return ""
    return str(content)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _valid_rate(block: Dict[str, Any]) -> float:
    total = _safe_float(block.get("total", 0.0), 0.0)
    valid = _safe_float(block.get("valid", 0.0), 0.0)
    if total <= 0:
        return 0.0
    return round(valid / total, 6)


def _mean_at_1(metrics: Dict[str, Any], data_source: str, metric: str = "reward") -> float:
    d = metrics.get("verl_val_aligned_mean_at_1", {}).get(data_source, {})
    return _safe_float(d.get(metric, {}).get("mean@1", 0.0), 0.0)


def _build_leaderboard_row(
    *,
    model: str,
    pred_path: Path,
    metrics_path: Path,
    metrics: Dict[str, Any],
    infer_errors: int,
) -> Dict[str, Any]:
    sA = metrics["scoreA"]
    sB = metrics["scoreB"]
    pA = metrics["pairA"]
    pB = metrics["pairB"]
    sA_reward = _mean_at_1(metrics, "scoreA", "reward")
    sB_reward = _mean_at_1(metrics, "scoreB", "reward")
    pA_reward = _mean_at_1(metrics, "pairA", "reward")
    pB_reward = _mean_at_1(metrics, "pairB", "reward")
    overall_reward = round((sA_reward + sB_reward + pA_reward + pB_reward) / 4.0, 6)

    # TrustJudge metrics
    trustjudge = metrics.get("trustjudge_consistency", {})
    score_pair_A = trustjudge.get("score_conflict_A", trustjudge.get("score_pair_A", {}))
    score_pair_B = trustjudge.get("score_conflict_B", trustjudge.get("score_pair_B", {}))
    pairwise_A = trustjudge.get("pairwise_A", {})
    pairwise_B = trustjudge.get("pairwise_B", {})

    return {
        "model": model,
        "predictions": str(pred_path),
        "metrics": str(metrics_path),
        "rows_total": int(metrics.get("rows_total", 0)),
        "missing_rows": int(metrics.get("missing_prediction_rows", 0)),
        "infer_errors": int(infer_errors),
        "overall_reward_mean_at_1": overall_reward,
        "scoreA_reward_mean_at_1": sA_reward,
        "scoreA_mae": _safe_float(sA.get("mae", 0.0)),
        "scoreA_acc0": _safe_float(sA.get("acc@0", 0.0)),
        "scoreA_acc1": _safe_float(sA.get("acc@1", 0.0)),
        "scoreA_total": int(sA.get("total", 0)),
        "scoreA_valid": int(sA.get("valid", 0)),
        "scoreA_invalid": int(sA.get("invalid", 0)),
        "scoreA_valid_rate": _valid_rate(sA),
        "scoreA_invalid_rate": _safe_float(sA.get("invalid_rate", 0.0)),
        "scoreA_win_rate": _safe_float(metrics["scoreA_mean_win_rate"].get("global_mean_win_rate", 0.0)),
        "scoreA_group_win_rate": _safe_float(metrics["scoreA_mean_win_rate"].get("group_mean_win_rate", 0.0)),
        "scoreB_reward_mean_at_1": sB_reward,
        "scoreB_mae": _safe_float(sB.get("mae", 0.0)),
        "scoreB_acc0": _safe_float(sB.get("acc@0", 0.0)),
        "scoreB_acc1": _safe_float(sB.get("acc@1", 0.0)),
        "scoreB_total": int(sB.get("total", 0)),
        "scoreB_valid": int(sB.get("valid", 0)),
        "scoreB_invalid": int(sB.get("invalid", 0)),
        "scoreB_valid_rate": _valid_rate(sB),
        "scoreB_invalid_rate": _safe_float(sB.get("invalid_rate", 0.0)),
        "pairA_reward_mean_at_1": pA_reward,
        "pairA_win_acc": _safe_float(pA.get("win_acc", 0.0)),
        "pairA_total": int(pA.get("total", 0)),
        "pairA_valid": int(pA.get("valid", 0)),
        "pairA_invalid": int(pA.get("invalid", 0)),
        "pairA_valid_rate": _valid_rate(pA),
        "pairA_invalid_rate": _safe_float(pA.get("invalid_rate", 0.0)),
        "pairB_reward_mean_at_1": pB_reward,
        "pairB_win_acc": _safe_float(pB.get("win_acc", 0.0)),
        "pairB_total": int(pB.get("total", 0)),
        "pairB_valid": int(pB.get("valid", 0)),
        "pairB_invalid": int(pB.get("invalid", 0)),
        "pairB_valid_rate": _valid_rate(pB),
        "pairB_invalid_rate": _safe_float(pB.get("invalid_rate", 0.0)),
        # TrustJudge consistency metric - Score-Comparison (Definition 2.1)
        "trustjudge_A_score_pair_inconsistency": _safe_float(
            score_pair_A.get("inconsistency_rate", score_pair_A.get("conflict_proportion", 0.0))
        ),
        "trustjudge_B_score_pair_inconsistency": _safe_float(
            score_pair_B.get("inconsistency_rate", score_pair_B.get("conflict_proportion", 0.0))
        ),
        # TrustJudge consistency metric - NTR (Definition 2.2, k>=3)
        "trustjudge_A_ntr_3": _safe_float(pairwise_A.get("ntr_3", {}).get("ntr", 0.0)),
        "trustjudge_A_ntr_4": _safe_float(pairwise_A.get("ntr_4", {}).get("ntr", 0.0)),
        "trustjudge_A_ntr_5": _safe_float(pairwise_A.get("ntr_5", {}).get("ntr", 0.0)),
        "trustjudge_B_ntr_3": _safe_float(pairwise_B.get("ntr_3", {}).get("ntr", 0.0)),
        "trustjudge_B_ntr_4": _safe_float(pairwise_B.get("ntr_4", {}).get("ntr", 0.0)),
        "trustjudge_B_ntr_5": _safe_float(pairwise_B.get("ntr_5", {}).get("ntr", 0.0)),
    }


def _build_task_rankings(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "scoreA": sorted(
            rows,
            key=lambda x: (
                -x["scoreA_reward_mean_at_1"],
                -x["scoreA_valid_rate"],
                -x["scoreA_acc1"],
                -x["scoreA_acc0"],
                x["scoreA_mae"],
            ),
        ),
        "scoreB": sorted(
            rows,
            key=lambda x: (
                -x["scoreB_reward_mean_at_1"],
                -x["scoreB_valid_rate"],
                -x["scoreB_acc1"],
                -x["scoreB_acc0"],
                x["scoreB_mae"],
            ),
        ),
        "pairA": sorted(
            rows,
            key=lambda x: (
                -x["pairA_reward_mean_at_1"],
                -x["pairA_valid_rate"],
                -x["pairA_win_acc"],
            ),
        ),
        "pairB": sorted(
            rows,
            key=lambda x: (
                -x["pairB_reward_mean_at_1"],
                -x["pairB_valid_rate"],
                -x["pairB_win_acc"],
            ),
        ),
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_existing_predictions(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    data = _read_json(path)
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("records", [])
        if not isinstance(rows, list):
            rows = data.get("data", [])
    else:
        rows = []
    out: Dict[str, Dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        uid = str(row.get("uid", "")).strip()
        if uid:
            out[uid] = row
    return out


def _load_parquet_rows(parquet_path: Path, max_rows: int = 0) -> List[Dict]:
    pq = _import_pyarrow()
    pf = pq.ParquetFile(parquet_path)
    rows: List[Dict] = []
    for batch in pf.iter_batches(batch_size=128):
        part = batch.to_pylist()
        rows.extend(part)
        if max_rows and len(rows) >= max_rows:
            return rows[:max_rows]
    return rows


def _canonical_model_name(model: str) -> str:
    m = (model or "").strip()
    if not m:
        return m
    lower = m.lower()
    if lower in MODEL_ALIAS:
        m = MODEL_ALIAS[lower]
    if m in MODEL_CONFIGS:
        return m
    base = Path(m).name
    if base in MODEL_CONFIGS:
        return base
    return m


def _parse_kv_list(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected key=value format, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Empty key in mapping: {item}")
        out[key] = value
    return out


def _to_local_path(uri_or_path: str) -> Path:
    s = str(uri_or_path or "").strip()
    if s.startswith("file://"):
        parsed = urlparse(s)
        return Path(unquote(parsed.path))
    return Path(s)


def _encode_image_to_data_url(uri_or_path: str) -> str:
    path = _to_local_path(uri_or_path)
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    with path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _to_file_url(uri_or_path: str) -> str:
    s = str(uri_or_path or "").strip()
    if s.startswith(("file://", "http://", "https://", "data:")):
        return s
    return Path(s).resolve().as_uri()


def _is_video_file(uri_or_path: str) -> bool:
    path = _to_local_path(uri_or_path)
    return path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpg", ".mpeg"}


def _sample_evenly(items: List[str], keep: int) -> List[str]:
    if keep <= 0 or not items:
        return []
    if len(items) <= keep:
        return items
    if keep == 1:
        return [items[len(items) // 2]]
    last = len(items) - 1
    idxs = [round(i * last / (keep - 1)) for i in range(keep)]
    # Stable unique indices while preserving order.
    out: List[str] = []
    prev = -1
    for idx in idxs:
        idx = max(0, min(last, int(idx)))
        if idx <= prev:
            idx = min(last, prev + 1)
        prev = idx
        out.append(items[idx])
    return out


def _allocate_frames_proportionally(
    video_segments: List[Tuple[int, List[str], Any]],
    budget: int,
) -> List[Tuple[int, List[str], Any]]:
    """Redistribute frames across video segments so total <= *budget*.

    Each video gets frames proportional to its current count (minimum 1).
    Re-samples from the already per-video-sampled frame lists using
    ``_sample_evenly``.
    """
    n = len(video_segments)
    if n == 0 or budget <= 0:
        return []

    # Budget fewer than number of videos: first `budget` videos get 1 frame each.
    if budget < n:
        result = []
        for i, (idx, fl, fps) in enumerate(video_segments):
            if i < budget:
                result.append((idx, _sample_evenly(fl, 1), fps))
        return result

    counts = [len(fl) for _, fl, _ in video_segments]

    # Base 1 per video, distribute remaining proportionally.
    allocs = [1] * n
    remaining = budget - n

    extra_weights = [max(0, c - 1) for c in counts]
    extra_total = sum(extra_weights)

    if extra_total > 0 and remaining > 0:
        float_allocs = [(w / extra_total) * remaining for w in extra_weights]
        floor_allocs = [int(a) for a in float_allocs]
        leftover = remaining - sum(floor_allocs)
        remainders = sorted(
            range(n), key=lambda i: -(float_allocs[i] - floor_allocs[i])
        )
        for j in range(int(leftover)):
            floor_allocs[remainders[j]] += 1
        for i in range(n):
            allocs[i] += floor_allocs[i]
    elif remaining > 0:
        # All videos had 1 frame; spread surplus round-robin.
        for j in range(remaining):
            allocs[j % n] += 1

    # Cap each allocation at its actual frame count and re-sample.
    result = []
    for i, (idx, fl, fps) in enumerate(video_segments):
        a = min(allocs[i], counts[i])
        if a > 0:
            result.append((idx, _sample_evenly(fl, a), fps))
    return result


def _convert_user_content_for_runtime(content: Any, runtime: Dict[str, Any]) -> Any:
    """
    Convert internal <video>-expanded content to OpenAI-compatible multimodal blocks.
    - closed models: local frames -> image_url(data_url)
    - open/override models: local frames -> image_url(file://)
      (single true video file -> video_url(file://))

    Two-phase cap for closed models:
      Phase 1 – per-video sampling  (closed_max_images_per_video, 0 = off)
      Phase 2 – per-request cap     (closed_max_images_per_request, 0 = off)
    """
    if not isinstance(content, list):
        return content

    is_closed = runtime.get("kind") == "closed"
    closed_max_per_video = int(runtime.get("closed_max_images_per_video", 0) or 0)
    closed_max_per_request = int(runtime.get("closed_max_images_per_request", 0) or 0)

    # ------------------------------------------------------------------
    # Phase 1: collect video segments (with per-video sampling) and count
    #          standalone image_url blocks that also consume the budget.
    # ------------------------------------------------------------------
    video_segments: List[Tuple[int, List[str], Any]] = []
    #   (index_in_content, sampled_frame_list, fps)
    non_video_image_count = 0

    for idx, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        typ = block.get("type")
        if typ == "video":
            frames = block.get("video")
            if isinstance(frames, str):
                frames = [frames]
            if isinstance(frames, list) and frames:
                frame_list = [f for f in frames if isinstance(f, str) and f.strip()]
                # Phase-1 per-video cap
                if is_closed and closed_max_per_video > 0:
                    frame_list = _sample_evenly(frame_list, closed_max_per_video)
                if frame_list:
                    video_segments.append((idx, frame_list, block.get("fps")))
        elif typ == "image_url":
            non_video_image_count += 1

    # ------------------------------------------------------------------
    # Phase 2: per-request cap – proportionally reduce across all videos.
    # ------------------------------------------------------------------
    if is_closed and closed_max_per_request > 0 and video_segments:
        total_video_frames = sum(len(fl) for _, fl, _ in video_segments)
        budget_for_videos = max(0, closed_max_per_request - non_video_image_count)

        if total_video_frames > budget_for_videos > 0:
            video_segments = _allocate_frames_proportionally(
                video_segments, budget_for_videos
            )
        elif budget_for_videos <= 0:
            video_segments = []

    # Build a lookup: content-index -> (frame_list, fps)
    video_lookup: Dict[int, Tuple[List[str], Any]] = {
        idx: (fl, fps) for idx, fl, fps in video_segments
    }

    # ------------------------------------------------------------------
    # Phase 3: build converted output (same logic as before).
    # ------------------------------------------------------------------
    converted: List[Dict[str, Any]] = []
    for idx, block in enumerate(content):
        if not isinstance(block, dict):
            converted.append(block)
            continue

        typ = block.get("type")
        if typ == "video":
            if idx not in video_lookup:
                continue
            frame_list, fps = video_lookup[idx]
            if not frame_list:
                continue

            if (not is_closed) and len(frame_list) == 1 and _is_video_file(frame_list[0]):
                video_url = {"url": _to_file_url(frame_list[0])}
                if fps is not None:
                    video_url["fps"] = fps
                converted.append({"type": "video_url", "video_url": video_url})
                continue
            for frame in frame_list:
                if is_closed:
                    url = _encode_image_to_data_url(frame)
                else:
                    url = _to_file_url(frame)
                converted.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": url, "detail": "low"},
                    }
                )
            continue

        if typ == "image_url":
            image = block.get("image_url")
            if isinstance(image, dict) and isinstance(image.get("url"), str):
                url = image["url"]
                new_image = dict(image)
                if is_closed and url.startswith("file://"):
                    new_image["url"] = _encode_image_to_data_url(url)
                elif not is_closed:
                    new_image["url"] = _to_file_url(url)
                new_block = dict(block)
                new_block["image_url"] = new_image
                converted.append(new_block)
                continue

        if typ == "video_url":
            video_item = block.get("video_url")
            if isinstance(video_item, dict) and isinstance(video_item.get("url"), str):
                url = video_item["url"]
                new_video = dict(video_item)
                if is_closed and url.startswith("file://"):
                    # Closed providers typically cannot access local files.
                    # For video_url keep as-is unless user supplies a reachable URL.
                    pass
                elif not is_closed:
                    new_video["url"] = _to_file_url(url)
                new_block = dict(block)
                new_block["video_url"] = new_video
                converted.append(new_block)
                continue
        converted.append(block)

    return converted


def _build_messages(row: Dict, runtime: Dict[str, Any]) -> List[Dict]:
    prompt = row.get("prompt", []) or []
    videos = row.get("videos", []) or []
    messages: List[Dict] = []
    for msg in prompt:
        role = str(msg.get("role", ""))
        content = msg.get("content", "")
        if role == "user":
            rendered = interleave_text_with_videos(str(content), videos)
            rendered = _convert_user_content_for_runtime(rendered, runtime=runtime)
            messages.append({"role": "user", "content": rendered})
        else:
            messages.append({"role": role, "content": str(content)})
    return messages


def _should_retry(existing: Optional[Dict], retry: bool, retry_errors_only: bool) -> bool:
    if retry:
        return True
    if existing is None:
        return True
    model_output = str(existing.get("model_output", "") or "").strip()
    error = str(existing.get("error", "") or "").strip()
    if retry_errors_only:
        return (not model_output) or bool(error)
    return not model_output


def _resolve_runtime(
    model: str,
    default_host: str,
    default_base_url: str,
    base_url_map: Dict[str, str],
    api_key_map: Dict[str, str],
    request_name_map: Dict[str, str],
) -> Dict[str, Any]:
    canonical = _canonical_model_name(model)

    if model in base_url_map or canonical in base_url_map:
        key = model if model in base_url_map else canonical
        base_url = normalize_base_url(base_url_map[key])
        api_key = api_key_map.get(model) or api_key_map.get(canonical, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req_name = request_name_map.get(model) or request_name_map.get(canonical) or canonical
        return {
            "kind": "override",
            "model_key": canonical,
            "request_model": req_name,
            "base_url": base_url,
            "headers": headers,
        }

    if canonical in MODEL_CONFIGS:
        base_url = normalize_base_url(default_base_url)
        if not base_url:
            if not default_host:
                raise ValueError(
                    f"No open-model endpoint configured for {model}. Set --default-base-url, "
                    "VERL_OPEN_BASE_URL, --default-host, or --model-base-url."
                )
            base_url = resolve_base_url(canonical, default_host)
        headers = build_headers(canonical)
        req_name = request_name_map.get(model) or request_name_map.get(canonical) or canonical
        return {
            "kind": "open",
            "model_key": canonical,
            "request_model": req_name,
            "base_url": normalize_base_url(base_url),
            "headers": headers,
        }

    resolved_closed = resolve_closed_model_name(canonical)
    base_url, api_key = resolve_closed_api(canonical)
    base_url = normalize_base_url(base_url)
    req_name = request_name_map.get(model) or request_name_map.get(canonical) or resolved_closed
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if model in api_key_map:
        override_key = (api_key_map[model] or "").strip()
        if override_key:
            headers["Authorization"] = f"Bearer {override_key}"
        else:
            headers.pop("Authorization", None)
    elif canonical in api_key_map:
        override_key = (api_key_map[canonical] or "").strip()
        if override_key:
            headers["Authorization"] = f"Bearer {override_key}"
        else:
            headers.pop("Authorization", None)

    return {
        "kind": "closed",
        "model_key": canonical,
        "request_model": req_name,
        "base_url": base_url,
        "headers": headers,
    }


def _call_model(
    runtime: Dict[str, Any],
    messages: List[Dict],
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Tuple[str, str]:
    payload = {
        "model": runtime["request_model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    # Proxy policy:
    # - default: closed models honor environment proxy (http_proxy/https_proxy).
    # - override: runtime["trust_env_proxy"]=False forces direct connection.
    trust_env_proxy = runtime.get("trust_env_proxy")
    if trust_env_proxy is None:
        trust_env_proxy = runtime.get("kind") == "closed"
    trust_env_proxy = bool(trust_env_proxy)

    # timeout <= 0 means disable timeout (wait indefinitely).
    if timeout is None or float(timeout) <= 0:
        timeout_config = httpx.Timeout(None)
    else:
        # Use a finer-grained timeout configuration so long generations remain stable.
        timeout_config = httpx.Timeout(
            connect=30.0,       # Connection timeout.
            read=timeout,       # Response read timeout follows the CLI argument.
            write=60.0,         # Request body write timeout.
            pool=30.0,          # Connection pool acquisition timeout.
        )

    last_error = ""
    for attempt in range(max_retries):
        def _sleep_backoff(base: float, idx: int) -> None:
            delay = max(0.0, base) * (2 ** idx)
            jitter = random.uniform(0.0, min(1.0, delay * 0.25))
            time.sleep(delay + jitter)

        try:
            with httpx.Client(timeout=timeout_config, trust_env=trust_env_proxy) as client:
                resp = client.post(_chat_url(runtime["base_url"]), headers=runtime["headers"], json=payload)
                resp.raise_for_status()
                data = resp.json()
            msg = (data.get("choices") or [{}])[0].get("message", {})
            text = _to_text(msg.get("content", ""))
            return text, ""
        except httpx.HTTPStatusError as exc:
            status_code = getattr(exc.response, 'status_code', 0)
            body_head = ""
            if exc.response is not None:
                body_head = (exc.response.text or "")[:500].replace("\n", " ")
            last_error = (
                f"HTTPStatusError: status={status_code} "
                f"url='{exc.request.url}' body_head='{body_head}'"
            )
            if attempt < max_retries - 1:
                # Retry on 429 with exponential backoff (respect Retry-After when present).
                if status_code == 429:
                    retry_after: Optional[float] = None
                    if exc.response is not None:
                        raw_retry_after = (exc.response.headers.get("retry-after") or "").strip()
                        if raw_retry_after:
                            try:
                                retry_after = float(raw_retry_after)
                            except ValueError:
                                try:
                                    retry_at = parsedate_to_datetime(raw_retry_after)
                                    if retry_at.tzinfo is None:
                                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                                    retry_after = max(
                                        0.0,
                                        (retry_at - datetime.now(timezone.utc)).total_seconds(),
                                    )
                                except Exception:
                                    retry_after = None
                    if retry_after is not None:
                        time.sleep(max(0.0, retry_after))
                    else:
                        _sleep_backoff(retry_delay, attempt)
                    continue
                # Retry on 5xx server errors.
                if status_code >= 500:
                    _sleep_backoff(retry_delay, attempt)
                    continue
            return "", last_error
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            # Retry on timeout
            if attempt < max_retries - 1:
                _sleep_backoff(retry_delay, attempt)
                continue
            return "", last_error
        except httpx.TransportError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            # Local protocol issue is usually unrecoverable (e.g., malformed headers).
            if isinstance(exc, httpx.LocalProtocolError):
                return "", last_error
            # Retry transient transport errors (e.g., remote disconnected/reset).
            if attempt < max_retries - 1:
                _sleep_backoff(retry_delay, attempt)
                continue
            return "", last_error
        except Exception as exc:
            return "", f"{type(exc).__name__}: {exc}"

    return "", last_error


def _make_prediction_record(model: str, row: Dict, model_output: str, error: str) -> Dict:
    extra = row.get("extra_info", {}) or {}
    return {
        "uid": str(extra.get("uid", "")),
        "model": model,
        "data_source": str(row.get("data_source", "")),
        "ground_truth": str(row.get("reward_model", {}).get("ground_truth", "")),
        "split": str(extra.get("split", "")),
        "pair_id": str(extra.get("pair_id", "")),
        "action_text": str(extra.get("action_text", "")),
        "question_id": str(extra.get("question_id", "")),
        "question": str(extra.get("question", "")),
        "model_output": model_output,
        "error": error,
        "updated_at": _now(),
    }


def _save_predictions(
    out_path: Path,
    model: str,
    parquet_path: Path,
    pred_map: Dict[str, Dict],
) -> None:
    rows = sorted(pred_map.values(), key=lambda x: x.get("uid", ""))
    payload = {
        "meta": {
            "model": model,
            "parquet_path": str(parquet_path),
            "saved_at": _now(),
            "count": len(rows),
        },
        "records": rows,
    }
    _write_json(out_path, payload)


def infer_one_model(
    *,
    parquet_path: Path,
    model: str,
    out_path: Path,
    runtime: Dict[str, Any],
    max_rows: int,
    retry: bool,
    retry_errors_only: bool,
    concurrency: int,
    save_every: int,
    timeout: float,
    max_tokens: int,
    temperature: float,
    dry_run: bool,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, Any]:
    rows = _load_parquet_rows(parquet_path, max_rows=max_rows)
    existing = _read_existing_predictions(out_path)
    tasks: List[Tuple[str, Dict]] = []

    for row in rows:
        uid = str((row.get("extra_info", {}) or {}).get("uid", "")).strip()
        if not uid:
            continue
        ex = existing.get(uid)
        if _should_retry(ex, retry=retry, retry_errors_only=retry_errors_only):
            tasks.append((uid, row))

    print(
        f"[infer] model={model} rows={len(rows)} existing={len(existing)} pending={len(tasks)} out={out_path}"
    )
    if dry_run:
        return {"total_rows": len(rows), "existing": len(existing), "pending": len(tasks), "errors": 0}

    if not tasks:
        _save_predictions(out_path, model, parquet_path, existing)
        return {"total_rows": len(rows), "existing": len(existing), "pending": 0, "errors": 0}

    completed = 0
    errors = 0

    def _worker(uid: str, row: Dict) -> Tuple[str, Dict]:
        messages = _build_messages(row, runtime=runtime)
        model_output, error = _call_model(
            runtime=runtime,
            messages=messages,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        return uid, _make_prediction_record(model=model, row=row, model_output=model_output, error=error)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_worker, uid, row): uid for uid, row in tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"infer:{_safe_model_tag(model)}", unit="req"):
            uid, record = fut.result()
            existing[uid] = record
            completed += 1
            if record.get("error"):
                errors += 1
            if completed % save_every == 0:
                _save_predictions(out_path, model, parquet_path, existing)

    _save_predictions(out_path, model, parquet_path, existing)
    return {"total_rows": len(rows), "existing": len(existing), "pending": len(tasks), "errors": errors}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Incremental JSON inference for RoboReward VERL parquet and optional metric evaluation."
    )
    p.add_argument("--parquet", type=Path, required=True, help="Input parquet (typically train/val/test.parquet)")
    p.add_argument("--models", nargs="+", required=True, help="Model list to evaluate")
    p.add_argument("--pred-dir", type=Path, default=Path("data/processed/rl_eval/preds"))
    p.add_argument("--metrics-dir", type=Path, default=Path("data/processed/rl_eval/metrics"))
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--retry", action="store_true", help="Force rerun all rows for target model")
    p.add_argument("--retry-errors-only", action="store_true", help="Only rerun missing/error rows")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument(
        "--closed-concurrency-cap",
        type=int,
        default=8,
        help="Max concurrency for closed models (to reduce gateway disconnect/rate-limit failures)",
    )
    p.add_argument(
        "--closed-max-images-per-video",
        type=int,
        default=0,
        help="For closed models, evenly sample each <video> block to at most this many frames (0 disables)",
    )
    p.add_argument(
        "--closed-max-images-total",
        type=int,
        default=0,
        help="Deprecated no-op (kept for backward compatibility; total frame cap is disabled).",
    )
    p.add_argument(
        "--closed-max-images-per-request",
        type=int,
        default=50,
        help="For closed models, cap total images across all <video> blocks in one request (0 disables)",
    )
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument(
        "--timeout",
        type=float,
        default=1200.0,
        help="Per-request timeout in seconds (<=0 disables timeout).",
    )
    p.add_argument("--max-retries", type=int, default=3, help="Max retry attempts on timeout, 429, or 5xx errors")
    p.add_argument("--retry-delay", type=float, default=2.0, help="Base delay between retries in seconds")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--default-host", default=None, help="Fallback host for open models in MODEL_CONFIGS")
    p.add_argument(
        "--default-base-url",
        default=None,
        help="Default base URL for open models in MODEL_CONFIGS. Can also be set with VERL_OPEN_BASE_URL.",
    )
    p.add_argument(
        "--model-base-url",
        nargs="*",
        default=[],
        help="Per-model base_url override, format: model=base_url",
    )
    p.add_argument(
        "--model-api-key",
        nargs="*",
        default=[],
        help="Per-model API key override, format: model=api_key",
    )
    p.add_argument(
        "--model-request-name",
        nargs="*",
        default=[],
        help="Per-model request-name override, format: model=request_model_name",
    )
    p.add_argument("--skip-eval", action="store_true", help="Only run inference, do not compute metrics")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.retry and args.retry_errors_only:
        raise SystemExit("Cannot set both --retry and --retry-errors-only.")
    if args.save_every <= 0:
        raise SystemExit("--save-every must be > 0")

    base_url_map = _parse_kv_list(args.model_base_url)
    api_key_map = _parse_kv_list(args.model_api_key)
    request_name_map = _parse_kv_list(args.model_request_name)

    default_base_url = resolve_default_open_base_url(args.default_base_url)
    default_host = resolve_default_open_host(args.default_host, default_base_url=default_base_url)

    parquet_path = args.parquet.resolve()
    pred_dir = args.pred_dir.resolve()
    metrics_dir = args.metrics_dir.resolve()
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    leaderboard: List[Dict[str, Any]] = []

    for raw_model in args.models:
        model = _canonical_model_name(raw_model)
        runtime = _resolve_runtime(
            model=model,
            default_host=default_host,
            default_base_url=default_base_url,
            base_url_map=base_url_map,
            api_key_map=api_key_map,
            request_name_map=request_name_map,
        )
        if runtime.get("kind") == "closed":
            runtime["closed_max_images_per_video"] = max(0, int(args.closed_max_images_per_video))
            runtime["closed_max_images_per_request"] = max(0, int(args.closed_max_images_per_request))
            if int(args.closed_max_images_total) > 0:
                print(
                    "[warn] --closed-max-images-total is deprecated and ignored. "
                    "Use --closed-max-images-per-video and/or --closed-max-images-per-request instead."
                )
        proxy_mode = "env_proxy(http_proxy/https_proxy)" if runtime.get("kind") == "closed" else "disabled"
        media_mode = (
            "file:// video blocks"
            if runtime.get("kind") != "closed"
            else "data_url image_url blocks (converted from <video> frames)"
        )
        print(
            f"[runtime] model={model} kind={runtime.get('kind')} proxy={proxy_mode} media={media_mode}"
        )
        if runtime.get("kind") == "closed":
            print(
                f"[runtime] model={model} closed frame caps: "
                f"per_video={runtime.get('closed_max_images_per_video')} "
                f"per_request={runtime.get('closed_max_images_per_request')}"
            )
        if runtime.get("kind") == "closed" and "Authorization" not in (runtime.get("headers") or {}):
            print(
                f"[warn] model={model} kind=closed has no Authorization header. "
                "Set OPENAI_API_KEY or --model-api-key model=KEY."
            )
        tag = _safe_model_tag(model)
        pred_path = pred_dir / f"{parquet_path.stem}.{tag}.json"
        model_concurrency = args.concurrency
        if runtime.get("kind") == "closed":
            model_concurrency = min(args.concurrency, max(1, args.closed_concurrency_cap))
            if model_concurrency < args.concurrency:
                print(
                    f"[runtime] model={model} closed concurrency capped: "
                    f"{args.concurrency} -> {model_concurrency}"
                )
        stat = infer_one_model(
            parquet_path=parquet_path,
            model=model,
            out_path=pred_path,
            runtime=runtime,
            max_rows=args.max_rows,
            retry=args.retry,
            retry_errors_only=args.retry_errors_only,
            concurrency=model_concurrency,
            save_every=args.save_every,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            dry_run=args.dry_run,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        )

        if args.dry_run or args.skip_eval:
            continue

        metrics = evaluate_predictions(parquet_path, pred_path)
        metrics_path = metrics_dir / f"{parquet_path.stem}.{tag}.metrics.json"
        _write_json(metrics_path, metrics)

        row = _build_leaderboard_row(
            model=model,
            pred_path=pred_path,
            metrics_path=metrics_path,
            metrics=metrics,
            infer_errors=stat["errors"],
        )
        leaderboard.append(row)
        print(f"[eval] model={model} metrics={metrics_path}")

    if leaderboard:
        leaderboard = sorted(
            leaderboard,
            key=lambda x: (
                -x["overall_reward_mean_at_1"],
                -x["scoreA_reward_mean_at_1"],
                -x["pairA_reward_mean_at_1"],
                -x["pairB_reward_mean_at_1"],
            ),
        )
        task_rankings = _build_task_rankings(leaderboard)
        out = {
            "generated_at": _now(),
            "rows": leaderboard,
            "task_rankings": task_rankings,
            "ranking_policy": {
                "overall": "sort by overall_reward_mean_at_1 desc",
                "scoreA": "sort by scoreA_reward_mean_at_1 desc, then valid_rate/acc/mae",
                "scoreB": "sort by scoreB_reward_mean_at_1 desc, then valid_rate/acc/mae",
                "pairA": "sort by pairA_reward_mean_at_1 desc, then valid_rate/win_acc",
                "pairB": "sort by pairB_reward_mean_at_1 desc, then valid_rate/win_acc",
            },
        }
        board_path = metrics_dir / f"{parquet_path.stem}.leaderboard.json"
        _write_json(board_path, out)

        # Print metric definitions.
        print("\n" + "=" * 80)
        print("Metric definitions:")
        print("  overall  = mean reward across the four evaluation tasks (higher is better)")
        print("  reward   = training reward mean@1 (higher is better)")
        print("  valid    = fraction of outputs that follow the required format (higher is better)")
        print("  mae      = mean absolute error between predicted and gold scores (lower is better)")
        print("  acc0     = exact-match accuracy for score predictions (higher is better)")
        print("  acc1     = tolerance accuracy with |pred-gold| <= 1 (higher is better)")
        print("  win_acc  = accuracy of choosing whether A or B is better (higher is better)")
        print("=" * 80)

        # Print TrustJudge consistency metric definitions.
        print("\n" + "=" * 80)
        print("TrustJudge consistency metrics (ground-truth free; lower is better):")
        print("  Definition 2.1 - Score-Comparison Inconsistency:")
        print("    score_pair = inconsistency rate between score ordering and pairwise judgment")
        print("      - Detects contradictions such as score(A)>score(B) but pair predicts B>A")
        print("  Definition 2.2 - Pairwise Transitivity Inconsistency (k >= 3):")
        print("    ntr_3/4/5  = Non-Transitivity Ratio over k=3/4/5 subsets")
        print("      - Circular: contradiction cycles such as A>B, B>C, C>A")
        print("      - Inequality: equivalence-transitivity violations such as A=B, B=C, A!=C")
        print("  [Type A] pairA - video task-completion comparison (different videos)")
        print("  [Type B] pairB - video QA quality comparison (same video, different answers)")
        print("=" * 80)

        print("\n[leaderboard:overall] Overall ranking (sorted by overall descending)")
        for i, row in enumerate(leaderboard, start=1):
            print(
                f"{i:>2}. {row['model']} | overall={row['overall_reward_mean_at_1']:.4f} "
                f"scoreA={row['scoreA_reward_mean_at_1']:.4f} scoreB={row['scoreB_reward_mean_at_1']:.4f} "
                f"pairA={row['pairA_reward_mean_at_1']:.4f} pairB={row['pairB_reward_mean_at_1']:.4f}"
            )
        for task in ("scoreA", "scoreB", "pairA", "pairB"):
            task_desc = {
                "scoreA": "Video task-completion scoring (1-5)",
                "scoreB": "Video QA quality scoring (1-5)",
                "pairA": "Video comparison - task completion judgment (A/B/C)",
                "pairB": "Video comparison - answer quality judgment (A/B/C)",
            }
            print(f"\n[leaderboard:{task}] {task_desc[task]}")
            for i, row in enumerate(task_rankings[task], start=1):
                if task in {"scoreA", "scoreB"}:
                    print(
                        f"{i:>2}. {row['model']} | reward={row[f'{task}_reward_mean_at_1']:.4f} "
                        f"valid={row[f'{task}_valid_rate']:.4f} mae={row[f'{task}_mae']:.4f} "
                        f"acc0={row[f'{task}_acc0']:.4f} acc1={row[f'{task}_acc1']:.4f}"
                    )
                else:
                    print(
                        f"{i:>2}. {row['model']} | reward={row[f'{task}_reward_mean_at_1']:.4f} "
                        f"valid={row[f'{task}_valid_rate']:.4f} win_acc={row[f'{task}_win_acc']:.4f}"
                    )

        # TrustJudge consistency ranking for Type A, sorted by NTR ascending.
        print(f"\n[leaderboard:trustjudge_A] TrustJudge consistency - Type A (pairA, different videos, lower is better)")
        trustjudge_A_sorted = sorted(
            leaderboard,
            key=lambda x: (
                x.get("trustjudge_A_ntr_3", 1.0),
                x.get("trustjudge_A_ntr_4", 1.0),
                x.get("trustjudge_A_ntr_5", 1.0),
            ),
        )
        for i, row in enumerate(trustjudge_A_sorted, start=1):
            print(
                f"{i:>2}. {row['model']} | "
                f"ntr_3={row.get('trustjudge_A_ntr_3', 0.0):.4f} "
                f"ntr_4={row.get('trustjudge_A_ntr_4', 0.0):.4f} "
                f"ntr_5={row.get('trustjudge_A_ntr_5', 0.0):.4f}"
            )

        # TrustJudge consistency ranking for Type B, sorted by NTR ascending.
        print(f"\n[leaderboard:trustjudge_B] TrustJudge consistency - Type B (pairB, different answers, lower is better)")
        trustjudge_B_sorted = sorted(
            leaderboard,
            key=lambda x: (
                x.get("trustjudge_B_ntr_3", 1.0),
                x.get("trustjudge_B_ntr_4", 1.0),
                x.get("trustjudge_B_ntr_5", 1.0),
            ),
        )
        for i, row in enumerate(trustjudge_B_sorted, start=1):
            print(
                f"{i:>2}. {row['model']} | "
                f"ntr_3={row.get('trustjudge_B_ntr_3', 0.0):.4f} "
                f"ntr_4={row.get('trustjudge_B_ntr_4', 0.0):.4f} "
                f"ntr_5={row.get('trustjudge_B_ntr_5', 0.0):.4f}"
            )

        print(f"[leaderboard] written -> {board_path}")


if __name__ == "__main__":
    main()
