#!/usr/bin/env python3
from __future__ import annotations


import argparse
import json
import math
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from tqdm import tqdm

from verl_common import (
    parse_pair_label_from_output,
    parse_score_from_output,
    swap_pair_label,
)
from verl_infer import (
    _build_messages,
    _canonical_model_name,
    _chat_url,
    _load_parquet_rows,
    _read_existing_predictions,
    _resolve_runtime,
    _safe_model_tag,
    _to_text,
    _write_json,
    evaluate_predictions,
    resolve_default_open_base_url,
    resolve_default_open_host,
)


PAIR_LABELS = ("A", "B", "C")
SCORE_LABELS = ("1", "2", "3", "4", "5")

_ANSWER_BLOCK_RE = re.compile(r"<\s*answer\s*>(.*?)</\s*answer\s*>", re.IGNORECASE | re.DOTALL)
_PAIR_BRACKET_RE = re.compile(r"\[\s*([ABC])\s*\]", re.IGNORECASE)
_WINNER_RE = re.compile(r"\bWINNER\s*:\s*(A|B|C|TIE)\b", re.IGNORECASE)
_SCORE_RE = re.compile(r"(?<!\d)([1-5])(?!\d)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _softmax_normalize(raw: Dict[str, float], labels: Tuple[str, ...]) -> Dict[str, float]:
    total = sum(max(0.0, float(raw.get(label, 0.0))) for label in labels)
    if total <= 0:
        return {label: 0.0 for label in labels}
    return {label: max(0.0, float(raw.get(label, 0.0))) / total for label in labels}


def _argmax_label(probs: Dict[str, float], labels: Tuple[str, ...]) -> str:
    # Deterministic tie-break: keep label order.
    return max(labels, key=lambda label: (float(probs.get(label, 0.0)), -labels.index(label)))


def _clean_candidate_token(token: Any) -> str:
    text = str(token or "")
    text = text.replace("Ġ", " ").replace("▁", " ")
    return text.strip()


def _token_to_score_label(token: Any) -> Optional[str]:
    text = _clean_candidate_token(token)
    if not text:
        return None
    # Accept common answer-token variants such as "4", " [4", "[4]".
    compact = text.strip().strip("`'\"").strip()
    compact = compact.strip("[](){}<>:：,，.。")
    return compact if compact in SCORE_LABELS else None


def _token_to_pair_label(token: Any) -> Optional[str]:
    text = _clean_candidate_token(token)
    if not text:
        return None
    compact = text.strip().strip("`'\"").strip()
    compact = compact.strip("[](){}<>:：,，.。")
    upper = compact.upper()
    if upper == "TIE":
        return "C"
    return upper if upper in PAIR_LABELS else None


def _extract_logprobs_content(response_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    choice = (response_json.get("choices") or [{}])[0]
    logprobs = choice.get("logprobs") or {}
    content = logprobs.get("content")
    if isinstance(content, list):
        return [x for x in content if isinstance(x, dict)]
    return []


def _top_logprob_items(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    # Include the actually generated token; some servers do not repeat it in top_logprobs.
    if "token" in entry and "logprob" in entry:
        items.append({"token": entry.get("token"), "logprob": entry.get("logprob")})

    top = entry.get("top_logprobs")
    if isinstance(top, list):
        for item in top:
            if isinstance(item, dict):
                items.append(item)
    elif isinstance(top, dict):
        for tok, lp in top.items():
            items.append({"token": tok, "logprob": lp})
    return items


def _candidate_probs_from_entry(
    entry: Dict[str, Any],
    *,
    data_source: str,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any]]:
    is_score = data_source in {"scoreA", "scoreB"}
    labels = SCORE_LABELS if is_score else PAIR_LABELS
    mapper = _token_to_score_label if is_score else _token_to_pair_label

    raw = {label: 0.0 for label in labels}
    matched_items: List[Dict[str, Any]] = []
    seen_token_logprobs = set()
    for item in _top_logprob_items(entry):
        token = item.get("token", "")
        label = mapper(token)
        if label is None:
            continue
        logprob = _safe_float(item.get("logprob"), default=float("-inf"))
        if not math.isfinite(logprob):
            continue
        dedupe_key = (str(token), float(logprob))
        if dedupe_key in seen_token_logprobs:
            continue
        seen_token_logprobs.add(dedupe_key)
        prob = math.exp(logprob)
        raw[label] += prob
        matched_items.append({"token": token, "label": label, "logprob": logprob, "prob": prob})

    normalized = _softmax_normalize(raw, labels)
    debug = {
        "generated_token": entry.get("token"),
        "generated_logprob": entry.get("logprob"),
        "matched_top_logprobs": matched_items,
    }
    return raw, normalized, debug


def _answer_label_span(model_output: str, data_source: str) -> Tuple[Optional[str], Optional[Tuple[int, int]], str]:
    """Return parsed answer label and its character span in ``model_output`` if possible."""
    text = str(model_output or "")
    matches = list(_ANSWER_BLOCK_RE.finditer(text))
    answer_match = matches[-1] if matches else None
    if answer_match:
        answer_text = answer_match.group(1) or ""
        answer_start = answer_match.start(1)
    else:
        answer_text = text
        answer_start = 0

    if data_source in {"scoreA", "scoreB"}:
        parsed = parse_score_from_output(text)
        parsed_label = str(parsed) if parsed is not None else None
        m = _SCORE_RE.search(answer_text)
        if m:
            return m.group(1), (answer_start + m.start(1), answer_start + m.end(1)), "regex_score"
        return parsed_label, None, "parsed_score_no_span"

    parsed_label = parse_pair_label_from_output(text)
    m = _PAIR_BRACKET_RE.search(answer_text)
    if m:
        return m.group(1).upper(), (answer_start + m.start(1), answer_start + m.end(1)), "regex_pair_bracket"
    m = _WINNER_RE.search(answer_text)
    if m:
        raw = m.group(1).upper()
        label = "C" if raw == "TIE" else raw
        return label, (answer_start + m.start(1), answer_start + m.end(1)), "regex_pair_winner"
    return parsed_label, None, "parsed_pair_no_span"


def _build_token_offsets(logprobs_content: List[Dict[str, Any]]) -> List[Tuple[int, int, Dict[str, Any]]]:
    offsets: List[Tuple[int, int, Dict[str, Any]]] = []
    cursor = 0
    for entry in logprobs_content:
        token = str(entry.get("token", "") or "")
        start = cursor
        end = cursor + len(token)
        offsets.append((start, end, entry))
        cursor = end
    return offsets


def _find_answer_logprob_entry(
    model_output: str,
    logprobs_content: List[Dict[str, Any]],
    *,
    data_source: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    parsed_label, span, span_source = _answer_label_span(model_output, data_source)
    labels = SCORE_LABELS if data_source in {"scoreA", "scoreB"} else PAIR_LABELS
    mapper = _token_to_score_label if data_source in {"scoreA", "scoreB"} else _token_to_pair_label

    debug: Dict[str, Any] = {
        "parsed_label": parsed_label,
        "label_span": list(span) if span else None,
        "span_source": span_source,
        "locate_method": "",
    }
    if not logprobs_content:
        debug["locate_method"] = "no_logprobs_content"
        return None, debug

    if span is not None:
        for start, end, entry in _build_token_offsets(logprobs_content):
            if end <= span[0] or start >= span[1]:
                continue
            debug["locate_method"] = "char_span_overlap"
            debug["located_token"] = entry.get("token")
            return entry, debug

    # Fallback: find the last generated token after an answer marker that maps to the parsed label.
    parsed_label = parsed_label if parsed_label in labels else None
    if parsed_label:
        answer_pos = str(model_output or "").lower().rfind("<answer")
        offsets = _build_token_offsets(logprobs_content)
        for start, _end, entry in offsets:
            if answer_pos >= 0 and start < answer_pos:
                continue
            if mapper(entry.get("token")) == parsed_label:
                debug["locate_method"] = "token_label_after_answer_marker"
                debug["located_token"] = entry.get("token")
                return entry, debug

        # Last resort: any generated token that maps to the parsed label.
        for _start, _end, entry in offsets:
            if mapper(entry.get("token")) == parsed_label:
                debug["locate_method"] = "token_label_anywhere"
                debug["located_token"] = entry.get("token")
                return entry, debug

    debug["locate_method"] = "not_found"
    return None, debug


def _one_hot_from_parsed(model_output: str, data_source: str) -> Tuple[Dict[str, float], Optional[str]]:
    if data_source in {"scoreA", "scoreB"}:
        labels = SCORE_LABELS
        parsed = parse_score_from_output(model_output)
        label = str(parsed) if parsed is not None else None
    else:
        labels = PAIR_LABELS
        label = parse_pair_label_from_output(model_output)
    probs = {x: 0.0 for x in labels}
    if label in probs:
        probs[label] = 1.0
    return probs, label


def _extract_answer_probs(
    *,
    model_output: str,
    response_json: Dict[str, Any],
    data_source: str,
) -> Dict[str, Any]:
    labels = SCORE_LABELS if data_source in {"scoreA", "scoreB"} else PAIR_LABELS
    logprobs_content = _extract_logprobs_content(response_json)
    entry, locate_debug = _find_answer_logprob_entry(
        model_output,
        logprobs_content,
        data_source=data_source,
    )

    if entry is not None:
        raw, normalized, prob_debug = _candidate_probs_from_entry(entry, data_source=data_source)
        if sum(normalized.values()) > 0:
            return {
                "labels": list(labels),
                "raw_probs": raw,
                "probs": normalized,
                "source": "logprobs",
                "parsed_label": locate_debug.get("parsed_label"),
                "selected_label": _argmax_label(normalized, labels),
                "debug": {**locate_debug, **prob_debug},
            }

    fallback_probs, parsed_label = _one_hot_from_parsed(model_output, data_source)
    return {
        "labels": list(labels),
        "raw_probs": fallback_probs,
        "probs": fallback_probs,
        "source": "fallback_one_hot_from_parsed_answer",
        "parsed_label": parsed_label,
        "selected_label": _argmax_label(fallback_probs, labels) if sum(fallback_probs.values()) > 0 else None,
        "debug": locate_debug,
    }


def _call_model_with_logprobs(
    runtime: Dict[str, Any],
    messages: List[Dict],
    timeout: float,
    max_tokens: int,
    temperature: float,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    top_logprobs: int = 20,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Tuple[str, str, Dict[str, Any]]:
    payload = {
        "model": runtime["request_model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "stream": False,
        "logprobs": True,
        "top_logprobs": int(top_logprobs),
    }

    trust_env_proxy = runtime.get("trust_env_proxy")
    if trust_env_proxy is None:
        trust_env_proxy = runtime.get("kind") == "closed"
    trust_env_proxy = bool(trust_env_proxy)

    if timeout is None or float(timeout) <= 0:
        timeout_config = httpx.Timeout(None)
    else:
        timeout_config = httpx.Timeout(connect=30.0, read=timeout, write=60.0, pool=30.0)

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
            return text, "", data
        except httpx.HTTPStatusError as exc:
            status_code = getattr(exc.response, "status_code", 0)
            body_head = ""
            if exc.response is not None:
                body_head = (exc.response.text or "")[:500].replace("\n", " ")
            last_error = (
                f"HTTPStatusError: status={status_code} "
                f"url='{exc.request.url}' body_head='{body_head}'"
            )
            if attempt < max_retries - 1:
                if status_code == 429:
                    retry_after: Optional[float] = None
                    raw_retry_after = (exc.response.headers.get("retry-after") if exc.response is not None else "") or ""
                    raw_retry_after = raw_retry_after.strip()
                    if raw_retry_after:
                        try:
                            retry_after = float(raw_retry_after)
                        except ValueError:
                            try:
                                retry_at = parsedate_to_datetime(raw_retry_after)
                                if retry_at.tzinfo is None:
                                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                                retry_after = max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
                            except Exception:
                                retry_after = None
                    time.sleep(max(0.0, retry_after) if retry_after is not None else 0.0)
                    if retry_after is None:
                        _sleep_backoff(retry_delay, attempt)
                    continue
                if status_code >= 500:
                    _sleep_backoff(retry_delay, attempt)
                    continue
            return "", last_error, {}
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1:
                _sleep_backoff(retry_delay, attempt)
                continue
            return "", last_error, {}
        except httpx.TransportError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.LocalProtocolError):
                return "", last_error, {}
            if attempt < max_retries - 1:
                _sleep_backoff(retry_delay, attempt)
                continue
            return "", last_error, {}
        except Exception as exc:
            return "", f"{type(exc).__name__}: {exc}", {}

    return "", last_error, {}


def _make_raw_prediction_record(
    *,
    model: str,
    row: Dict[str, Any],
    model_output: str,
    error: str,
    response_json: Dict[str, Any],
) -> Dict[str, Any]:
    extra = row.get("extra_info", {}) or {}
    data_source = str(row.get("data_source", ""))
    answer_probs = _extract_answer_probs(
        model_output=model_output,
        response_json=response_json,
        data_source=data_source,
    )
    return {
        "uid": str(extra.get("uid", "")),
        "model": model,
        "data_source": data_source,
        "ground_truth": str(row.get("reward_model", {}).get("ground_truth", "")),
        "split": str(extra.get("split", "")),
        "pair_id": str(extra.get("pair_id", "")),
        "order": str(extra.get("order", "")),
        "action_text": str(extra.get("action_text", "")),
        "question_id": str(extra.get("question_id", "")),
        "question": str(extra.get("question", "")),
        "model_output": model_output,
        "answer_probs": answer_probs,
        "error": error,
        "updated_at": _now(),
    }


def _save_predictions(out_path: Path, model: str, parquet_path: Path, rows_by_uid: Dict[str, Dict[str, Any]], *, meta_extra: Optional[Dict[str, Any]] = None) -> None:
    rows = sorted(rows_by_uid.values(), key=lambda x: x.get("uid", ""))
    meta = {
        "model": model,
        "parquet_path": str(parquet_path),
        "saved_at": _now(),
        "count": len(rows),
    }
    if meta_extra:
        meta.update(meta_extra)
    _write_json(out_path, {"meta": meta, "records": rows})


def _should_retry_prob(existing: Optional[Dict[str, Any]], *, retry: bool, retry_errors_only: bool) -> bool:
    if retry:
        return True
    if existing is None:
        return True
    model_output = str(existing.get("model_output", "") or "").strip()
    error = str(existing.get("error", "") or "").strip()
    answer_probs = existing.get("answer_probs")
    has_probs = isinstance(answer_probs, dict) and isinstance(answer_probs.get("probs"), dict)
    if retry_errors_only:
        return (not model_output) or bool(error) or (not has_probs)
    return (not model_output) or (not has_probs)


def _compose_score_output(score: str) -> str:
    return (
        "<reason>Selected by inference-time TrustJudge probability aggregation over score label probabilities.</reason>\n"
        f"<answer>Score: [{score}]</answer>"
    )


def _compose_pair_output(label: str) -> str:
    return (
        "<reason>Selected by inference-time TrustJudge probability aggregation over pairwise label probabilities.</reason>\n"
        f"<answer>[{label}]</answer>"
    )


def _row_order(row: Dict[str, Any]) -> str:
    extra = row.get("extra_info", {}) or {}
    order = str(extra.get("order", "") or "").strip()
    if order in {"order_ab", "order_ba"}:
        return order
    uid = str(extra.get("uid", "") or "")
    if uid.endswith("/order_ab"):
        return "order_ab"
    if uid.endswith("/order_ba"):
        return "order_ba"
    return ""


def _prob_block(record: Optional[Dict[str, Any]], labels: Tuple[str, ...]) -> Dict[str, float]:
    if not isinstance(record, dict):
        return {x: 0.0 for x in labels}
    block = record.get("answer_probs") or {}
    probs = block.get("probs") if isinstance(block, dict) else None
    if not isinstance(probs, dict):
        return {x: 0.0 for x in labels}
    return {x: _safe_float(probs.get(x), 0.0) for x in labels}


def _aggregate_raw_predictions(
    *,
    rows: List[Dict[str, Any]],
    raw_records: Dict[str, Dict[str, Any]],
    final_model: str,
) -> Dict[str, Dict[str, Any]]:
    rows_by_uid: Dict[str, Dict[str, Any]] = {}
    pair_buckets: Dict[str, Dict[str, str]] = {}
    for row in rows:
        extra = row.get("extra_info", {}) or {}
        uid = str(extra.get("uid", "") or "").strip()
        if not uid:
            continue
        rows_by_uid[uid] = row
        ds = str(row.get("data_source", ""))
        if ds in {"pairA", "pairB"}:
            pair_id = str(extra.get("pair_id", "") or "").strip()
            order = _row_order(row)
            if pair_id and order in {"order_ab", "order_ba"}:
                bucket = pair_buckets.setdefault(pair_id, {})
                bucket[order] = uid

    final: Dict[str, Dict[str, Any]] = {}

    # Score rows: argmax over 1..5 probabilities.
    for uid, row in rows_by_uid.items():
        ds = str(row.get("data_source", ""))
        if ds not in {"scoreA", "scoreB"}:
            continue
        raw = dict(raw_records.get(uid, {}))
        if not raw:
            continue
        probs = _prob_block(raw, SCORE_LABELS)
        final_score = _argmax_label(probs, SCORE_LABELS) if sum(probs.values()) > 0 else str(parse_score_from_output(raw.get("model_output", "")) or "")
        out = dict(raw)
        out["model"] = final_model
        out["model_output_raw"] = raw.get("model_output", "")
        out["model_output"] = _compose_score_output(final_score) if final_score in SCORE_LABELS else raw.get("model_output", "")
        out["trustjudge_prob_meta"] = {
            "task": ds,
            "method": "score_argmax_answer_probs",
            "final_score": final_score,
            "score_probs": probs,
            "answer_probs_source": (raw.get("answer_probs") or {}).get("source"),
        }
        final[uid] = out

    # Pair rows: TrustJudge AB/BA probability aggregation.
    processed_pair_uids = set()
    for pair_id, bucket in pair_buckets.items():
        uid_ab = bucket.get("order_ab", "")
        uid_ba = bucket.get("order_ba", "")
        raw_ab = raw_records.get(uid_ab)
        raw_ba = raw_records.get(uid_ba)
        probs_ab = _prob_block(raw_ab, PAIR_LABELS)
        probs_ba = _prob_block(raw_ba, PAIR_LABELS)
        probs_ba_norm = {"A": probs_ba["B"], "B": probs_ba["A"], "C": probs_ba["C"]}
        merged = {x: probs_ab.get(x, 0.0) + probs_ba_norm.get(x, 0.0) for x in PAIR_LABELS}

        if sum(merged.values()) <= 0:
            # Fallback if neither side has usable probability.
            fallback = parse_pair_label_from_output((raw_ab or raw_ba or {}).get("model_output", ""))
            canonical = fallback if fallback in PAIR_LABELS else "C"
        else:
            canonical = _argmax_label(merged, PAIR_LABELS)

        for order, uid in (("order_ab", uid_ab), ("order_ba", uid_ba)):
            if not uid:
                continue
            raw = dict(raw_records.get(uid, {}))
            if not raw:
                continue
            label_for_order = canonical if order == "order_ab" else (swap_pair_label(canonical) or "C")
            out = dict(raw)
            out["model"] = final_model
            out["model_output_raw"] = raw.get("model_output", "")
            out["model_output"] = _compose_pair_output(label_for_order)
            out["trustjudge_prob_meta"] = {
                "task": raw.get("data_source"),
                "method": "pair_ab_ba_trustjudge_option_b_answer_probs",
                "pair_id": pair_id,
                "order": order,
                "canonical_label": canonical,
                "label_for_order": label_for_order,
                "probs_ab": probs_ab,
                "probs_ba": probs_ba,
                "probs_ba_norm_to_ab": probs_ba_norm,
                "merged_probs": merged,
                "answer_probs_source": (raw.get("answer_probs") or {}).get("source"),
            }
            final[uid] = out
            processed_pair_uids.add(uid)

    # Safety fallback for any pair row without a valid pair bucket.
    for uid, row in rows_by_uid.items():
        ds = str(row.get("data_source", ""))
        if ds not in {"pairA", "pairB"} or uid in processed_pair_uids:
            continue
        raw = dict(raw_records.get(uid, {}))
        if not raw:
            continue
        probs = _prob_block(raw, PAIR_LABELS)
        label = _argmax_label(probs, PAIR_LABELS) if sum(probs.values()) > 0 else parse_pair_label_from_output(raw.get("model_output", "")) or "C"
        raw["model"] = final_model
        raw["model_output_raw"] = raw.get("model_output", "")
        raw["model_output"] = _compose_pair_output(label)
        raw["trustjudge_prob_meta"] = {
            "task": ds,
            "method": "pair_single_side_argmax_answer_probs_fallback",
            "label_for_order": label,
            "pair_probs": probs,
            "answer_probs_source": (raw.get("answer_probs") or {}).get("source"),
        }
        final[uid] = raw

    return final


def infer_one_model_prob(
    *,
    parquet_path: Path,
    model: str,
    final_model: str,
    raw_path: Path,
    final_path: Path,
    runtime: Dict[str, Any],
    max_rows: int,
    retry: bool,
    retry_errors_only: bool,
    concurrency: int,
    save_every: int,
    timeout: float,
    max_tokens: int,
    temperature: float,
    frequency_penalty: float,
    presence_penalty: float,
    top_logprobs: int,
    dry_run: bool,
    max_retries: int,
    retry_delay: float,
) -> Dict[str, Any]:
    rows = _load_parquet_rows(parquet_path, max_rows=max_rows)
    raw_existing = _read_existing_predictions(raw_path)
    tasks: List[Tuple[str, Dict[str, Any]]] = []

    for row in rows:
        uid = str((row.get("extra_info", {}) or {}).get("uid", "")).strip()
        if not uid:
            continue
        ex = raw_existing.get(uid)
        if _should_retry_prob(ex, retry=retry, retry_errors_only=retry_errors_only):
            tasks.append((uid, row))

    print(
        f"[infer-trustjudge-prob] model={model} rows={len(rows)} "
        f"raw_existing={len(raw_existing)} pending={len(tasks)} raw={raw_path} final={final_path}"
    )
    if dry_run:
        return {"total_rows": len(rows), "existing": len(raw_existing), "pending": len(tasks), "errors": 0}

    completed = 0
    errors = 0

    def _worker(uid: str, row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        messages = _build_messages(row, runtime=runtime)
        model_output, error, response_json = _call_model_with_logprobs(
            runtime=runtime,
            messages=messages,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            top_logprobs=top_logprobs,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        return uid, _make_raw_prediction_record(
            model=model,
            row=row,
            model_output=model_output,
            error=error,
            response_json=response_json,
        )

    if tasks:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(_worker, uid, row): uid for uid, row in tasks}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"infer-tjprob:{_safe_model_tag(model)}", unit="req"):
                uid, record = fut.result()
                raw_existing[uid] = record
                completed += 1
                if record.get("error"):
                    errors += 1
                if completed % save_every == 0:
                    _save_predictions(
                        raw_path,
                        model,
                        parquet_path,
                        raw_existing,
                        meta_extra={
                            "variant": "raw_one_pass_with_answer_logprobs",
                            "top_logprobs": int(top_logprobs),
                            "temperature": float(temperature),
                        },
                    )

    _save_predictions(
        raw_path,
        model,
        parquet_path,
        raw_existing,
        meta_extra={
            "variant": "raw_one_pass_with_answer_logprobs",
            "top_logprobs": int(top_logprobs),
            "temperature": float(temperature),
        },
    )

    final_records = _aggregate_raw_predictions(rows=rows, raw_records=raw_existing, final_model=final_model)
    _save_predictions(
        final_path,
        final_model,
        parquet_path,
        final_records,
        meta_extra={
            "variant": "inference_time_trustjudge_probability_aggregation",
            "base_model": model,
            "raw_predictions": str(raw_path),
            "top_logprobs": int(top_logprobs),
            "temperature": float(temperature),
        },
    )

    extracted = sum(
        1
        for rec in raw_existing.values()
        if isinstance(rec.get("answer_probs"), dict) and rec["answer_probs"].get("source") == "logprobs"
    )
    fallback = sum(
        1
        for rec in raw_existing.values()
        if isinstance(rec.get("answer_probs"), dict) and rec["answer_probs"].get("source") != "logprobs"
    )
    print(
        f"[infer-trustjudge-prob] wrote final={final_path} final_records={len(final_records)} "
        f"logprob_extracted={extracted} fallback={fallback} errors={errors}"
    )
    return {"total_rows": len(rows), "existing": len(raw_existing), "pending": len(tasks), "errors": errors}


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-pass vLLM logprob inference + TrustJudge probability aggregation for RoboReward."
    )
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--pred-dir", type=Path, required=True)
    p.add_argument("--raw-pred-dir", type=Path, default=None)
    p.add_argument("--metrics-dir", type=Path, default=None)
    p.add_argument("--output-model-suffix", default="_trustjudge_prob")

    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--retry", action="store_true")
    p.add_argument("--retry-errors-only", action="store_true")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--closed-concurrency-cap", type=int, default=8)
    p.add_argument("--closed-max-images-per-video", type=int, default=0)
    p.add_argument("--closed-max-images-per-request", type=int, default=50)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--timeout", type=float, default=1200.0)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--retry-delay", type=float, default=2.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--frequency-penalty", type=float, default=0.5)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--top-logprobs", type=int, default=20)

    p.add_argument("--default-host", default=None)
    p.add_argument(
        "--default-base-url",
        default=None,
        help="Default base URL for open models in MODEL_CONFIGS. Can also be set with VERL_OPEN_BASE_URL.",
    )
    p.add_argument("--model-base-url", nargs="*", default=[])
    p.add_argument("--model-api-key", nargs="*", default=[])
    p.add_argument("--model-request-name", nargs="*", default=[])
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.retry and args.retry_errors_only:
        raise SystemExit("Cannot set both --retry and --retry-errors-only.")
    if args.save_every <= 0:
        raise SystemExit("--save-every must be > 0")
    if args.top_logprobs <= 0:
        raise SystemExit("--top-logprobs must be > 0")

    base_url_map = _parse_kv_list(args.model_base_url)
    api_key_map = _parse_kv_list(args.model_api_key)
    request_name_map = _parse_kv_list(args.model_request_name)

    default_base_url = resolve_default_open_base_url(args.default_base_url)
    default_host = resolve_default_open_host(args.default_host, default_base_url=default_base_url)
    parquet_path = args.parquet.resolve()
    pred_dir = args.pred_dir.resolve()
    raw_pred_dir = args.raw_pred_dir.resolve() if args.raw_pred_dir else (pred_dir / "_raw_logprobs")
    metrics_dir = args.metrics_dir.resolve() if args.metrics_dir else (pred_dir / "metrics")
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for raw_model in args.models:
        model = _canonical_model_name(raw_model)
        final_model = f"{model}{args.output_model_suffix}"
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

        print(
            f"[runtime] model={model} final_model={final_model} kind={runtime.get('kind')} "
            f"base_url={runtime.get('base_url')} top_logprobs={args.top_logprobs}"
        )
        model_concurrency = args.concurrency
        if runtime.get("kind") == "closed":
            model_concurrency = min(args.concurrency, max(1, args.closed_concurrency_cap))

        raw_tag = _safe_model_tag(model)
        final_tag = _safe_model_tag(final_model)
        raw_path = raw_pred_dir / f"{parquet_path.stem}.{raw_tag}.raw_logprobs.json"
        final_path = pred_dir / f"{parquet_path.stem}.{final_tag}.json"

        stat = infer_one_model_prob(
            parquet_path=parquet_path,
            model=model,
            final_model=final_model,
            raw_path=raw_path,
            final_path=final_path,
            runtime=runtime,
            max_rows=args.max_rows,
            retry=args.retry,
            retry_errors_only=args.retry_errors_only,
            concurrency=model_concurrency,
            save_every=args.save_every,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            frequency_penalty=args.frequency_penalty,
            presence_penalty=args.presence_penalty,
            top_logprobs=args.top_logprobs,
            dry_run=args.dry_run,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        )

        if args.dry_run or args.skip_eval:
            continue

        metrics = evaluate_predictions(parquet_path, final_path)
        metrics_path = metrics_dir / f"{parquet_path.stem}.{final_tag}.metrics.json"
        _write_json(metrics_path, metrics)
        print(f"[eval] model={final_model} metrics={metrics_path} errors={stat['errors']}")


if __name__ == "__main__":
    main()
