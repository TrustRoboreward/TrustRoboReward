#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from verl_common import (
    parse_pair_label_from_output,
    parse_score_from_output,
    round_half_up,
    swap_pair_label,
)
from verl_eval import evaluate_predictions, read_prediction_rows, write_jsonl
from verl_infer import (
    _build_messages,
    _call_model,
    _canonical_model_name,
    _load_parquet_rows,
    _parse_kv_list,
    _resolve_runtime,
    _safe_model_tag,
    resolve_default_open_base_url,
    resolve_default_open_host,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_pred_map(path: Path, model: str, parquet_path: Path, pred_map: Dict[str, Dict[str, Any]]) -> None:
    rows = sorted(pred_map.values(), key=lambda x: str(x.get("uid", "")))
    _save_rows(path, rows, model, parquet_path)


def _save_rows(path: Path, rows: List[Dict[str, Any]], model: str, parquet_path: Path) -> None:
    if path.suffix == ".jsonl":
        write_jsonl(path, rows)
        return
    payload = {
        "meta": {
            "model": model,
            "parquet_path": str(parquet_path),
            "saved_at": _now(),
            "count": len(rows),
        },
        "records": rows,
    }
    _write_json(path, payload)


def _model_matches(row_model: str, target_model: str) -> bool:
    a = str(row_model or "").strip()
    b = str(target_model or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    return _canonical_model_name(a) == _canonical_model_name(b)


def _canonical_from_two_orders(label_ab: Optional[str], label_ba: Optional[str]) -> str:
    if label_ab not in {"A", "B", "C"} or label_ba not in {"A", "B", "C"}:
        return "C"
    label_ba_norm = swap_pair_label(label_ba)
    if label_ab == "A" and label_ba_norm == "A":
        return "A"
    if label_ab == "B" and label_ba_norm == "B":
        return "B"
    return "C"


def _format_pair_output(label: str, reason: str) -> str:
    label = label if label in {"A", "B", "C"} else "C"
    safe_reason = (reason or "repaired").strip()[:500]
    return f"<reason>{safe_reason}</reason>\n<answer>[{label}]</answer>"


def _normalize_score(value: Optional[int], default: int = 3) -> int:
    if value is None:
        return default
    try:
        iv = int(value)
    except Exception:
        return default
    if iv < 1:
        return 1
    if iv > 5:
        return 5
    return iv


def _format_score_output(score: int, reason: str) -> str:
    s = _normalize_score(score)
    safe_reason = (reason or "repaired").strip()[:500]
    return f"<reason>{safe_reason}</reason>\n<answer>Score: [{s}]</answer>"


def _pair_id_from_extra(extra: Dict[str, Any]) -> str:
    pair_id = str(extra.get("pair_id", "") or "").strip()
    if pair_id:
        return pair_id
    uid = str(extra.get("uid", "") or "").strip()
    if uid and "/" in uid:
        base, tail = uid.rsplit("/", 1)
        if tail in {"order_ab", "order_ba"}:
            return base
    return uid


def _order_from_extra(extra: Dict[str, Any]) -> str:
    order = str(extra.get("order", "") or "").strip()
    if order in {"order_ab", "order_ba"}:
        return order
    uid = str(extra.get("uid", "") or "").strip()
    if uid.endswith("/order_ab"):
        return "order_ab"
    if uid.endswith("/order_ba"):
        return "order_ba"
    return ""


def _build_all_pair_entries(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    buckets: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in rows:
        data_source = str(row.get("data_source", "") or "")
        if data_source not in {"pairA", "pairB"}:
            continue
        extra = row.get("extra_info", {}) or {}
        uid = str(extra.get("uid", "") or "").strip()
        if not uid:
            continue
        pair_id = _pair_id_from_extra(extra)
        if not pair_id:
            continue
        order = _order_from_extra(extra)
        if order not in {"order_ab", "order_ba"}:
            continue
        key = (data_source, pair_id)
        slot = buckets.setdefault(
            key,
            {
                "data_source": data_source,
                "pair_id": pair_id,
                "order_ab_uid": "",
                "order_ba_uid": "",
            },
        )
        slot[f"{order}_uid"] = uid

    pairs: List[Dict[str, str]] = []
    missing_orders: List[Dict[str, Any]] = []
    for slot in buckets.values():
        uid_ab = str(slot.get("order_ab_uid", "") or "")
        uid_ba = str(slot.get("order_ba_uid", "") or "")
        if uid_ab and uid_ba:
            pairs.append(slot)
        else:
            missing_orders.append(
                {
                    "data_source": str(slot.get("data_source", "") or ""),
                    "pair_id": str(slot.get("pair_id", "") or ""),
                    "order_ab_uid": uid_ab,
                    "order_ba_uid": uid_ba,
                }
            )

    pairs.sort(key=lambda x: (str(x.get("data_source", "")), str(x.get("pair_id", ""))))
    missing_orders.sort(key=lambda x: (str(x.get("data_source", "")), str(x.get("pair_id", ""))))
    return pairs, missing_orders


def _build_all_score_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for row in rows:
        data_source = str(row.get("data_source", "") or "")
        if data_source not in {"scoreA", "scoreB"}:
            continue
        extra = row.get("extra_info", {}) or {}
        uid = str(extra.get("uid", "") or "").strip()
        if not uid:
            continue
        entries.append(
            {
                "data_source": data_source,
                "uid": uid,
            }
        )
    entries.sort(key=lambda x: (str(x.get("data_source", "")), str(x.get("uid", ""))))
    return entries


def _call_one(
    runtime: Dict[str, Any],
    row: Dict[str, Any],
    *,
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_delay: float,
) -> Tuple[str, str]:
    messages = _build_messages(row, runtime=runtime)
    return _call_model(
        runtime=runtime,
        messages=messages,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def _evaluate_with_map(
    parquet_path: Path,
    pred_map: Dict[str, Dict[str, Any]],
    tmp_path: Path,
) -> Dict[str, Any]:
    payload = {
        "meta": {
            "saved_at": _now(),
            "count": len(pred_map),
        },
        "records": sorted(pred_map.values(), key=lambda x: str(x.get("uid", ""))),
    }
    _write_json(tmp_path, payload)
    return evaluate_predictions(parquet_path, tmp_path)


def _extract_rates(metrics: Dict[str, Any]) -> Dict[str, float]:
    trustjudge = metrics.get("trustjudge_consistency", {})
    score_A = trustjudge.get("score_conflict_A", trustjudge.get("score_pair_A", {}))
    score_B = trustjudge.get("score_conflict_B", trustjudge.get("score_pair_B", {}))
    nt_A = trustjudge.get("non_transitivity_A", {})
    nt_B = trustjudge.get("non_transitivity_B", {})
    pair_A = trustjudge.get("pairwise_A", {})
    pair_B = trustjudge.get("pairwise_B", {})

    def _safe(x: Any) -> float:
        try:
            return float(x)
        except Exception:
            return 0.0

    return {
        "score_conflict_A": _safe(score_A.get("conflict_proportion", score_A.get("inconsistency_rate", 0.0))),
        "score_conflict_B": _safe(score_B.get("conflict_proportion", score_B.get("inconsistency_rate", 0.0))),
        "non_transitivity_A_k3": _safe(nt_A.get("k3", {}).get("non_transitive_proportion", pair_A.get("ntr_3", {}).get("ntr", 0.0))),
        "non_transitivity_A_k4": _safe(nt_A.get("k4", {}).get("non_transitive_proportion", pair_A.get("ntr_4", {}).get("ntr", 0.0))),
        "non_transitivity_A_k5": _safe(nt_A.get("k5", {}).get("non_transitive_proportion", pair_A.get("ntr_5", {}).get("ntr", 0.0))),
        "non_transitivity_B_k3": _safe(nt_B.get("k3", {}).get("non_transitive_proportion", pair_B.get("ntr_3", {}).get("ntr", 0.0))),
        "non_transitivity_B_k4": _safe(nt_B.get("k4", {}).get("non_transitive_proportion", pair_B.get("ntr_4", {}).get("ntr", 0.0))),
        "non_transitivity_B_k5": _safe(nt_B.get("k5", {}).get("non_transitive_proportion", pair_B.get("ntr_5", {}).get("ntr", 0.0))),
    }


def _rate_delta(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, before_val in before.items():
        after_val = float(after.get(key, 0.0))
        out[key] = round(after_val - float(before_val), 6)
    return out


def _update_repaired_record(
    pred_map: Dict[str, Dict[str, Any]],
    uid: str,
    row: Dict[str, Any],
    repair_model: str,
    output_model: str,
    new_output: str,
    meta: Dict[str, Any],
) -> None:
    rec = copy.deepcopy(pred_map.get(uid, {}))
    old_output = str(rec.get("model_output", "") or "")

    if not rec:
        extra = row.get("extra_info", {}) or {}
        rec = {
            "uid": uid,
            "model": repair_model,
            "data_source": str(row.get("data_source", "")),
            "ground_truth": str(row.get("reward_model", {}).get("ground_truth", "")),
            "split": str(extra.get("split", "")),
            "pair_id": str(extra.get("pair_id", "")),
            "action_text": str(extra.get("action_text", "")),
            "question_id": str(extra.get("question_id", "")),
            "question": str(extra.get("question", "")),
        }

    if "model_output_raw" not in rec:
        rec["model_output_raw"] = old_output
    rec["model"] = output_model or str(rec.get("model", "") or repair_model)
    rec["model_output"] = new_output
    rec["error"] = ""
    rec["repair_meta_json"] = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    rec["repair_updated_at"] = _now()
    pred_map[uid] = rec


def _repair_pair_once_worker(
    pair: Dict[str, Any],
    rows_by_uid: Dict[str, Dict[str, Any]],
    runtime: Dict[str, Any],
    *,
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_delay: float,
) -> Dict[str, Any]:
    uid_ab = pair.get("order_ab_uid", "")
    uid_ba = pair.get("order_ba_uid", "")
    row_ab = rows_by_uid.get(uid_ab)
    row_ba = rows_by_uid.get(uid_ba)
    if row_ab is None or row_ba is None:
        return {
            "pair_id": pair.get("pair_id", ""),
            "skip": True,
            "reason": "missing_pair_rows",
        }

    out_ab, err_ab = _call_one(
        runtime,
        row_ab,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
    out_ba, err_ba = _call_one(
        runtime,
        row_ba,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
    label_ab = parse_pair_label_from_output(out_ab)
    label_ba = parse_pair_label_from_output(out_ba)
    canonical = _canonical_from_two_orders(label_ab, label_ba)

    return {
        "pair_id": pair.get("pair_id", ""),
        "skip": False,
        "uid_ab": uid_ab,
        "uid_ba": uid_ba,
        "canonical": canonical,
        "output_ab": out_ab,
        "output_ba": out_ba,
        "error_ab": err_ab,
        "error_ba": err_ba,
        "label_ab": label_ab,
        "label_ba": label_ba,
    }


def _repair_pair_k_worker(
    pair: Dict[str, Any],
    rows_by_uid: Dict[str, Dict[str, Any]],
    runtime: Dict[str, Any],
    *,
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_delay: float,
    k: int,
) -> Dict[str, Any]:
    uid_ab = pair.get("order_ab_uid", "")
    uid_ba = pair.get("order_ba_uid", "")
    row_ab = rows_by_uid.get(uid_ab)
    row_ba = rows_by_uid.get(uid_ba)
    if row_ab is None or row_ba is None:
        return {
            "pair_id": pair.get("pair_id", ""),
            "skip": True,
            "reason": "missing_pair_rows",
        }

    counts_ab = {"A": 0, "B": 0, "C": 0}
    counts_ba = {"A": 0, "B": 0, "C": 0}
    raw_ab: List[str] = []
    raw_ba: List[str] = []
    err_ab: List[str] = []
    err_ba: List[str] = []

    for _ in range(k):
        out_ab, e_ab = _call_one(
            runtime,
            row_ab,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        out_ba, e_ba = _call_one(
            runtime,
            row_ba,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        raw_ab.append(out_ab)
        raw_ba.append(out_ba)
        err_ab.append(e_ab)
        err_ba.append(e_ba)

        lab_ab = parse_pair_label_from_output(out_ab)
        lab_ba = parse_pair_label_from_output(out_ba)
        if lab_ab in counts_ab:
            counts_ab[lab_ab] += 1
        if lab_ba in counts_ba:
            counts_ba[lab_ba] += 1

    probs_ab = {k_: counts_ab[k_] / float(k) for k_ in ("A", "B", "C")}
    probs_ba = {k_: counts_ba[k_] / float(k) for k_ in ("A", "B", "C")}
    probs_ba_norm = {
        "A": probs_ba["B"],
        "B": probs_ba["A"],
        "C": probs_ba["C"],
    }
    merged = {k_: probs_ab[k_] + probs_ba_norm[k_] for k_ in ("A", "B", "C")}

    ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
    canonical = ranked[0][0]
    if len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) < 1e-12:
        canonical = "C"

    return {
        "pair_id": pair.get("pair_id", ""),
        "skip": False,
        "uid_ab": uid_ab,
        "uid_ba": uid_ba,
        "canonical": canonical,
        "counts_ab": counts_ab,
        "counts_ba": counts_ba,
        "probs_ab": probs_ab,
        "probs_ba": probs_ba,
        "probs_ba_norm": probs_ba_norm,
        "merged": merged,
        "raw_ab": raw_ab,
        "raw_ba": raw_ba,
        "error_ab": err_ab,
        "error_ba": err_ba,
    }


def _repair_score_once_worker(
    item: Dict[str, Any],
    rows_by_uid: Dict[str, Dict[str, Any]],
    runtime: Dict[str, Any],
    *,
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_delay: float,
) -> Dict[str, Any]:
    uid = str(item.get("uid", "") or "")
    row = rows_by_uid.get(uid)
    if row is None:
        return {
            "uid": uid,
            "skip": True,
            "reason": "missing_score_row",
        }

    out, err = _call_one(
        runtime,
        row,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
    parsed = parse_score_from_output(out)
    final_score = _normalize_score(parsed, default=3)
    return {
        "uid": uid,
        "skip": False,
        "final_score": final_score,
        "raw_output": out,
        "raw_error": err,
        "raw_score": parsed,
    }


def _repair_score_k_worker(
    item: Dict[str, Any],
    rows_by_uid: Dict[str, Dict[str, Any]],
    runtime: Dict[str, Any],
    *,
    timeout: float,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_delay: float,
    k: int,
) -> Dict[str, Any]:
    uid = str(item.get("uid", "") or "")
    row = rows_by_uid.get(uid)
    if row is None:
        return {
            "uid": uid,
            "skip": True,
            "reason": "missing_score_row",
        }

    raw_outputs: List[str] = []
    raw_errors: List[str] = []
    parsed_scores: List[Optional[int]] = []
    used_scores: List[int] = []
    for _ in range(k):
        out, err = _call_one(
            runtime,
            row,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        raw_outputs.append(out)
        raw_errors.append(err)
        parsed = parse_score_from_output(out)
        parsed_scores.append(parsed)
        used_scores.append(_normalize_score(parsed, default=3))

    mean_score = sum(used_scores) / float(k)
    final_score = _normalize_score(round_half_up(mean_score), default=3)
    return {
        "uid": uid,
        "skip": False,
        "final_score": final_score,
        "mean_score": mean_score,
        "parsed_scores": parsed_scores,
        "used_scores": used_scores,
        "raw_outputs": raw_outputs,
        "raw_errors": raw_errors,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Re-run all scoreA/scoreB/pairA/pairB samples with a stronger model and overwrite repaired outputs."
        )
    )
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument(
        "--predictions-json",
        type=Path,
        default=None,
        help="Prediction file to update. If omitted, use --pred-dir/<parquet_stem>.<model>.json",
    )
    p.add_argument("--pred-dir", type=Path, default=Path("data/processed/rl_eval/preds"))
    p.add_argument("--repair-model", type=str, required=True)
    p.add_argument(
        "--target-model",
        type=str,
        default=None,
        help="Only rewrite this model's rows in the prediction file (required if file has multiple models).",
    )
    p.add_argument("--mode", choices=["once", "k", "both"], default="both")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-rows", type=int, default=0, help="Only load first N parquet rows (0 = all)")
    p.add_argument("--max-pairs", type=int, default=0, help="Only process first N pair_ids (0 = all)")
    p.add_argument("--max-conflicts", type=int, default=0, help=argparse.SUPPRESS)  # deprecated alias
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--timeout", type=float, default=1200.0, help="Per-request timeout in seconds (<=0 disables timeout).")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--retry-delay", type=float, default=2.0)
    p.add_argument("--default-host", default=None)
    p.add_argument(
        "--default-base-url",
        default=None,
        help="Default base URL for open models in MODEL_CONFIGS. Can also be set with VERL_OPEN_BASE_URL.",
    )
    p.add_argument("--model-base-url", nargs="*", default=[])
    p.add_argument("--model-api-key", nargs="*", default=[])
    p.add_argument("--model-request-name", nargs="*", default=[])
    p.add_argument("--closed-max-images-per-video", type=int, default=0)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.k <= 0:
        raise SystemExit("--k must be > 0")

    repair_model = _canonical_model_name(args.repair_model)
    parquet_path = args.parquet.resolve()
    if args.predictions_json is not None:
        pred_path = args.predictions_json.resolve()
    else:
        pred_dir = args.pred_dir.resolve()
        pred_dir.mkdir(parents=True, exist_ok=True)
        default_tag_source = str(args.target_model or repair_model or "model")
        pred_path = pred_dir / f"{parquet_path.stem}.{_safe_model_tag(default_tag_source)}.json"

    all_pred_rows: List[Dict[str, Any]] = []
    if pred_path.exists():
        all_pred_rows = read_prediction_rows(pred_path)
    models_in_file = sorted(
        {str(r.get("model", "") or "").strip() for r in all_pred_rows if isinstance(r, dict) and r.get("model")}
    )

    if args.target_model:
        target_model = str(args.target_model).strip()
    else:
        if len(models_in_file) > 1:
            raise SystemExit(
                f"Found multiple models in prediction file: {models_in_file}. "
                "Please set --target-model."
            )
        target_model = models_in_file[0] if models_in_file else repair_model

    selected_rows = [
        dict(r)
        for r in all_pred_rows
        if isinstance(r, dict)
        and r.get("uid")
        and (not target_model or _model_matches(str(r.get("model", "")), target_model))
    ]
    pred_map = {str(r.get("uid", "")): dict(r) for r in selected_rows}
    rows = _load_parquet_rows(parquet_path, max_rows=max(0, int(args.max_rows)))
    rows_by_uid = {
        str((r.get("extra_info", {}) or {}).get("uid", "")): r
        for r in rows
        if (r.get("extra_info", {}) or {}).get("uid")
    }

    score_entries = _build_all_score_entries(rows)
    pair_entries, missing_pair_entries = _build_all_pair_entries(rows)
    max_pairs = max(0, int(args.max_pairs))
    if max_pairs <= 0 and int(args.max_conflicts) > 0:
        max_pairs = int(args.max_conflicts)
    if max_pairs > 0:
        pair_entries = pair_entries[:max_pairs]

    if not score_entries and not pair_entries:
        print("[repair] no valid score/pair entries found.")
        return

    tmp_dir = pred_path.parent / ".repair_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    before_metrics = _evaluate_with_map(parquet_path, pred_map, tmp_dir / "before.metrics_input.json")

    base_url_map = _parse_kv_list(args.model_base_url)
    api_key_map = _parse_kv_list(args.model_api_key)
    request_name_map = _parse_kv_list(args.model_request_name)

    default_base_url = resolve_default_open_base_url(args.default_base_url)
    default_host = resolve_default_open_host(args.default_host, default_base_url=default_base_url)
    runtime = _resolve_runtime(
        model=repair_model,
        default_host=default_host,
        default_base_url=default_base_url,
        base_url_map=base_url_map,
        api_key_map=api_key_map,
        request_name_map=request_name_map,
    )
    if runtime.get("kind") == "closed":
        runtime["closed_max_images_per_video"] = max(0, int(args.closed_max_images_per_video))

    print(
        f"[repair] target_model={target_model or '<unknown>'} "
        f"repair_model={repair_model} score_entries={len(score_entries)} "
        f"pair_entries={len(pair_entries)} "
        f"missing_pair_entries={len(missing_pair_entries)} mode={args.mode}"
    )
    if args.dry_run:
        return

    once_map: Optional[Dict[str, Dict[str, Any]]] = None
    k_map: Optional[Dict[str, Dict[str, Any]]] = None
    once_pair_meta: List[Dict[str, Any]] = []
    once_score_meta: List[Dict[str, Any]] = []
    k_pair_meta: List[Dict[str, Any]] = []
    k_score_meta: List[Dict[str, Any]] = []

    if args.mode in {"once", "both"}:
        once_map = copy.deepcopy(pred_map)
        if pair_entries:
            with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
                futs = [
                    ex.submit(
                        _repair_pair_once_worker,
                        pair,
                        rows_by_uid,
                        runtime,
                        timeout=args.timeout,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        max_retries=args.max_retries,
                        retry_delay=args.retry_delay,
                    )
                    for pair in pair_entries
                ]
                for fut in as_completed(futs):
                    item = fut.result()
                    once_pair_meta.append(item)
                    if item.get("skip"):
                        continue
                    canonical = item.get("canonical", "C")
                    uid_ab = item.get("uid_ab", "")
                    uid_ba = item.get("uid_ba", "")
                    row_ab = rows_by_uid.get(uid_ab)
                    row_ba = rows_by_uid.get(uid_ba)
                    if row_ab is None or row_ba is None:
                        continue
                    out_ab = _format_pair_output(canonical, "repaired_once")
                    out_ba = _format_pair_output(swap_pair_label(canonical) or "C", "repaired_once")
                    _update_repaired_record(
                        once_map,
                        uid_ab,
                        row_ab,
                        repair_model,
                        target_model,
                        out_ab,
                        {
                            "repair_target": "pair",
                            "repair_mode": "once",
                            "temperature": args.temperature,
                            "raw_output": item.get("output_ab", ""),
                            "raw_error": item.get("error_ab", ""),
                            "raw_label": item.get("label_ab"),
                            "canonical_label": canonical,
                        },
                    )
                    _update_repaired_record(
                        once_map,
                        uid_ba,
                        row_ba,
                        repair_model,
                        target_model,
                        out_ba,
                        {
                            "repair_target": "pair",
                            "repair_mode": "once",
                            "temperature": args.temperature,
                            "raw_output": item.get("output_ba", ""),
                            "raw_error": item.get("error_ba", ""),
                            "raw_label": item.get("label_ba"),
                            "canonical_label": canonical,
                        },
                    )

        if score_entries:
            with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
                futs = [
                    ex.submit(
                        _repair_score_once_worker,
                        item,
                        rows_by_uid,
                        runtime,
                        timeout=args.timeout,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        max_retries=args.max_retries,
                        retry_delay=args.retry_delay,
                    )
                    for item in score_entries
                ]
                for fut in as_completed(futs):
                    item = fut.result()
                    once_score_meta.append(item)
                    if item.get("skip"):
                        continue
                    uid = str(item.get("uid", "") or "")
                    row = rows_by_uid.get(uid)
                    if row is None:
                        continue
                    final_score = _normalize_score(item.get("final_score"), default=3)
                    out = _format_score_output(final_score, "repaired_once")
                    _update_repaired_record(
                        once_map,
                        uid,
                        row,
                        repair_model,
                        target_model,
                        out,
                        {
                            "repair_target": "score",
                            "repair_mode": "once",
                            "temperature": args.temperature,
                            "raw_output": item.get("raw_output", ""),
                            "raw_error": item.get("raw_error", ""),
                            "raw_score": item.get("raw_score"),
                            "final_score": final_score,
                        },
                    )

    if args.mode in {"k", "both"}:
        k_map = copy.deepcopy(pred_map)
        if pair_entries:
            with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
                futs = [
                    ex.submit(
                        _repair_pair_k_worker,
                        pair,
                        rows_by_uid,
                        runtime,
                        timeout=args.timeout,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        max_retries=args.max_retries,
                        retry_delay=args.retry_delay,
                        k=args.k,
                    )
                    for pair in pair_entries
                ]
                for fut in as_completed(futs):
                    item = fut.result()
                    k_pair_meta.append(item)
                    if item.get("skip"):
                        continue
                    canonical = item.get("canonical", "C")
                    uid_ab = item.get("uid_ab", "")
                    uid_ba = item.get("uid_ba", "")
                    row_ab = rows_by_uid.get(uid_ab)
                    row_ba = rows_by_uid.get(uid_ba)
                    if row_ab is None or row_ba is None:
                        continue
                    out_ab = _format_pair_output(canonical, f"repaired_k{args.k}")
                    out_ba = _format_pair_output(swap_pair_label(canonical) or "C", f"repaired_k{args.k}")
                    _update_repaired_record(
                        k_map,
                        uid_ab,
                        row_ab,
                        repair_model,
                        target_model,
                        out_ab,
                        {
                            "repair_target": "pair",
                            "repair_mode": "k",
                            "k": args.k,
                            "temperature": args.temperature,
                            "counts": item.get("counts_ab", {}),
                            "probs": item.get("probs_ab", {}),
                            "merged_probs": item.get("merged", {}),
                            "canonical_label": canonical,
                        },
                    )
                    _update_repaired_record(
                        k_map,
                        uid_ba,
                        row_ba,
                        repair_model,
                        target_model,
                        out_ba,
                        {
                            "repair_target": "pair",
                            "repair_mode": "k",
                            "k": args.k,
                            "temperature": args.temperature,
                            "counts": item.get("counts_ba", {}),
                            "probs": item.get("probs_ba", {}),
                            "merged_probs": item.get("merged", {}),
                            "canonical_label": canonical,
                        },
                    )

        if score_entries:
            with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
                futs = [
                    ex.submit(
                        _repair_score_k_worker,
                        item,
                        rows_by_uid,
                        runtime,
                        timeout=args.timeout,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        max_retries=args.max_retries,
                        retry_delay=args.retry_delay,
                        k=args.k,
                    )
                    for item in score_entries
                ]
                for fut in as_completed(futs):
                    item = fut.result()
                    k_score_meta.append(item)
                    if item.get("skip"):
                        continue
                    uid = str(item.get("uid", "") or "")
                    row = rows_by_uid.get(uid)
                    if row is None:
                        continue
                    final_score = _normalize_score(item.get("final_score"), default=3)
                    out = _format_score_output(final_score, f"repaired_k{args.k}")
                    _update_repaired_record(
                        k_map,
                        uid,
                        row,
                        repair_model,
                        target_model,
                        out,
                        {
                            "repair_target": "score",
                            "repair_mode": "k",
                            "k": args.k,
                            "temperature": args.temperature,
                            "mean_score": item.get("mean_score"),
                            "parsed_scores": item.get("parsed_scores", []),
                            "used_scores": item.get("used_scores", []),
                            "final_score": final_score,
                        },
                    )

    report: Dict[str, Any] = {
        "generated_at": _now(),
        "parquet": str(parquet_path),
        "predictions_json": str(pred_path),
        "target_model": target_model,
        "repair_model": repair_model,
        "mode": args.mode,
        "k": args.k,
        "temperature": args.temperature,
        "processed_scores": len(score_entries),
        "processed_pairs": len(pair_entries),
        "missing_order_pairs": len(missing_pair_entries),
        "before_rates": _extract_rates(before_metrics),
    }

    if once_map is not None:
        once_metrics = _evaluate_with_map(parquet_path, once_map, tmp_dir / "once.metrics_input.json")
        report["once_rates"] = _extract_rates(once_metrics)
        report["once_delta"] = _rate_delta(report["before_rates"], report["once_rates"])
    if k_map is not None:
        k_metrics = _evaluate_with_map(parquet_path, k_map, tmp_dir / "k.metrics_input.json")
        report["k_rates"] = _extract_rates(k_metrics)
        report["k_delta"] = _rate_delta(report["before_rates"], report["k_rates"])

    merged_rows: Optional[List[Dict[str, Any]]] = None
    if once_map is not None and k_map is None:
        final_map = once_map
        report["applied_result"] = "once"
    elif k_map is not None:
        final_map = k_map
        report["applied_result"] = f"k={args.k}"
    else:
        final_map = None
        report["applied_result"] = "none"

    if final_map is not None:
        if target_model and any(not _model_matches(str(r.get("model", "")), target_model) for r in all_pred_rows):
            seen_target_uids = set()
            merged_rows = []
            for row in all_pred_rows:
                if not isinstance(row, dict):
                    continue
                uid = str(row.get("uid", "") or "")
                if _model_matches(str(row.get("model", "")), target_model):
                    rep = final_map.get(uid)
                    if rep is not None:
                        merged_rows.append(rep)
                        seen_target_uids.add(uid)
                    else:
                        merged_rows.append(row)
                        seen_target_uids.add(uid)
                else:
                    merged_rows.append(row)
            for uid, rec in final_map.items():
                if uid not in seen_target_uids:
                    merged_rows.append(rec)
            _save_rows(pred_path, merged_rows, "mixed", parquet_path)
        else:
            _save_pred_map(pred_path, target_model or repair_model, parquet_path, final_map)

    report["meta"] = {
        "once_pair_items": len(once_pair_meta),
        "once_score_items": len(once_score_meta),
        "k_pair_items": len(k_pair_meta),
        "k_score_items": len(k_score_meta),
    }
    if args.report_json is not None:
        _write_json(args.report_json.resolve(), report)
        print(f"[repair] report written -> {args.report_json.resolve()}")

    print("[repair] done")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
