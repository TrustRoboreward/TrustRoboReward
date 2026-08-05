#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from verl_common import parse_pair_label_from_output, parse_score_from_output, swap_pair_label
from verl_eval import read_prediction_rows
from verl_infer import _canonical_model_name, _load_parquet_rows, _safe_model_tag
from verl_repair import (
    _canonical_from_two_orders,
    _evaluate_with_map,
    _extract_rates,
    _model_matches,
    _normalize_score,
    _now,
    _rate_delta,
    _save_pred_map,
    _save_rows,
    _update_repaired_record,
    _write_json,
)

_REASON_BLOCK_RE = re.compile(r"<reason>\s*(.*?)\s*</reason>", re.IGNORECASE | re.DOTALL)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _resolve_models(raw_models: List[str]) -> List[str]:
    models: List[str] = []
    seen = set()
    for raw in raw_models:
        model = _canonical_model_name(str(raw or ""))
        if not model or model in seen:
            continue
        seen.add(model)
        models.append(model)
    if not models:
        raise SystemExit("No valid model found in --models.")
    return models


def _default_intermediate_path(parquet_path: Path, model: str) -> Path:
    out_dir = parquet_path.parent.parent / "rl_eval" / "repair_intermediate"
    return out_dir / f"{parquet_path.stem}.{_safe_model_tag(model)}.repair.intermediate.json"


def _extract_reason_block(model_output: str) -> Optional[str]:
    if not isinstance(model_output, str):
        return None
    m = _REASON_BLOCK_RE.search(model_output)
    if not m:
        return None
    reason = str(m.group(1) or "").strip()
    return reason or None


def _has_reason_block(model_output: str) -> bool:
    return _extract_reason_block(model_output) is not None


def _compose_output_with_reason(raw_output: str, answer_text: str, *, context: str) -> str:
    reason = _extract_reason_block(raw_output)
    if not reason:
        raise ValueError(f"Missing <reason> block for {context}")
    return f"<reason>{reason}</reason>\n<answer>{answer_text}</answer>"


def _stable_index(selection_key: str, selection_seed: int, size: int) -> int:
    if size <= 0:
        raise ValueError("size must be > 0")
    payload = f"{selection_seed}:{selection_key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % size


def _stable_pick(indices: List[int], selection_key: str, selection_seed: int) -> int:
    if not indices:
        raise ValueError(f"No candidates to select for key={selection_key}")
    return indices[_stable_index(selection_key, selection_seed, len(indices))]


def _stable_pick_value(values: List[Any], selection_key: str, selection_seed: int) -> Any:
    if not values:
        raise ValueError(f"No candidate values to select for key={selection_key}")
    ordered = sorted(values)
    return ordered[_stable_index(selection_key, selection_seed, len(ordered))]


def _normalize_pair_label(label: Any) -> Optional[str]:
    text = str(label or "").strip().upper()
    if text in {"A", "B", "C"}:
        return text
    return None


def _score_value_from_attempt(att: Dict[str, Any]) -> Optional[int]:
    parsed = att.get("parsed_score")
    if isinstance(parsed, int):
        return _normalize_score(parsed, default=3)
    parsed_output = parse_score_from_output(str(att.get("output", "") or ""))
    if parsed_output is None:
        return None
    return _normalize_score(parsed_output, default=3)


def _score_attempt_has_reason(att: Dict[str, Any]) -> bool:
    return _has_reason_block(str(att.get("output", "") or ""))


def _pair_attempt_has_reason(att: Dict[str, Any], order: str) -> bool:
    field = "output_ab" if order == "ab" else "output_ba"
    return _has_reason_block(str(att.get(field, "") or ""))


def _pair_labels_from_attempt(att: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    label_ab = _normalize_pair_label(att.get("label_ab"))
    label_ba = _normalize_pair_label(att.get("label_ba"))
    if label_ab is None:
        label_ab = _normalize_pair_label(parse_pair_label_from_output(str(att.get("output_ab", "") or "")))
    if label_ba is None:
        label_ba = _normalize_pair_label(parse_pair_label_from_output(str(att.get("output_ba", "") or "")))
    return label_ab, label_ba


def _ensure_reasoned_score_output(raw_output: str, *, context: str) -> str:
    if not str(raw_output or "").strip():
        raise ValueError(f"Empty score output for {context}")
    if _extract_reason_block(raw_output) is None:
        raise ValueError(f"Score output missing <reason> for {context}")
    if parse_score_from_output(raw_output) is None:
        raise ValueError(f"Score output unparseable for {context}")
    return raw_output


def _ensure_reasoned_pair_output(raw_output: str, *, context: str) -> str:
    if not str(raw_output or "").strip():
        raise ValueError(f"Empty pair output for {context}")
    if _extract_reason_block(raw_output) is None:
        raise ValueError(f"Pair output missing <reason> for {context}")
    if parse_pair_label_from_output(raw_output) not in {"A", "B", "C"}:
        raise ValueError(f"Pair output unparseable for {context}")
    return raw_output


def _score_from_attempts(
    attempts: List[Dict[str, Any]],
    mode: str,
    *,
    selection_key: str,
    selection_seed: int,
    once_selection: str,
) -> Tuple[int, Dict[str, Any]]:
    if not attempts:
        final = _normalize_score(None, default=3)
        return final, {
            "reason": "no_attempts",
            "final_score": final,
            "selection_seed": selection_seed,
            "selection_key": selection_key,
            "selected_attempt_index": -1,
            "selected_from_candidates_count": 0,
            "selection_mode": f"once_{once_selection}" if mode == "once" else "k_matching_seeded_random",
        }

    if mode == "once":
        candidate_indexes = [idx for idx, att in enumerate(attempts) if _score_attempt_has_reason(att)]
        if not candidate_indexes:
            candidate_indexes = list(range(len(attempts)))
        if once_selection == "first":
            idx = candidate_indexes[0]
            selection_mode = "once_first"
        else:
            idx = _stable_pick(candidate_indexes, selection_key, selection_seed)
            selection_mode = "once_seeded_random"
        selected = attempts[idx]
        final = _score_value_from_attempt(selected)
        final = _normalize_score(final, default=3)
        return final, {
            "reason": "selected_attempt",
            "parsed_score": selected.get("parsed_score"),
            "used_score": _normalize_score(selected.get("used_score"), default=final),
            "final_score": final,
            "attempts_used": 1,
            "selection_seed": selection_seed,
            "selection_key": selection_key,
            "selected_attempt_index": idx,
            "selected_from_candidates_count": len(candidate_indexes),
            "selection_mode": selection_mode,
        }

    used_scores: List[int] = []
    parsed_scores: List[Optional[int]] = []
    score_counts: Dict[int, int] = {x: 0 for x in range(1, 6)}
    for idx, att in enumerate(attempts):
        parsed = att.get("parsed_score")
        parsed_scores.append(parsed if isinstance(parsed, int) else None)
        used = att.get("used_score")
        if used is None:
            used = _score_value_from_attempt(att)
        score = _normalize_score(used, default=3)
        used_scores.append(score)
        score_counts[score] = score_counts.get(score, 0) + 1
    max_count = max(score_counts.values())
    mode_scores = [score for score, count in score_counts.items() if count == max_count]
    mean_score = sum(used_scores) / float(len(used_scores))
    min_gap = min(abs(score - mean_score) for score in mode_scores)
    mean_closest_scores = [score for score in mode_scores if abs(score - mean_score) == min_gap]
    if len(mean_closest_scores) == 1:
        final = int(mean_closest_scores[0])
        final_tie_break = "closest_to_mean"
    else:
        final = int(_stable_pick_value(mean_closest_scores, f"{selection_key}:score_tie", selection_seed))
        final_tie_break = "seeded_random"
    candidates = [
        idx
        for idx, att in enumerate(attempts)
        if _score_value_from_attempt(att) == final and _score_attempt_has_reason(att)
    ]
    if not candidates:
        raise ValueError(
            f"No score attempt matches final_score={final} for key={selection_key}. "
            f"used_scores={used_scores} parsed_scores={parsed_scores}"
        )
    selected_idx = _stable_pick(candidates, selection_key, selection_seed)
    return final, {
        "reason": "k_aggregate",
        "parsed_scores": parsed_scores,
        "used_scores": used_scores,
        "score_counts": score_counts,
        "mode_scores": mode_scores,
        "mean_score": mean_score,
        "mode_tie_break": final_tie_break,
        "final_score": final,
        "attempts_used": len(attempts),
        "selection_seed": selection_seed,
        "selection_key": selection_key,
        "selected_attempt_index": selected_idx,
        "selected_from_candidates_count": len(candidates),
        "selection_mode": "k_matching_seeded_random",
    }


def _pair_from_attempts(
    attempts: List[Dict[str, Any]],
    mode: str,
    *,
    selection_key: str,
    selection_seed: int,
    once_selection: str,
    keep_inconsistent_per_order: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    if not attempts:
        return "C", {
            "reason": "no_attempts",
            "canonical_label": "C",
            "selection_seed": selection_seed,
            "selection_key": selection_key,
            "selected_attempt_index_ab": -1,
            "selected_attempt_index_ba": -1,
            "selected_from_candidates_count_ab": 0,
            "selected_from_candidates_count_ba": 0,
            "selection_mode": f"once_{once_selection}" if mode == "once" else "k_matching_seeded_random",
        }

    if mode == "once":
        candidate_indexes = [
            idx
            for idx, att in enumerate(attempts)
            if _pair_attempt_has_reason(att, "ab") and _pair_attempt_has_reason(att, "ba")
        ]
        if not candidate_indexes:
            candidate_indexes = list(range(len(attempts)))
        if once_selection == "first":
            idx = candidate_indexes[0]
            selection_mode = "once_first"
        else:
            idx = _stable_pick(candidate_indexes, selection_key, selection_seed)
            selection_mode = "once_seeded_random"
        selected = attempts[idx]
        label_ab, label_ba = _pair_labels_from_attempt(selected)
        canonical = _canonical_from_two_orders(label_ab, label_ba)
        return canonical, {
            "reason": "selected_attempt",
            "label_ab": label_ab,
            "label_ba": label_ba,
            "canonical_label": canonical,
            "attempts_used": 1,
            "selection_seed": selection_seed,
            "selection_key": selection_key,
            "selected_attempt_index_ab": idx,
            "selected_attempt_index_ba": idx,
            "selected_from_candidates_count_ab": len(candidate_indexes),
            "selected_from_candidates_count_ba": len(candidate_indexes),
            "selection_mode": selection_mode,
        }

    counts_ab = {"A": 0, "B": 0, "C": 0}
    counts_ba = {"A": 0, "B": 0, "C": 0}
    labels_debug: List[Tuple[Optional[str], Optional[str]]] = []
    for att in attempts:
        label_ab, label_ba = _pair_labels_from_attempt(att)
        labels_debug.append((label_ab, label_ba))
        if label_ab in counts_ab:
            counts_ab[label_ab] += 1
        if label_ba in counts_ba:
            counts_ba[label_ba] += 1

    k = float(len(attempts))
    probs_ab = {x: counts_ab[x] / k for x in ("A", "B", "C")}
    probs_ba = {x: counts_ba[x] / k for x in ("A", "B", "C")}
    probs_ba_norm = {
        "A": probs_ba["B"],
        "B": probs_ba["A"],
        "C": probs_ba["C"],
    }
    merged = {x: probs_ab[x] + probs_ba_norm[x] for x in ("A", "B", "C")}
    max_prob = max(merged.values())
    tied_labels = [label for label, prob in merged.items() if abs(prob - max_prob) < 1e-12]
    if len(tied_labels) == 1:
        canonical = tied_labels[0]
        canonical_tie_break = "argmax"
    else:
        canonical = str(_stable_pick_value(tied_labels, f"{selection_key}:pair_label_tie", selection_seed))
        canonical_tie_break = "seeded_random"

    target_ab = canonical
    target_ba = swap_pair_label(canonical) or "C"
    candidate_indexes_ab = [
        idx
        for idx, att in enumerate(attempts)
        if _pair_labels_from_attempt(att)[0] == target_ab and _pair_attempt_has_reason(att, "ab")
    ]
    candidate_indexes_ba = [
        idx
        for idx, att in enumerate(attempts)
        if _pair_labels_from_attempt(att)[1] == target_ba and _pair_attempt_has_reason(att, "ba")
    ]
    ab_fell_back_to_any_reason = False
    ba_fell_back_to_any_reason = False
    if keep_inconsistent_per_order:
        if not candidate_indexes_ab:
            candidate_indexes_ab = [
                idx for idx, att in enumerate(attempts) if _pair_attempt_has_reason(att, "ab")
            ]
            ab_fell_back_to_any_reason = bool(candidate_indexes_ab)
        if not candidate_indexes_ba:
            candidate_indexes_ba = [
                idx for idx, att in enumerate(attempts) if _pair_attempt_has_reason(att, "ba")
            ]
            ba_fell_back_to_any_reason = bool(candidate_indexes_ba)
    if not candidate_indexes_ab and not candidate_indexes_ba:
        raise ValueError(
            f"No pair side matches canonical_label={canonical} for key={selection_key}. "
            f"labels={labels_debug} merged={merged}"
        )
    selected_idx_ab = _stable_pick(candidate_indexes_ab, f"{selection_key}:ab", selection_seed) if candidate_indexes_ab else -1
    selected_idx_ba = _stable_pick(candidate_indexes_ba, f"{selection_key}:ba", selection_seed) if candidate_indexes_ba else -1
    return canonical, {
        "reason": "k_aggregate",
        "counts_ab": counts_ab,
        "counts_ba": counts_ba,
        "probs_ab": probs_ab,
        "probs_ba": probs_ba,
        "probs_ba_norm": probs_ba_norm,
        "merged_probs": merged,
        "canonical_label": canonical,
        "canonical_tie_labels": tied_labels,
        "canonical_tie_break": canonical_tie_break,
        "attempts_used": len(attempts),
        "selection_seed": selection_seed,
        "selection_key": selection_key,
        "selected_attempt_index_ab": selected_idx_ab,
        "selected_attempt_index_ba": selected_idx_ba,
        "selected_from_candidates_count_ab": len(candidate_indexes_ab),
        "selected_from_candidates_count_ba": len(candidate_indexes_ba),
        "selection_mode": "k_matching_seeded_random",
        "keep_inconsistent_per_order": keep_inconsistent_per_order,
        "ab_fell_back_to_any_reason": ab_fell_back_to_any_reason,
        "ba_fell_back_to_any_reason": ba_fell_back_to_any_reason,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Apply intermediate repair attempts and write predictions in verl_eval-compatible format. "
            "This stage performs deterministic aggregation and reason-preserving attempt selection."
        )
    )
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True, help="Model list to apply repaired outputs")
    p.add_argument(
        "--intermediate-json",
        type=Path,
        default=None,
        help=(
            "Intermediate JSON path. If omitted, use "
            "<parquet_parent>/../rl_eval/repair_intermediate/<parquet_stem>.<model>.repair.intermediate.json"
        ),
    )
    p.add_argument(
        "--predictions-json",
        type=Path,
        default=None,
        help="Prediction file to update. Single-model only. If omitted, use --pred-dir/<parquet_stem>.<model>.json",
    )
    p.add_argument("--pred-dir", type=Path, default=Path("data/processed/rl_eval/preds"))
    p.add_argument("--mode", choices=["once", "k"], default="k")
    p.add_argument("--selection-seed", type=int, default=3407)
    p.add_argument("--once-selection", choices=["seeded_random", "first"], default="seeded_random")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--report-with-metrics", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _apply_for_model(
    *,
    parquet_path: Path,
    rows_by_uid: Dict[str, Dict[str, Any]],
    target_model: str,
    intermediate_path: Path,
    pred_path: Path,
    mode: str,
    selection_seed: int,
    once_selection: str,
    report_with_metrics: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    interm = _read_json(intermediate_path)
    meta = interm.get("meta", {}) if isinstance(interm, dict) else {}
    repair_model = _canonical_model_name(str(meta.get("model", "") or meta.get("repair_model", "") or target_model))
    if not repair_model:
        repair_model = target_model

    meta_model = _canonical_model_name(str(meta.get("model", "") or meta.get("repair_model", "") or ""))
    if meta_model and not _model_matches(meta_model, target_model):
        print(
            f"[repair-apply] warn: intermediate model={meta_model} does not match target_model={target_model}, "
            "still applying with target_model."
        )

    all_pred_rows: List[Dict[str, Any]] = []
    if pred_path.exists():
        all_pred_rows = read_prediction_rows(pred_path)
    selected_rows = [
        dict(r)
        for r in all_pred_rows
        if isinstance(r, dict) and r.get("uid") and _model_matches(str(r.get("model", "")), target_model)
    ]
    pred_map: Dict[str, Dict[str, Any]] = {str(r.get("uid", "")): dict(r) for r in selected_rows}

    score_entries = interm.get("score_entries", []) if isinstance(interm, dict) else []
    pair_entries = interm.get("pair_entries", []) if isinstance(interm, dict) else []
    if not isinstance(score_entries, list):
        score_entries = []
    if not isinstance(pair_entries, list):
        pair_entries = []

    print(
        f"[repair-apply] target_model={target_model} repair_model={repair_model} "
        f"mode={mode} score_entries={len(score_entries)} pair_entries={len(pair_entries)} "
        f"selection_seed={selection_seed} once_selection={once_selection} "
        f"report_with_metrics={report_with_metrics} "
        f"intermediate={intermediate_path} predictions={pred_path}"
    )
    if dry_run:
        return {
            "generated_at": _now(),
            "parquet": str(parquet_path),
            "intermediate_json": str(intermediate_path),
            "predictions_json": str(pred_path),
            "target_model": target_model,
            "repair_model": repair_model,
            "mode": mode,
            "selection_seed": selection_seed,
            "once_selection": once_selection,
            "report_with_metrics": report_with_metrics,
            "dry_run": True,
            "planned": {
                "score_entries": len(score_entries),
                "pair_entries": len(pair_entries),
            },
        }

    before_rates: Dict[str, float] = {}
    after_rates: Dict[str, float] = {}
    delta: Dict[str, float] = {}
    tmp_dir: Optional[Path] = None
    if report_with_metrics:
        tmp_dir = pred_path.parent / ".repair_tmp" / _safe_model_tag(target_model)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        print(f"[repair-apply] stage=baseline-eval start target_model={target_model} mode={mode}")
        before_metrics = _evaluate_with_map(parquet_path, pred_map, tmp_dir / "before.metrics_input.json")
        before_rates = _extract_rates(before_metrics)
        print(f"[repair-apply] stage=baseline-eval done target_model={target_model} mode={mode}")

    applied_score = 0
    skipped_score = 0
    dropped_pair_rows = 0
    removed_uids = set()
    print(f"[repair-apply] stage=apply-score start entries={len(score_entries)}")
    for item in score_entries:
        if not isinstance(item, dict):
            continue
        uid = str(item.get("uid", "") or "")
        if not uid or item.get("skip"):
            skipped_score += 1
            continue
        row = rows_by_uid.get(uid)
        if row is None:
            skipped_score += 1
            continue
        attempts = item.get("attempts", [])
        if not isinstance(attempts, list):
            attempts = []
        final_score, agg_meta = _score_from_attempts(
            attempts,
            mode=mode,
            selection_key=uid,
            selection_seed=selection_seed,
            once_selection=once_selection,
        )
        selected_idx = int(agg_meta.get("selected_attempt_index", -1))
        selected = attempts[selected_idx] if 0 <= selected_idx < len(attempts) else None
        if not isinstance(selected, dict):
            raise ValueError(f"Selected score attempt index invalid for uid={uid}: {selected_idx}")
        raw_output = _ensure_reasoned_score_output(
            str(selected.get("output", "") or ""),
            context=f"score uid={uid} mode={mode}",
        )
        if mode == "once":
            output = raw_output
        else:
            output = _compose_output_with_reason(
                raw_output,
                f"Score: [{final_score}]",
                context=f"score uid={uid} mode={mode}",
            )
        _update_repaired_record(
            pred_map,
            uid,
            row,
            repair_model,
            target_model,
            output,
            {
                "repair_target": "score",
                "repair_stage": "apply",
                "repair_mode": mode,
                "intermediate_json": str(intermediate_path),
                **agg_meta,
            },
        )
        applied_score += 1
        if applied_score % 10000 == 0:
            print(f"[repair-apply] stage=apply-score progress applied={applied_score}/{len(score_entries)}")

    applied_pair = 0
    skipped_pair = 0
    print(f"[repair-apply] stage=apply-pair start entries={len(pair_entries)}")
    for item in pair_entries:
        if not isinstance(item, dict):
            continue
        if item.get("skip"):
            skipped_pair += 1
            continue
        uid_ab = str(item.get("uid_ab", "") or "")
        uid_ba = str(item.get("uid_ba", "") or "")
        pair_id = str(item.get("pair_id", "") or "")
        row_ab = rows_by_uid.get(uid_ab)
        row_ba = rows_by_uid.get(uid_ba)
        if row_ab is None or row_ba is None:
            skipped_pair += 1
            continue
        attempts = item.get("attempts", [])
        if not isinstance(attempts, list):
            attempts = []
        selection_key = pair_id or uid_ab or uid_ba
        canonical, agg_meta = _pair_from_attempts(
            attempts,
            mode=mode,
            selection_key=selection_key,
            selection_seed=selection_seed,
            once_selection=once_selection,
        )
        selected_idx_ab = int(agg_meta.get("selected_attempt_index_ab", -1))
        selected_idx_ba = int(agg_meta.get("selected_attempt_index_ba", -1))

        if 0 <= selected_idx_ab < len(attempts):
            selected_ab = attempts[selected_idx_ab]
            raw_ab = _ensure_reasoned_pair_output(
                str(selected_ab.get("output_ab", "") or ""),
                context=f"pair pair_id={pair_id} order=ab mode={mode}",
            )
            if mode == "once":
                out_ab = raw_ab
            else:
                out_ab = _compose_output_with_reason(
                    raw_ab,
                    f"[{canonical}]",
                    context=f"pair pair_id={pair_id} order=ab mode={mode}",
                )
            _update_repaired_record(
                pred_map,
                uid_ab,
                row_ab,
                repair_model,
                target_model,
                out_ab,
                {
                    "repair_target": "pair",
                    "repair_stage": "apply",
                    "repair_mode": mode,
                    "intermediate_json": str(intermediate_path),
                    "pair_id": pair_id,
                    "order": "order_ab",
                    **agg_meta,
                },
            )
            removed_uids.discard(uid_ab)
        else:
            pred_map.pop(uid_ab, None)
            removed_uids.add(uid_ab)
            dropped_pair_rows += 1

        if 0 <= selected_idx_ba < len(attempts):
            selected_ba = attempts[selected_idx_ba]
            raw_ba = _ensure_reasoned_pair_output(
                str(selected_ba.get("output_ba", "") or ""),
                context=f"pair pair_id={pair_id} order=ba mode={mode}",
            )
            if mode == "once":
                out_ba = raw_ba
            else:
                out_ba = _compose_output_with_reason(
                    raw_ba,
                    f"[{swap_pair_label(canonical) or 'C'}]",
                    context=f"pair pair_id={pair_id} order=ba mode={mode}",
                )
            _update_repaired_record(
                pred_map,
                uid_ba,
                row_ba,
                repair_model,
                target_model,
                out_ba,
                {
                    "repair_target": "pair",
                    "repair_stage": "apply",
                    "repair_mode": mode,
                    "intermediate_json": str(intermediate_path),
                    "pair_id": pair_id,
                    "order": "order_ba",
                    **agg_meta,
                },
            )
            removed_uids.discard(uid_ba)
        else:
            pred_map.pop(uid_ba, None)
            removed_uids.add(uid_ba)
            dropped_pair_rows += 1
        applied_pair += 1
        if applied_pair % 5000 == 0:
            print(f"[repair-apply] stage=apply-pair progress applied={applied_pair}/{len(pair_entries)} dropped_rows={dropped_pair_rows}")

    if report_with_metrics:
        assert tmp_dir is not None
        print(f"[repair-apply] stage=after-eval start target_model={target_model} mode={mode}")
        after_metrics = _evaluate_with_map(parquet_path, pred_map, tmp_dir / "after.metrics_input.json")
        after_rates = _extract_rates(after_metrics)
        delta = _rate_delta(before_rates, after_rates)
        print(f"[repair-apply] stage=after-eval done target_model={target_model} mode={mode}")

    report: Dict[str, Any] = {
        "generated_at": _now(),
        "parquet": str(parquet_path),
        "intermediate_json": str(intermediate_path),
        "predictions_json": str(pred_path),
        "target_model": target_model,
        "repair_model": repair_model,
        "mode": mode,
        "selection_seed": selection_seed,
        "once_selection": once_selection,
        "report_with_metrics": report_with_metrics,
        "before_rates": before_rates,
        "after_rates": after_rates,
        "delta": delta,
        "applied": {
            "score_entries": applied_score,
            "pair_entries": applied_pair,
        },
        "skipped": {
            "score_entries": skipped_score,
            "pair_entries": skipped_pair,
        },
        "dropped": {
            "pair_prediction_rows": dropped_pair_rows,
        },
    }

    if any(not _model_matches(str(r.get("model", "")), target_model) for r in all_pred_rows):
        seen_target_uids = set()
        merged_rows: List[Dict[str, Any]] = []
        for row in all_pred_rows:
            if not isinstance(row, dict):
                continue
            uid = str(row.get("uid", "") or "")
            if _model_matches(str(row.get("model", "")), target_model):
                if uid in removed_uids:
                    seen_target_uids.add(uid)
                    continue
                rep = pred_map.get(uid)
                if rep is not None:
                    merged_rows.append(rep)
                    seen_target_uids.add(uid)
                else:
                    merged_rows.append(row)
                    seen_target_uids.add(uid)
            else:
                merged_rows.append(row)
        for uid, rec in pred_map.items():
            if uid not in seen_target_uids:
                merged_rows.append(rec)
        _save_rows(pred_path, merged_rows, "mixed", parquet_path)
    else:
        _save_pred_map(pred_path, target_model, parquet_path, pred_map)

    return report


def main() -> None:
    args = parse_args()
    parquet_path = args.parquet.resolve()
    models = _resolve_models(args.models)
    if args.intermediate_json is not None and len(models) != 1:
        raise SystemExit("--intermediate-json supports exactly one model. For multiple models, omit it.")
    if args.predictions_json is not None and len(models) != 1:
        raise SystemExit("--predictions-json supports exactly one model. For multiple models, omit it.")
    if args.report_json is not None and len(models) != 1:
        raise SystemExit("--report-json supports exactly one model. For multiple models, omit it.")

    rows = _load_parquet_rows(parquet_path)
    rows_by_uid = {
        str((r.get("extra_info", {}) or {}).get("uid", "")): r
        for r in rows
        if (r.get("extra_info", {}) or {}).get("uid")
    }

    pred_dir = args.pred_dir.resolve()
    if args.predictions_json is None:
        pred_dir.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    for model in models:
        if args.intermediate_json is not None:
            intermediate_path = args.intermediate_json.resolve()
        else:
            intermediate_path = _default_intermediate_path(parquet_path, model)
        if not intermediate_path.exists():
            raise SystemExit(f"Intermediate file not found for model={model}: {intermediate_path}")

        if args.predictions_json is not None:
            pred_path = args.predictions_json.resolve()
        else:
            pred_path = pred_dir / f"{parquet_path.stem}.{_safe_model_tag(model)}.json"

        report = _apply_for_model(
            parquet_path=parquet_path,
            rows_by_uid=rows_by_uid,
            target_model=model,
            intermediate_path=intermediate_path,
            pred_path=pred_path,
            mode=args.mode,
            selection_seed=int(args.selection_seed),
            once_selection=str(args.once_selection),
            report_with_metrics=bool(args.report_with_metrics),
            dry_run=args.dry_run,
        )
        if args.report_json is not None and not args.dry_run:
            report_path = args.report_json.resolve()
            _write_json(report_path, report)
            print(f"[repair-apply] report written -> {report_path}")
        reports.append(report)

    print("[repair-apply] done")
    if len(reports) == 1:
        print(json.dumps(reports[0], ensure_ascii=False, indent=2))
        return
    summary = {
        "generated_at": _now(),
        "parquet": str(parquet_path),
        "mode": args.mode,
        "selection_seed": int(args.selection_seed),
        "once_selection": str(args.once_selection),
        "report_with_metrics": bool(args.report_with_metrics),
        "reports": reports,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
