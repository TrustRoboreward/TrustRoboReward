#!/usr/bin/env python3
from __future__ import annotations



import argparse
import io
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import repeat
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set

from verl_common import (
    compute_rule_reward,
    interleave_text_with_videos,
)
from reward_fn_roboreward import compute_score as reward_compute_score


def _import_pyarrow():
    """Import pyarrow lazily so parquet support stays optional."""
    try:
        import pyarrow.parquet as pq
    except Exception as exc:
        raise SystemExit(
            "pyarrow is required to read parquet. Install it first: pip install pyarrow"
        ) from exc
    return pq


def read_jsonl(path: Path) -> Iterable[Dict]:
    """Read a JSONL file line by line and skip blank lines."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    """Write an iterable of dicts to JSONL using UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def read_prediction_rows(path: Path) -> List[Dict]:
    """Read .json or .jsonl(.gz) prediction files and return ``list[dict]``."""
    suffixes = path.suffixes
    if path.suffix == ".jsonl" or suffixes[-2:] == [".jsonl", ".gz"]:
        return list(read_jsonl(path))

    data = json.loads(path.read_text("utf-8"))
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("records", "data", "items"):
            rows = data.get(key)
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, dict)]
    raise ValueError(f"Unsupported prediction file format: {path}")


def read_processed_prediction_rows(processed_dir: Path, split: str = "train") -> List[Dict]:
    """
    Read the four processed JSONL files exported by the PAVA stage and merge
    them into a single prediction-row list.

    Expected directory layout:
    - pairA/<split>.jsonl
    - pairB/<split>.jsonl
    - scoreA_pava/<split>.jsonl
    - scoreB_pava/<split>.jsonl
    """
    subdirs = ("pairA", "pairB", "scoreA_pava", "scoreB_pava")
    rows: List[Dict] = []
    seen_uids: Set[str] = set()

    for subdir in subdirs:
        path = processed_dir / subdir / f"{split}.jsonl"
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if not isinstance(row, dict):
                continue
            uid = str(row.get("uid", "") or "").strip()
            if not uid or uid in seen_uids:
                continue
            rows.append(row)
            seen_uids.add(uid)
    return rows


def _safe_div(x: float, y: float) -> float:
    return 0.0 if y == 0 else (x / y)


def _mean(vals: List[float]) -> float:
    return 0.0 if not vals else sum(vals) / len(vals)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_model_tag(model: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in (model or "").strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("._")
    return cleaned or "model"


class _StdoutTee:
    """Mirror stdout to an in-memory buffer so leaderboard output can be persisted verbatim."""

    def __init__(self, *streams: io.TextIOBase):
        self._streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8") if streams else "utf-8"

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self._streams)


def _load_parquet_rows(parquet_path: Path) -> List[Dict]:
    """Read parquet rows and convert them to ``list[dict]``."""
    pq = _import_pyarrow()
    table = pq.read_table(parquet_path)
    return table.to_pylist()


def _extract_ground_truth(row: Dict) -> str:
    """Extract ``reward_model.ground_truth`` from a sample row."""
    return str(row.get("reward_model", {}).get("ground_truth", "")).strip()


def _reward_dict_from_training_fn(
    data_source: str,
    model_output: str,
    ground_truth: str,
    extra_info: Optional[Dict] = None,
) -> Dict:
    """
    Run the exact training reward function for 1 sample.
    Falls back to verl_common.compute_rule_reward if import/call fails.
    """
    try:
        out = reward_compute_score(
            data_source=data_source,
            solution_str=model_output,
            ground_truth=ground_truth,
            extra_info=extra_info or {},
        )
        if isinstance(out, dict) and "score" in out:
            return out
    except Exception:
        pass

    base = compute_rule_reward(data_source, model_output, ground_truth)
    pred = "INVALID"
    pred_score = base.get("pred_score")
    pred_winner = base.get("pred_winner")
    if pred_score is not None:
        pred = str(pred_score)
    elif pred_winner is not None:
        pred = str(pred_winner)
    return {
        "score": float(base.get("reward", 0.0)),
        "acc": float(base.get("reward", 0.0)),
        "invalid": 1.0 if bool(base.get("invalid", False)) else 0.0,
        "pred": pred,
        "is_score_task": 1.0 if data_source in {"scoreA", "scoreB"} else 0.0,
        "is_pair_task": 1.0 if data_source in {"pairA", "pairB"} else 0.0,
        "score_valid": 1.0 if (data_source in {"scoreA", "scoreB"} and not base.get("invalid", False)) else 0.0,
        "score_abs_err": 0.0,
        "score_acc0": 0.0,
        "score_acc1": 0.0,
        "pair_valid": 1.0 if (data_source in {"pairA", "pairB"} and not base.get("invalid", False)) else 0.0,
        "pair_win_acc": float(base.get("reward", 0.0)) if data_source in {"pairA", "pairB"} else 0.0,
        "pair_conf_aa": 0.0,
        "pair_conf_ab": 0.0,
        "pair_conf_ba": 0.0,
        "pair_conf_bb": 0.0,
    }


def _extract_user_prompt(prompt: List[Dict]) -> str:
    """Extract the user-turn content from a multi-turn prompt."""
    for msg in prompt:
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def parquet_to_vllm_requests(parquet_path: Path, out_jsonl: Path, max_rows: int = 0) -> None:
    """
    Convert parquet samples into inference requests.
    - Interleave each user-message ``<video>`` placeholder with the video paths.
    - Preserve ``uid`` / ``data_source`` / ``ground_truth`` for later evaluation.
    """
    rows = _load_parquet_rows(parquet_path)

    def out_rows() -> Iterable[Dict]:
        count = 0
        for row in rows:
            if max_rows and count >= max_rows:
                break
            prompt = row.get("prompt", [])
            videos = row.get("videos", [])

            messages = []
            for msg in prompt:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    rendered = interleave_text_with_videos(content, videos)
                    messages.append({"role": "user", "content": rendered})
                else:
                    messages.append({"role": role, "content": content})

            yield {
                "uid": row.get("extra_info", {}).get("uid", ""),
                "data_source": row.get("data_source", ""),
                "messages": messages,
                "ground_truth": _extract_ground_truth(row),
            }
            count += 1

    write_jsonl(out_jsonl, out_rows())
    print(f"[vllm_requests] written -> {out_jsonl}")


def _add_score_metrics(metrics: Dict, gold: int, pred: Optional[int]) -> None:
    """Accumulate score-task statistics."""
    metrics["total"] += 1
    if pred is None or pred < 1 or pred > 5:
        metrics["invalid"] += 1
        return
    abs_err = abs(pred - gold)
    metrics["valid"] += 1
    metrics["abs_err_sum"] += abs_err
    if abs_err == 0:
        metrics["acc0"] += 1
    if abs_err <= 1:
        metrics["acc1"] += 1


def _finalize_score_metrics(metrics: Dict) -> Dict:
    """Convert score-task accumulators into final metrics."""
    total = metrics["total"]
    valid = metrics["valid"]
    return {
        "total": total,
        "valid": valid,
        "invalid": metrics["invalid"],
        "invalid_rate": round(_safe_div(metrics["invalid"], total), 6),
        "mae": round(_safe_div(metrics["abs_err_sum"], valid), 6),
        "acc@0": round(_safe_div(metrics["acc0"], total), 6),
        "acc@1": round(_safe_div(metrics["acc1"], total), 6),
    }


def _add_pair_metrics(metrics: Dict, gold: str, pred: Optional[str]) -> None:
    """Accumulate pair-task statistics."""
    metrics["total"] += 1
    if pred not in {"A", "B", "C"}:
        metrics["invalid"] += 1
        return
    metrics["valid"] += 1
    if gold in {"A", "B"}:
        metrics["confusion"][gold][pred] += 1
    if pred == gold:
        metrics["acc"] += 1


def _finalize_pair_metrics(metrics: Dict) -> Dict:
    """Convert pair-task accumulators into final metrics."""
    total = metrics["total"]
    return {
        "total": total,
        "valid": metrics["valid"],
        "invalid": metrics["invalid"],
        "invalid_rate": round(_safe_div(metrics["invalid"], total), 6),
        "win_acc": round(_safe_div(metrics["acc"], total), 6),
        "confusion": {
            "gold_A": {
                "pred_A": metrics["confusion"]["A"]["A"],
                "pred_B": metrics["confusion"]["A"]["B"],
                "pred_C": metrics["confusion"]["A"]["C"],
            },
            "gold_B": {
                "pred_A": metrics["confusion"]["B"]["A"],
                "pred_B": metrics["confusion"]["B"]["B"],
                "pred_C": metrics["confusion"]["B"]["C"],
            },
        },
    }


def _scoreA_mean_win_rate(items: List[Tuple[str, int, Optional[int]]]) -> Dict:
    """
    Compute scoreA ranking agreement win rate.
    - Group by ``action_text`` and only compare samples within the same group.
    - Count a pair as correct when the predicted order matches the gold order.

    Returns two views:
    - ``global_mean_win_rate``: pair-level win rate over all groups.
    - ``group_mean_win_rate``: average of the per-group win rates.
    """
    # items: (action_text, gold, pred)
    by_action: Dict[str, List[Tuple[int, Optional[int]]]] = defaultdict(list)
    for action_text, gold, pred in items:
        by_action[action_text].append((gold, pred))

    group_rates = []
    total_pairs = 0
    correct_pairs = 0

    for _, pairs in by_action.items():
        n = len(pairs)
        if n < 2:
            continue
        group_total = 0
        group_correct = 0
        for i in range(n):
            g1, p1 = pairs[i]
            for j in range(i + 1, n):
                g2, p2 = pairs[j]
                if g1 == g2:
                    continue
                group_total += 1
                total_pairs += 1
                if p1 is None or p2 is None:
                    continue
                if (g1 > g2 and p1 > p2) or (g1 < g2 and p1 < p2):
                    group_correct += 1
                    correct_pairs += 1
        if group_total > 0:
            group_rates.append(group_correct / group_total)

    return {
        "global_mean_win_rate": round(_safe_div(correct_pairs, total_pairs), 6),
        "group_mean_win_rate": round(_mean(group_rates), 6),
        "pair_count": total_pairs,
        "group_count": len(group_rates),
    }



def _get_model_output(pred_row: Optional[Dict]) -> str:
    """Extract model output text across compatible field names."""
    if pred_row is None:
        return ""
    return (
        str(pred_row.get("model_output", "") or "")
        or str(pred_row.get("response", "") or "")
        or str(pred_row.get("output", "") or "")
    )


def _pair_id_from_extra(extra: Dict) -> str:
    """
    Extract a stable pair ID.
    Prefer explicit ``pair_id``. Otherwise merge ``<base>/order_ab|order_ba``
    into the same base ID.
    """
    pair_id = str(extra.get("pair_id", "") or "").strip()
    if pair_id:
        return pair_id
    uid = str(extra.get("uid", "") or "").strip()
    if uid and "/" in uid:
        base, tail = uid.rsplit("/", 1)
        if tail in {"order_ab", "order_ba"}:
            return base
    return uid


def _order_from_extra(extra: Dict) -> str:
    """Detect whether the current sample is ``order_ab`` or ``order_ba``."""
    order = str(extra.get("order", "") or "").strip()
    if order in {"order_ab", "order_ba"}:
        return order
    uid = str(extra.get("uid", "") or "").strip()
    if uid.endswith("/order_ab"):
        return "order_ab"
    if uid.endswith("/order_ba"):
        return "order_ba"
    return ""


def _build_score_maps(
    parquet_rows: List[Dict],
    predictions: Dict[str, Dict],
) -> Tuple[Dict[Tuple[str, str], Optional[int]], Dict[str, Optional[int]]]:
    """
    Build score lookups for score-pair conflict detection.
    - scoreA: key=(action_text, video_relpath)
    - scoreB: key=uid (referenced from pairB via ``derived_from_json``)
    """
    from verl_common import parse_score_from_output

    scoreA_preds: Dict[Tuple[str, str], Optional[int]] = {}
    scoreB_preds: Dict[str, Optional[int]] = {}
    for row in parquet_rows:
        ds = row.get("data_source")
        if ds not in {"scoreA", "scoreB"}:
            continue
        extra = row.get("extra_info", {})
        uid = str(extra.get("uid", "") or "")
        pred_score = parse_score_from_output(_get_model_output(predictions.get(uid)))
        if ds == "scoreA":
            action = str(extra.get("action_text", "") or "")
            video = str(extra.get("video_relpath", "") or "")
            if action and video:
                scoreA_preds[(action, video)] = pred_score
        else:
            if uid:
                scoreB_preds[uid] = pred_score
    return scoreA_preds, scoreB_preds


def _build_pair_aggregates(
    parquet_rows: List[Dict],
    predictions: Dict[str, Dict],
) -> List[Dict[str, Any]]:
    """
    Merge the two directional pair samples (``order_ab`` + ``order_ba``)
    into a single pair record.

    Each merged record contains:
    - pairwise_result: {larger, smaller, equal}
    - score_ref1/score_ref2: score references into scoreA/scoreB
    - group_key/node1/node2: graph inputs for non-transitivity checks

    Alignment notes:
    - Official repository: `useless/TrustJudge/trustjudge/ConflictCalculator.py`
      `calculate_conflict_proportion -> process_item`。
    - Paper: `roboreward_project/trustjudge.pdf`, Definition 2.1 pairwise construction.
    """
    from verl_common import parse_pair_label_from_output, swap_pair_label

    buckets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in parquet_rows:
        ds = row.get("data_source")
        if ds not in {"pairA", "pairB"}:
            continue

        extra = row.get("extra_info", {})
        pair_id = _pair_id_from_extra(extra)
        if not pair_id:
            continue
        order = _order_from_extra(extra)
        uid = str(extra.get("uid", "") or "")
        label_raw = parse_pair_label_from_output(_get_model_output(predictions.get(uid)))

        if ds == "pairA":
            # pairA directly compares two different videos, grouped by action_text.
            node_a = str(extra.get("video_relpath", "") or "")
            node_b = str(extra.get("video_relpath_b", "") or "")
            group_key = str(extra.get("action_text", "") or "")
            score_ref_a = ("scoreA", str(extra.get("action_text", "") or ""), node_a)
            score_ref_b = ("scoreA", str(extra.get("action_text", "") or ""), node_b)
        else:
            # pairB compares two answers for the same video/question pair and
            # restores the answer UIDs from ``derived_from_json``.
            node_a = ""
            node_b = ""
            score_ref_a = ("scoreB", "", "")
            score_ref_b = ("scoreB", "", "")
            derived_raw = str(extra.get("derived_from_json", "") or "").strip()
            if derived_raw:
                try:
                    derived = json.loads(derived_raw)
                    if isinstance(derived, list) and len(derived) >= 2:
                        node_a = str(derived[0] or "")
                        node_b = str(derived[1] or "")
                        score_ref_a = ("scoreB", "", node_a)
                        score_ref_b = ("scoreB", "", node_b)
                except Exception:
                    pass
            group_key = f"{extra.get('video_relpath', '')}|||{extra.get('question', '')}"

        key = (ds, pair_id)
        bucket = buckets.setdefault(
            key,
            {
                "data_source": ds,
                "pair_id": pair_id,
                "orders": {},
            },
        )
        bucket["orders"][order or f"unknown_{uid}"] = {
            "uid": uid,
            "order": order,
            "label_raw": label_raw,
            "node_a": node_a,
            "node_b": node_b,
            "group_key": group_key,
            "score_ref_a": score_ref_a,
            "score_ref_b": score_ref_b,
        }

    aggregates: List[Dict[str, Any]] = []
    for bucket in buckets.values():
        orders = bucket["orders"]
        ord_ab = orders.get("order_ab")
        ord_ba = orders.get("order_ba")

        canonical = ord_ab or ord_ba
        if canonical is None:
            continue

        label_ab = ord_ab["label_raw"] if ord_ab is not None else None
        label_ba_raw = ord_ba["label_raw"] if ord_ba is not None else None
        label_ba = swap_pair_label(label_ba_raw) if label_ba_raw is not None else None

        # A valid pairwise result requires parseable AB and BA labels.
        is_valid_pair = bool(label_ab in {"A", "B", "C"} and label_ba in {"A", "B", "C"})
        invalid_reason = ""
        if not is_valid_pair:
            missing = []
            if label_ab not in {"A", "B", "C"}:
                missing.append("order_ab")
            if label_ba not in {"A", "B", "C"}:
                missing.append("order_ba")
            invalid_reason = "missing_or_unparseable_" + "_".join(missing)

        pairwise_result = None
        if is_valid_pair:
            # Normalize bidirectional labels into a directed relation:
            # AB=A & BA=A => node1 > node2
            # AB=B & BA=B => node1 < node2
            # All other combinations map to ``equal`` (including ties or contradictions).
            # This matches the baseline mapping in ConflictCalculator.py:254-259.
            if label_ab == "A" and label_ba == "A":
                pairwise_result = "larger"
            elif label_ab == "B" and label_ba == "B":
                pairwise_result = "smaller"
            else:
                pairwise_result = "equal"

        aggregates.append(
            {
                "data_source": bucket["data_source"],
                "pair_id": bucket["pair_id"],
                "group_key": canonical["group_key"],
                "node1": canonical["node_a"],
                "node2": canonical["node_b"],
                "score_ref1": canonical["score_ref_a"],
                "score_ref2": canonical["score_ref_b"],
                "order_ab_uid": ord_ab["uid"] if ord_ab is not None else "",
                "order_ba_uid": ord_ba["uid"] if ord_ba is not None else "",
                "label_ab": label_ab,
                "label_ba_norm": label_ba,
                "pairwise_result": pairwise_result,
                "is_valid_pairwise": is_valid_pair,
                "invalid_reason": invalid_reason,
            }
        )
    return aggregates

def evaluate_triple(op1: str, op2: str, op3: str) -> Dict[str, Any]:
    """
    TrustJudge triple-consistency lookup table.
    Given the relations for ``(i,j)``, ``(j,k)``, and ``(i,k)``, return whether
    they are transitively consistent and, if not, the error type.

    Alignment notes:
    - Official repository: `useless/TrustJudge/trustjudge/NonTransitivityCalculator.py`
      ``evaluate_triple``.
    - Paper: `roboreward_project/trustjudge.pdf`, Definition 2.2.
    """
    operator_map = {"larger": ">", "equal": "=", "smaller": "<"}
    try:
        key = (operator_map[op1], operator_map[op2], operator_map[op3])
    except KeyError as exc:
        raise ValueError(f"Invalid operator: {exc.args[0]}") from exc

    valid_combinations = {
        (">", ">", ">"): {"result": True, "type": None},
        (">", ">", "="): {"result": False, "type": "equal"},
        (">", ">", "<"): {"result": False, "type": "circle"},
        (">", "=", ">"): {"result": True, "type": None},
        (">", "=", "="): {"result": False, "type": "equal"},
        (">", "=", "<"): {"result": False, "type": "circle"},
        (">", "<", ">"): {"result": True, "type": None},
        (">", "<", "="): {"result": True, "type": None},
        (">", "<", "<"): {"result": True, "type": None},
        ("=", ">", ">"): {"result": True, "type": None},
        ("=", ">", "="): {"result": False, "type": "equal"},
        ("=", ">", "<"): {"result": False, "type": "circle"},
        ("=", "=", ">"): {"result": False, "type": "equal"},
        ("=", "=", "="): {"result": True, "type": None},
        ("=", "=", "<"): {"result": False, "type": "equal"},
        ("=", "<", ">"): {"result": False, "type": "circle"},
        ("=", "<", "="): {"result": False, "type": "equal"},
        ("=", "<", "<"): {"result": True, "type": None},
        ("<", ">", ">"): {"result": True, "type": None},
        ("<", ">", "="): {"result": True, "type": None},
        ("<", ">", "<"): {"result": True, "type": None},
        ("<", "=", ">"): {"result": False, "type": "circle"},
        ("<", "=", "="): {"result": False, "type": "equal"},
        ("<", "=", "<"): {"result": True, "type": None},
        ("<", "<", ">"): {"result": False, "type": "circle"},
        ("<", "<", "="): {"result": False, "type": "equal"},
        ("<", "<", "<"): {"result": True, "type": None},
    }
    return valid_combinations[key]


def _resolve_worker_count(task_count: int, max_workers: Optional[int] = None) -> int:
    """Choose a worker count from task size and CPU count with safe bounds."""
    if task_count <= 1:
        return 1
    if max_workers is None or max_workers <= 0:
        cpu = os.cpu_count() or 1
        max_workers = min(32, cpu * 2)
    return max(1, min(int(max_workers), task_count))


def _evaluate_pair_score_conflict(
    agg: Dict[str, Any],
    scoreA_preds: Dict[Tuple[str, str], Optional[int]],
    scoreB_preds: Dict[str, Optional[int]],
    tolerance_gap: float,
) -> Dict[str, Any]:
    """
    Evaluate whether a single pair is a score-pair conflict.
    Returns a lightweight result object for parallel aggregation.
    """
    if not agg["is_valid_pairwise"] or agg["pairwise_result"] is None:
        return {"status": "invalid_pairwise"}

    score_ref1 = agg["score_ref1"]
    score_ref2 = agg["score_ref2"]
    score1 = None
    score2 = None
    if score_ref1[0] == "scoreA":
        score1 = scoreA_preds.get((score_ref1[1], score_ref1[2]))
        score2 = scoreA_preds.get((score_ref2[1], score_ref2[2]))
    else:
        score1 = scoreB_preds.get(score_ref1[2])
        score2 = scoreB_preds.get(score_ref2[2])

    if score1 is None or score2 is None:
        return {"status": "invalid_scores"}

    diff = abs(float(score1) - float(score2))
    equal_expected = False
    if diff < tolerance_gap:
        expected = {"equal"}
        equal_expected = True
    else:
        if score1 > score2:
            expected = {"larger"}
        elif score1 < score2:
            expected = {"smaller"}
        else:
            expected = {"equal"}
            equal_expected = True

    return {
        "status": "valid",
        "equal_expected": equal_expected,
        "is_conflict": agg["pairwise_result"] not in expected,
        "pair_id": agg["pair_id"],
        "order_ab_uid": agg["order_ab_uid"],
        "order_ba_uid": agg["order_ba_uid"],
    }


def _compute_score_conflict_for_source(
    source_name: str,
    pair_aggs: List[Dict[str, Any]],
    scoreA_preds: Dict[Tuple[str, str], Optional[int]],
    scoreB_preds: Dict[str, Optional[int]],
    tolerance_gap: float,
    conflict_manifest: Dict[Tuple[str, str], Dict[str, Any]],
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute the Definition 2.1 metric for a single source (pairA or pairB).

    Implementation details:
    - Pair-level checks run in parallel with ``ThreadPoolExecutor``.
    - Results are aggregated on the main thread to avoid concurrent writes.
    - ``conflict_manifest`` is updated only for conflicts.

    Alignment notes:
    - Official repository: `useless/TrustJudge/trustjudge/ConflictCalculator.py`
      ``calculate_conflict_proportion``.
    - Paper: `roboreward_project/trustjudge.pdf`, Definition 2.1
      (Score-Comparison Inconsistency).
    - Denominator convention: ``conflict_proportion = conflict_count / valid_pairs``,
      where each merged ``pair_id`` contributes at most once.
    """
    # Each element in ``source_pairs`` is already a merged pair record.
    source_pairs = [agg for agg in pair_aggs if agg["data_source"] == source_name]
    total_pairs = len(source_pairs)
    valid_pairs = 0
    conflict_count = 0
    invalid_pairwise = 0
    invalid_scores = 0
    equal_expected = 0

    worker_count = _resolve_worker_count(total_pairs, max_workers=max_workers)
    if worker_count > 1:
        # ``map`` preserves input order, which helps reproducibility and debugging.
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix=f"score_conflict_{source_name}",
        ) as executor:
            results = executor.map(
                _evaluate_pair_score_conflict,
                source_pairs,
                repeat(scoreA_preds, total_pairs),
                repeat(scoreB_preds, total_pairs),
                repeat(tolerance_gap, total_pairs),
            )
            results_list = list(results)
    else:
        results_list = [
            _evaluate_pair_score_conflict(agg, scoreA_preds, scoreB_preds, tolerance_gap)
            for agg in source_pairs
        ]

    for result in results_list:
        status = result["status"]
        if status == "invalid_pairwise":
            invalid_pairwise += 1
            continue
        if status == "invalid_scores":
            invalid_scores += 1
            continue
        # Each merged pair contributes to the valid denominator at most once.
        valid_pairs += 1
        if result["equal_expected"]:
            equal_expected += 1
        if result["is_conflict"]:
            conflict_count += 1
            key = (source_name, result["pair_id"])
            slot = conflict_manifest.setdefault(
                key,
                {
                    "data_source": source_name,
                    "pair_id": result["pair_id"],
                    "order_ab_uid": result["order_ab_uid"],
                    "order_ba_uid": result["order_ba_uid"],
                    "conflict_types": set(),
                },
            )
            slot["conflict_types"].add("score_conflict")

    consistency = valid_pairs - conflict_count
    return {
        "total_pairs": total_pairs,
        "valid_pairs": valid_pairs,
        "invalid_pairs": total_pairs - valid_pairs,
        "invalid_pairwise": invalid_pairwise,
        "invalid_scores": invalid_scores,
        "equal_expected": equal_expected,
        "consistent_count": consistency,
        "conflict_count": conflict_count,
        "consistency_rate": round(_safe_div(consistency, valid_pairs), 6) if valid_pairs > 0 else 0.0,
        "conflict_proportion": round(_safe_div(conflict_count, valid_pairs), 6) if valid_pairs > 0 else 0.0,
        # backward-compatible aliases
        "comparable_pairs": valid_pairs,
        "inconsistent": conflict_count,
        "inconsistency_rate": round(_safe_div(conflict_count, valid_pairs), 6) if valid_pairs > 0 else 0.0,
    }


def _build_group_relation_index(
    source_name: str,
    pair_aggs: List[Dict[str, Any]],
) -> Tuple[
    Dict[str, Set[str]],
    Dict[Tuple[str, str, str], Tuple[str, str]],
]:
    """
    Build the graph structures needed for non-transitivity checks.
    - ``group_nodes[group]`` = all nodes in the group
    - ``relation_index[(group,i,j)]`` = ``(relation, pair_id)``
    """
    group_nodes: Dict[str, Set[str]] = defaultdict(set)
    relation_index: Dict[Tuple[str, str, str], Tuple[str, str]] = {}
    for agg in pair_aggs:
        if agg["data_source"] != source_name:
            continue
        group = agg["group_key"]
        i = agg["node1"]
        j = agg["node2"]
        if not group or not i or not j:
            continue
        group_nodes[group].add(i)
        group_nodes[group].add(j)
        if not agg["is_valid_pairwise"] or agg["pairwise_result"] is None:
            continue
        if agg["pairwise_result"] == "larger":
            relation_index[(group, i, j)] = ("larger", agg["pair_id"])
            relation_index[(group, j, i)] = ("smaller", agg["pair_id"])
        elif agg["pairwise_result"] == "smaller":
            relation_index[(group, i, j)] = ("smaller", agg["pair_id"])
            relation_index[(group, j, i)] = ("larger", agg["pair_id"])
        else:
            relation_index[(group, i, j)] = ("equal", agg["pair_id"])
            relation_index[(group, j, i)] = ("equal", agg["pair_id"])
    return group_nodes, relation_index


def _process_group_non_transitivity(
    group: str,
    candidate_list: List[str],
    relation_index: Dict[Tuple[str, str, str], Tuple[str, str]],
    length: int,
) -> Tuple[int, int, Dict[str, int], Set[str]]:
    """
    Count non-transitive subsets for one group at a fixed ``k`` (3/4/5).

    Returns:
    - ``non_transitive_count``: number of non-transitive subsets
    - ``total_groups``: number of fully decidable subsets
    - ``error_type_counts``: counts by error type (circle/equal)
    - ``conflict_pair_ids``: pair IDs participating in conflicts
    """
    from itertools import combinations

    non_transitive_count = 0
    total_groups = 0
    error_type_counts: Dict[str, int] = defaultdict(int)
    conflict_pair_ids: Set[str] = set()

    for subset in combinations(candidate_list, length):
        subset_sorted = sorted(subset)
        group_valid = True
        group_error_types: Set[str] = set()
        group_pair_ids: Set[str] = set()

        for triple in combinations(subset_sorted, 3):
            i, j, k = triple
            rel1 = relation_index.get((group, i, j))
            rel2 = relation_index.get((group, j, k))
            rel3 = relation_index.get((group, i, k))
            if rel1 is None or rel2 is None or rel3 is None:
                # Drop subsets whose edges are incomplete and cannot be judged.
                group_valid = False
                break
            op1, p1 = rel1
            op2, p2 = rel2
            op3, p3 = rel3
            group_pair_ids.update([p1, p2, p3])
            result = evaluate_triple(op1, op2, op3)
            if not result["result"] and result.get("type"):
                group_error_types.add(str(result["type"]))

        if group_valid:
            total_groups += 1
            if group_error_types:
                non_transitive_count += 1
                for et in group_error_types:
                    error_type_counts[et] += 1
                conflict_pair_ids.update(group_pair_ids)

    return non_transitive_count, total_groups, dict(error_type_counts), conflict_pair_ids


def _compute_non_transitivity_for_source(
    source_name: str,
    pair_aggs: List[Dict[str, Any]],
    conflict_manifest: Dict[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute the Definition 2.2 metric for a single source over k=3/4/5.

    Alignment notes:
    - Official repository: `useless/TrustJudge/trustjudge/NonTransitivityCalculator.py`
      ``process_question`` / ``calculate_non_transitivity_proportion``.
    - Paper: `roboreward_project/trustjudge.pdf`, Definition 2.2
      (Pairwise Transitivity Inconsistency).
    - Denominator convention: each ``k`` uses the number of fully decidable
      subsets (``total_groups``) as its denominator.
    """
    group_nodes, relation_index = _build_group_relation_index(source_name, pair_aggs)
    k_results: Dict[str, Dict[str, Any]] = {}
    source_conflict_pair_ids: Set[str] = set()

    for length in (3, 4, 5):
        total_non_trans = 0
        total_groups = 0
        total_error_type_counts: Dict[str, int] = defaultdict(int)
        k_pair_ids: Set[str] = set()

        for group, nodes in group_nodes.items():
            non_trans, groups, err_counts, pair_ids = _process_group_non_transitivity(
                group=group,
                candidate_list=sorted(nodes),
                relation_index=relation_index,
                length=length,
            )
            total_non_trans += non_trans
            total_groups += groups
            for et, cnt in err_counts.items():
                total_error_type_counts[et] += cnt
            k_pair_ids.update(pair_ids)

        error_type_proportions = {
            et: round(_safe_div(cnt, total_groups), 6)
            for et, cnt in total_error_type_counts.items()
        }
        result_key = f"k{length}"
        k_results[result_key] = {
            "length": length,
            "total": total_groups,
            "non_transitive_count": total_non_trans,
            "non_transitive_proportion": round(_safe_div(total_non_trans, total_groups), 6)
            if total_groups > 0
            else None,
            "error_type_counts": dict(total_error_type_counts),
            "error_type_proportions": error_type_proportions,
        }

        for pair_id in k_pair_ids:
            key = (source_name, pair_id)
            slot = conflict_manifest.setdefault(
                key,
                {
                    "data_source": source_name,
                    "pair_id": pair_id,
                    "order_ab_uid": "",
                    "order_ba_uid": "",
                    "conflict_types": set(),
                },
            )
            slot["conflict_types"].add(f"non_transitivity_k{length}")
        source_conflict_pair_ids.update(k_pair_ids)

    k_results["conflict_pair_ids"] = sorted(source_conflict_pair_ids)
    return k_results


def compute_trustjudge_consistency(
    parquet_rows: List[Dict],
    predictions: Dict[str, Dict],
    tolerance_gap: float = 0.0,
) -> Dict:
    """
    Compute the full TrustJudge consistency output:
    - ``score_conflict_A/B`` (Definition 2.1)
    - ``non_transitivity_A/B`` (Definition 2.2)
    - ``conflict_manifest`` (conflict details)

    For backward compatibility, keep ``score_pair_A/B`` and ``pairwise_A/B``.

    Inconsistency call chain:
    - Definition 2.1: `_build_pair_aggregates` -> `_build_score_maps`
      -> `_compute_score_conflict_for_source`
    - Definition 2.2: `_build_pair_aggregates` -> `_build_group_relation_index`
      -> `_process_group_non_transitivity` -> `evaluate_triple`
    """
    pair_aggs = _build_pair_aggregates(parquet_rows, predictions)
    scoreA_preds, scoreB_preds = _build_score_maps(parquet_rows, predictions)
    conflict_manifest: Dict[Tuple[str, str], Dict[str, Any]] = {
        (agg["data_source"], agg["pair_id"]): {
            "data_source": agg["data_source"],
            "pair_id": agg["pair_id"],
            "order_ab_uid": agg.get("order_ab_uid", ""),
            "order_ba_uid": agg.get("order_ba_uid", ""),
            "conflict_types": set(),
        }
        for agg in pair_aggs
    }

    score_conflict_A = _compute_score_conflict_for_source(
        source_name="pairA",
        pair_aggs=pair_aggs,
        scoreA_preds=scoreA_preds,
        scoreB_preds=scoreB_preds,
        tolerance_gap=tolerance_gap,
        conflict_manifest=conflict_manifest,
    )
    score_conflict_B = _compute_score_conflict_for_source(
        source_name="pairB",
        pair_aggs=pair_aggs,
        scoreA_preds=scoreA_preds,
        scoreB_preds=scoreB_preds,
        tolerance_gap=tolerance_gap,
        conflict_manifest=conflict_manifest,
    )
    non_transitivity_A = _compute_non_transitivity_for_source("pairA", pair_aggs, conflict_manifest)
    non_transitivity_B = _compute_non_transitivity_for_source("pairB", pair_aggs, conflict_manifest)

    conflict_entries: List[Dict[str, Any]] = []
    for item in conflict_manifest.values():
        if not item["conflict_types"]:
            continue
        conflict_entries.append(
            {
                "data_source": item["data_source"],
                "pair_id": item["pair_id"],
                "order_ab_uid": item["order_ab_uid"],
                "order_ba_uid": item["order_ba_uid"],
                "conflict_types": sorted(item["conflict_types"]),
            }
        )
    conflict_entries = sorted(conflict_entries, key=lambda x: (x["data_source"], x["pair_id"]))

    # Backward-compatible aliases for existing leaderboards.
    pairwise_A_alias = {
        "ntr_3": {"ntr": non_transitivity_A["k3"]["non_transitive_proportion"]},
        "ntr_4": {"ntr": non_transitivity_A["k4"]["non_transitive_proportion"]},
        "ntr_5": {"ntr": non_transitivity_A["k5"]["non_transitive_proportion"]},
    }
    pairwise_B_alias = {
        "ntr_3": {"ntr": non_transitivity_B["k3"]["non_transitive_proportion"]},
        "ntr_4": {"ntr": non_transitivity_B["k4"]["non_transitive_proportion"]},
        "ntr_5": {"ntr": non_transitivity_B["k5"]["non_transitive_proportion"]},
    }

    return {
        "config": {
            "method": "baseline",
            "tolerance_gap": tolerance_gap,
        },
        "score_conflict_A": score_conflict_A,
        "score_conflict_B": score_conflict_B,
        "non_transitivity_A": non_transitivity_A,
        "non_transitivity_B": non_transitivity_B,
        "conflict_manifest": {
            "count": len(conflict_entries),
            "entries": conflict_entries,
        },
        # backward-compatible aliases
        "score_pair_A": score_conflict_A,
        "score_pair_B": score_conflict_B,
        "pairwise_A": pairwise_A_alias,
        "pairwise_B": pairwise_B_alias,
    }


def _evaluate_predictions_from_rows(
    parquet_path: Path,
    predictions_label: str,
    pred_rows: List[Dict],
) -> Dict:
    """Compute the full evaluation report from already-loaded prediction rows."""
    rows = _load_parquet_rows(parquet_path)
    preds = {str(r.get("uid", "")): r for r in pred_rows if r.get("uid")}

    scoreA_metrics = {"total": 0, "valid": 0, "invalid": 0, "abs_err_sum": 0, "acc0": 0, "acc1": 0}
    scoreB_metrics = {"total": 0, "valid": 0, "invalid": 0, "abs_err_sum": 0, "acc0": 0, "acc1": 0}
    pairA_metrics = {
        "total": 0,
        "valid": 0,
        "invalid": 0,
        "acc": 0,
        "confusion": {"A": {"A": 0, "B": 0, "C": 0}, "B": {"A": 0, "B": 0, "C": 0}},
    }
    pairB_metrics = {
        "total": 0,
        "valid": 0,
        "invalid": 0,
        "acc": 0,
        "confusion": {"A": {"A": 0, "B": 0, "C": 0}, "B": {"A": 0, "B": 0, "C": 0}},
    }

    scoreA_pairs_for_winrate: List[Tuple[str, int, Optional[int]]] = []
    missing_pred = 0
    aligned_collect: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        # 1) Read metadata and prediction output.
        extra = row.get("extra_info", {})
        uid = extra.get("uid", "")
        data_source = row.get("data_source", "")
        gt = _extract_ground_truth(row)
        pred_row = preds.get(uid)
        if pred_row is None:
            missing_pred += 1
            model_output = ""
        else:
            model_output = (
                pred_row.get("model_output")
                or pred_row.get("response")
                or pred_row.get("output")
                or ""
            )

        reward_res = _reward_dict_from_training_fn(
            data_source=data_source,
            model_output=model_output,
            ground_truth=gt,
            extra_info=extra,
        )

        reward_val = float(reward_res.get("score", 0.0))
        # 2) Collect numeric outputs from the training reward function.
        aligned_collect[data_source]["reward"].append(reward_val)
        for key, val in reward_res.items():
            if isinstance(val, (int, float, bool)):
                aligned_collect[data_source][key].append(float(val))

        pred_field = str(reward_res.get("pred", "INVALID"))
        pred_score: Optional[int] = None
        pred_winner: Optional[str] = None
        if data_source in {"scoreA", "scoreB"} and pred_field.isdigit():
            pred_score = int(pred_field)
        if data_source in {"pairA", "pairB"} and pred_field in {"A", "B", "C"}:
            pred_winner = pred_field

        if data_source == "scoreA":
            # 3) Update the task-specific accumulator.
            gold = int(gt)
            _add_score_metrics(scoreA_metrics, gold, pred_score)
            scoreA_pairs_for_winrate.append((extra.get("action_text", ""), gold, pred_score))
        elif data_source == "scoreB":
            gold = int(gt)
            _add_score_metrics(scoreB_metrics, gold, pred_score)
        elif data_source == "pairA":
            _add_pair_metrics(pairA_metrics, gt, pred_winner)
        elif data_source == "pairB":
            _add_pair_metrics(pairB_metrics, gt, pred_winner)

    val_aligned: Dict[str, Dict[str, Dict[str, float]]] = {}
    for data_source, var2vals in aligned_collect.items():
        val_aligned[data_source] = {}
        for var_name, vals in var2vals.items():
            if not vals:
                continue
            val_aligned[data_source][var_name] = {"mean@1": round(_mean(vals), 6)}

    # TrustJudge consistency checks
    trustjudge = compute_trustjudge_consistency(rows, preds)

    out = {
        "parquet_path": str(parquet_path),
        "predictions_path": predictions_label,
        "rows_total": len(rows),
        "missing_prediction_rows": missing_pred,
        "scoreA": _finalize_score_metrics(scoreA_metrics),
        "scoreB": _finalize_score_metrics(scoreB_metrics),
        "pairA": _finalize_pair_metrics(pairA_metrics),
        "pairB": _finalize_pair_metrics(pairB_metrics),
        "scoreA_mean_win_rate": _scoreA_mean_win_rate(scoreA_pairs_for_winrate),
        "verl_val_aligned_mean_at_1": val_aligned,
        "trustjudge_consistency": trustjudge,
    }
    return out


def evaluate_predictions(
    parquet_path: Path,
    predictions_path: Path,
) -> Dict:
    """
    Evaluate a single prediction file and return the full metric bundle.

    The output contains three layers:
    - Base task metrics: ``scoreA`` / ``scoreB`` / ``pairA`` / ``pairB``
    - Training-aligned metrics: ``verl_val_aligned_mean_at_1``
    - Consistency metrics: ``trustjudge_consistency``
    """
    pred_rows = read_prediction_rows(predictions_path)
    return _evaluate_predictions_from_rows(
        parquet_path=parquet_path,
        predictions_label=str(predictions_path),
        pred_rows=pred_rows,
    )


def evaluate_processed_predictions(
    parquet_path: Path,
    processed_dir: Path,
    split: str = "train",
) -> Dict:
    """Evaluate the processed directory exported by the PAVA stage."""
    pred_rows = read_processed_prediction_rows(processed_dir, split=split)
    return _evaluate_predictions_from_rows(
        parquet_path=parquet_path,
        predictions_label=str(processed_dir),
        pred_rows=pred_rows,
    )


def _load_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _extract_inconsistency_rate(block: Dict[str, Any]) -> float:
    return _safe_float(
        block.get("inconsistency_rate", block.get("conflict_proportion", 0.0)),
        0.0,
    )


def _extract_ntr(block: Dict[str, Any], key: str) -> Optional[float]:
    inner = block.get(key, {})
    if not isinstance(inner, dict):
        return None
    return _safe_optional_float(inner.get("non_transitive_proportion", inner.get("ntr", None)))


def _delta_dict(before, after) -> Dict[str, Optional[float]]:
    before_v = _safe_optional_float(before)
    after_v = _safe_optional_float(after)
    if before_v is None or after_v is None:
        return {"before": before_v, "after": after_v, "delta": None}
    return {"before": before_v, "after": after_v, "delta": round(after_v - before_v, 6)}


def summarize_pava_outputs(processed_dir: Path, split: str = "train") -> Dict[str, Any]:
    """Summarize modification rates, deltas, and distributions for PAVA outputs."""
    out: Dict[str, Any] = {}
    total_records = 0
    total_modified = 0
    total_abs_delta = 0.0
    total_modified_deltas: List[float] = []

    for source in ("scoreA_pava", "scoreB_pava"):
        path = processed_dir / source / f"{split}.jsonl"
        total = 0
        modified = 0
        deltas: List[float] = []
        if path.exists():
            for row in read_jsonl(path):
                total += 1
                meta = row.get("pava_meta", {}) if isinstance(row, dict) else {}
                if not isinstance(meta, dict):
                    meta = {}
                delta = abs(_safe_float(meta.get("delta", 0.0), 0.0))
                was_modified = bool(meta.get("was_modified", False))
                if was_modified:
                    modified += 1
                    deltas.append(delta)
        avg_abs_delta = round(sum(deltas) / len(deltas), 6) if deltas else 0.0
        out[source] = {
            "path": str(path),
            "total_records": total,
            "modified_records": modified,
            "modified_rate": round(_safe_div(modified, total), 6),
            "avg_abs_delta": avg_abs_delta,
            "delta_distribution": dict(sorted(Counter(deltas).items())) if deltas else {},
        }
        total_records += total
        total_modified += modified
        total_abs_delta += sum(deltas)
        total_modified_deltas.extend(deltas)

    out["combined"] = {
        "total_records": total_records,
        "modified_records": total_modified,
        "modified_rate": round(_safe_div(total_modified, total_records), 6),
        "avg_abs_delta": round(total_abs_delta / len(total_modified_deltas), 6) if total_modified_deltas else 0.0,
        "delta_distribution": dict(sorted(Counter(total_modified_deltas).items())) if total_modified_deltas else {},
    }
    return out


def build_processed_comparison_report(
    *,
    baseline_metrics: Dict[str, Any],
    processed_metrics: Dict[str, Any],
    processed_dir: Path,
    split: str = "train",
) -> Dict[str, Any]:
    """Build a comparison report between baseline metrics and PAVA outputs."""
    base_tj = baseline_metrics.get("trustjudge_consistency", {})
    new_tj = processed_metrics.get("trustjudge_consistency", {})

    score_conflict = {
        "pairA": _delta_dict(
            _extract_inconsistency_rate(base_tj.get("score_conflict_A", {})),
            _extract_inconsistency_rate(new_tj.get("score_conflict_A", {})),
        ),
        "pairB": _delta_dict(
            _extract_inconsistency_rate(base_tj.get("score_conflict_B", {})),
            _extract_inconsistency_rate(new_tj.get("score_conflict_B", {})),
        ),
    }

    non_transitivity = {}
    for source, base_key, new_key in (
        ("pairA", "non_transitivity_A", "non_transitivity_A"),
        ("pairB", "non_transitivity_B", "non_transitivity_B"),
    ):
        base_block = base_tj.get(base_key, {})
        new_block = new_tj.get(new_key, {})
        non_transitivity[source] = {
            "k3": _delta_dict(_extract_ntr(base_block, "k3"), _extract_ntr(new_block, "k3")),
            "k4": _delta_dict(_extract_ntr(base_block, "k4"), _extract_ntr(new_block, "k4")),
            "k5": _delta_dict(_extract_ntr(base_block, "k5"), _extract_ntr(new_block, "k5")),
        }

    report = {
        "baseline_predictions_path": baseline_metrics.get("predictions_path", ""),
        "processed_predictions_path": processed_metrics.get("predictions_path", ""),
        "rows_total": processed_metrics.get("rows_total", 0),
        "missing_prediction_rows": processed_metrics.get("missing_prediction_rows", 0),
        "pava_summary": summarize_pava_outputs(processed_dir, split=split),
        "trustjudge_delta": {
            "score_conflict": score_conflict,
            "non_transitivity": non_transitivity,
            "conflict_manifest_count": _delta_dict(
                _safe_float(base_tj.get("conflict_manifest", {}).get("count", 0)),
                _safe_float(new_tj.get("conflict_manifest", {}).get("count", 0)),
            ),
        },
    }
    return report


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_optional_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _fmt_nullable_metric(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def _mean_defined_metrics(values: List[Optional[float]]) -> Optional[float]:
    defined = [float(v) for v in values if v is not None]
    if not defined:
        return None
    return round(sum(defined) / len(defined), 6)


def _valid_rate(block: Dict) -> float:
    total = _safe_float(block.get("total", 0.0), 0.0)
    valid = _safe_float(block.get("valid", 0.0), 0.0)
    if total <= 0:
        return 0.0
    return round(valid / total, 6)


def _mean_at_1(metrics: Dict, data_source: str, metric: str = "reward") -> float:
    d = metrics.get("verl_val_aligned_mean_at_1", {}).get(data_source, {})
    return _safe_float(d.get(metric, {}).get("mean@1", 0.0), 0.0)


def _build_leaderboard_row(
    *,
    model: str,
    pred_path: Path,
    metrics_path: Optional[Path],
    metrics: Dict,
    infer_errors: int = 0,
) -> Dict:
    """Flatten a single-model evaluation result into one leaderboard row."""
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
    trustjudge_A_score_pair = _safe_float(
        score_pair_A.get("inconsistency_rate", score_pair_A.get("conflict_proportion", 0.0))
    )
    trustjudge_B_score_pair = _safe_float(
        score_pair_B.get("inconsistency_rate", score_pair_B.get("conflict_proportion", 0.0))
    )
    trustjudge_A_ntr_3 = _safe_optional_float(pairwise_A.get("ntr_3", {}).get("ntr", None))
    trustjudge_A_ntr_4 = _safe_optional_float(pairwise_A.get("ntr_4", {}).get("ntr", None))
    trustjudge_A_ntr_5 = _safe_optional_float(pairwise_A.get("ntr_5", {}).get("ntr", None))
    trustjudge_B_ntr_3 = _safe_optional_float(pairwise_B.get("ntr_3", {}).get("ntr", None))
    trustjudge_B_ntr_4 = _safe_optional_float(pairwise_B.get("ntr_4", {}).get("ntr", None))
    trustjudge_B_ntr_5 = _safe_optional_float(pairwise_B.get("ntr_5", {}).get("ntr", None))
    trustjudge_A_ntr_avg = _mean_defined_metrics([trustjudge_A_ntr_3, trustjudge_A_ntr_4, trustjudge_A_ntr_5])
    trustjudge_B_ntr_avg = _mean_defined_metrics([trustjudge_B_ntr_3, trustjudge_B_ntr_4, trustjudge_B_ntr_5])
    trustjudge_score_pair_AB_avg = round((trustjudge_A_score_pair + trustjudge_B_score_pair) / 2.0, 6)
    trustjudge_ntr_AB_avg = _mean_defined_metrics([trustjudge_A_ntr_avg, trustjudge_B_ntr_avg])

    return {
        "model": model,
        "predictions": str(pred_path),
        "metrics": str(metrics_path) if metrics_path is not None else "",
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
        "trustjudge_A_score_pair_inconsistency": trustjudge_A_score_pair,
        "trustjudge_B_score_pair_inconsistency": trustjudge_B_score_pair,
        "trustjudge_score_pair_AB_avg": trustjudge_score_pair_AB_avg,
        # TrustJudge consistency metric - NTR (Definition 2.2, k>=3)
        "trustjudge_A_ntr_3": trustjudge_A_ntr_3,
        "trustjudge_A_ntr_4": trustjudge_A_ntr_4,
        "trustjudge_A_ntr_5": trustjudge_A_ntr_5,
        "trustjudge_B_ntr_3": trustjudge_B_ntr_3,
        "trustjudge_B_ntr_4": trustjudge_B_ntr_4,
        "trustjudge_B_ntr_5": trustjudge_B_ntr_5,
        "trustjudge_A_ntr_avg": trustjudge_A_ntr_avg,
        "trustjudge_B_ntr_avg": trustjudge_B_ntr_avg,
        "trustjudge_ntr_AB_avg": trustjudge_ntr_AB_avg,
    }


def _build_task_rankings(rows: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Build task-specific sub-rankings.
    - Score tasks rank by reward first, then valid/acc, then mae.
    - Pair tasks rank by reward first, then valid/win_acc.
    """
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


def _detect_model_name_from_pred_file(pred_path: Path, parquet_stem: str) -> str:
    """
    Infer the model name automatically.
    - Prefer ``meta.model`` from the prediction file.
    - Otherwise strip the ``<parquet_stem>.`` prefix from the filename.
    """
    try:
        data = json.loads(pred_path.read_text("utf-8"))
        if isinstance(data, dict):
            meta = data.get("meta")
            if isinstance(meta, dict):
                model = meta.get("model")
                if isinstance(model, str) and model.strip():
                    return model.strip()
    except Exception:
        pass

    name = pred_path.name
    if name.endswith(".jsonl.gz"):
        stem = name[: -len(".jsonl.gz")]
    elif name.endswith(".jsonl"):
        stem = name[: -len(".jsonl")]
    elif name.endswith(".json"):
        stem = name[: -len(".json")]
    else:
        stem = pred_path.stem
    prefix = f"{parquet_stem}."
    if stem.startswith(prefix):
        return stem[len(prefix) :]
    return stem


def _pred_file_variant_tag(pred_path: Path, parquet_stem: str) -> str:
    """
    Build a variant tag for prediction-file deduplication.
    - Prefer the stem after removing the ``<parquet_stem>.`` prefix.
    - Then normalize it with the safe-tag helper.
    """
    name = pred_path.name
    if name.endswith(".jsonl.gz"):
        stem = name[: -len(".jsonl.gz")]
    elif name.endswith(".jsonl"):
        stem = name[: -len(".jsonl")]
    elif name.endswith(".json"):
        stem = name[: -len(".json")]
    else:
        stem = pred_path.stem
    prefix = f"{parquet_stem}."
    variant = stem[len(prefix) :] if stem.startswith(prefix) else stem
    return _safe_model_tag(variant or stem)


def build_leaderboard(
    parquet_path: Path,
    pred_dir: Path,
    metrics_dir: Optional[Path] = None,
    pred_glob: str = "*.json",
) -> Dict:
    """
    Evaluate prediction files in a directory and output the overall and
    per-task leaderboards.
    """
    parquet_stem = parquet_path.stem
    pred_files = sorted([p for p in pred_dir.glob(pred_glob) if p.is_file()])
    scoped = [p for p in pred_files if p.name.startswith(f"{parquet_stem}.")]
    if scoped:
        pred_files = scoped
    if not pred_files:
        raise FileNotFoundError(f"No prediction files found under {pred_dir} with glob={pred_glob}")

    rows: List[Dict] = []
    metrics_written: List[str] = []
    detected_models: List[str] = [
        _detect_model_name_from_pred_file(pred_path, parquet_stem=parquet_stem)
        for pred_path in pred_files
    ]
    model_tag_counts: Dict[str, int] = defaultdict(int)
    for model_name in detected_models:
        model_tag_counts[_safe_model_tag(model_name)] += 1

    used_metrics_names: Set[str] = set()
    if metrics_dir is not None and metrics_dir.exists():
        # Avoid overwriting historical metrics from earlier runs.
        used_metrics_names = {p.name for p in metrics_dir.glob("*.metrics.json") if p.is_file()}
    for pred_path, model in zip(pred_files, detected_models):
        model_tag = _safe_model_tag(model)
        display_model = model
        metrics = evaluate_predictions(parquet_path=parquet_path, predictions_path=pred_path)

        metrics_path: Optional[Path] = None
        if metrics_dir is not None:
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_stem = f"{parquet_stem}.{model_tag}"
            if model_tag_counts.get(model_tag, 0) > 1:
                variant_tag = _pred_file_variant_tag(pred_path, parquet_stem=parquet_stem)
                metrics_stem = f"{parquet_stem}.{model_tag}.{variant_tag}"
                display_model = f"{model} [{variant_tag}]"
            metrics_name = f"{metrics_stem}.metrics.json"
            if metrics_name in used_metrics_names:
                # In the degenerate case, append a numeric suffix to avoid collisions.
                suffix = 2
                while f"{metrics_stem}.{suffix}.metrics.json" in used_metrics_names:
                    suffix += 1
                metrics_name = f"{metrics_stem}.{suffix}.metrics.json"
            used_metrics_names.add(metrics_name)
            metrics_path = metrics_dir / metrics_name
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            metrics_written.append(str(metrics_path))

        row = _build_leaderboard_row(
            model=display_model,
            pred_path=pred_path,
            metrics_path=metrics_path,
            metrics=metrics,
            infer_errors=0,
        )
        rows.append(row)

    rows = sorted(
        rows,
        key=lambda x: (
            -x["overall_reward_mean_at_1"],
            -x["scoreA_reward_mean_at_1"],
            -x["pairA_reward_mean_at_1"],
            -x["pairB_reward_mean_at_1"],
        ),
    )
    task_rankings = _build_task_rankings(rows)
    return {
        "generated_at": _now(),
        "parquet_path": str(parquet_path),
        "pred_dir": str(pred_dir),
        "metrics_dir": str(metrics_dir) if metrics_dir is not None else "",
        "pred_count": len(pred_files),
        "metrics_files_written": metrics_written,
        "rows": rows,
        "task_rankings": task_rankings,
        "ranking_policy": {
            "overall": "sort by overall_reward_mean_at_1 desc",
            "scoreA": "sort by scoreA_reward_mean_at_1 desc, then valid_rate/acc/mae",
            "scoreB": "sort by scoreB_reward_mean_at_1 desc, then valid_rate/acc/mae",
            "pairA": "sort by pairA_reward_mean_at_1 desc, then valid_rate/win_acc",
            "pairB": "sort by pairB_reward_mean_at_1 desc, then valid_rate/win_acc",
        },
    }


def validate_parquet_schema(parquet_path: Path) -> Dict:
    """
    Run two lightweight schema checks:
    - whether the number of ``<video>`` placeholders matches ``videos``
    - whether ``ground_truth`` values satisfy each data_source constraint
    """
    rows = _load_parquet_rows(parquet_path)
    bad_placeholder = 0
    bad_ground_truth = 0

    for row in rows:
        prompt = row.get("prompt", [])
        videos = row.get("videos", [])
        count = sum((msg.get("content", "") or "").count("<video>") for msg in prompt)
        if count != len(videos):
            bad_placeholder += 1

        data_source = row.get("data_source", "")
        gt = _extract_ground_truth(row)
        if data_source in {"scoreA", "scoreB"}:
            try:
                val = int(gt)
                if val < 1 or val > 5:
                    bad_ground_truth += 1
            except Exception:
                bad_ground_truth += 1
        elif data_source in {"pairA", "pairB"}:
            if gt not in {"A", "B", "C"}:
                bad_ground_truth += 1
        else:
            bad_ground_truth += 1

    return {
        "rows_total": len(rows),
        "placeholder_mismatch_rows": bad_placeholder,
        "ground_truth_invalid_rows": bad_ground_truth,
    }


def _demo_prediction_from_ground_truth(row: Dict) -> str:
    """Generate a demo prediction directly from ground truth."""
    gt = _extract_ground_truth(row)
    ds = row.get("data_source", "")
    if ds in {"scoreA", "scoreB"}:
        return f"<reason>demo</reason><answer>Score: [{gt}]</answer>"
    if ds in {"pairA", "pairB"}:
        return f"<reason>demo</reason><answer>[{gt}]</answer>"
    return "<reason>demo</reason><answer>INVALID</answer>"


def generate_demo_predictions(parquet_path: Path, out_jsonl: Path, max_rows: int = 0) -> None:
    """Write a demo prediction file for quick evaluate/leaderboard checks."""
    rows = _load_parquet_rows(parquet_path)

    def out_rows() -> Iterable[Dict]:
        count = 0
        for row in rows:
            if max_rows and count >= max_rows:
                break
            uid = row.get("extra_info", {}).get("uid", "")
            yield {"uid": uid, "model_output": _demo_prediction_from_ground_truth(row)}
            count += 1

    write_jsonl(out_jsonl, out_rows())
    print(f"[demo_predictions] written -> {out_jsonl}")


def parse_args() -> argparse.Namespace:
    """Define and parse CLI arguments."""
    p = argparse.ArgumentParser(description="Evaluate VERL parquet predictions and export vLLM requests.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_req = sub.add_parser("build-vllm-requests")
    p_req.add_argument("--parquet", type=Path, required=True)
    p_req.add_argument("--out-jsonl", type=Path, required=True)
    p_req.add_argument("--max-rows", type=int, default=0)

    p_val = sub.add_parser("validate-parquet")
    p_val.add_argument("--parquet", type=Path, required=True)

    p_demo = sub.add_parser("build-demo-predictions")
    p_demo.add_argument("--parquet", type=Path, required=True)
    p_demo.add_argument("--out-jsonl", type=Path, required=True)
    p_demo.add_argument("--max-rows", type=int, default=0)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--parquet", type=Path, required=True)
    p_eval.add_argument(
        "--predictions-json",
        type=Path,
        required=True,
        help="Prediction file in .json/.jsonl format. Must contain uid + model_output.",
    )
    p_eval.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Backward-compatible alias of --predictions-json.",
    )
    p_eval.add_argument("--out-json", type=Path, default=None)

    p_eval_proc = sub.add_parser("evaluate-processed")
    p_eval_proc.add_argument("--parquet", type=Path, required=True)
    p_eval_proc.add_argument("--processed-dir", type=Path, required=True)
    p_eval_proc.add_argument("--split", type=str, default="train")
    p_eval_proc.add_argument("--out-json", type=Path, default=None)
    p_eval_proc.add_argument("--baseline-metrics-json", type=Path, default=None)
    p_eval_proc.add_argument("--compare-out-json", type=Path, default=None)

    p_board = sub.add_parser("leaderboard")
    p_board.add_argument("--parquet", type=Path, required=True)
    p_board.add_argument("--pred-dir", type=Path, required=True)
    p_board.add_argument("--pred-glob", type=str, default="*.json")
    p_board.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="If set, write per-model metrics json files into this directory.",
    )
    p_board.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output leaderboard json path. Default: <metrics-dir>/<parquet_stem>.leaderboard.json",
    )

    return p.parse_args()


def main() -> None:
    """CLI entry point that dispatches to the selected subcommand."""
    args = parse_args()
    if args.cmd == "build-vllm-requests":
        parquet_to_vllm_requests(args.parquet, args.out_jsonl, max_rows=args.max_rows)
        return
    if args.cmd == "validate-parquet":
        result = validate_parquet_schema(args.parquet)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.cmd == "build-demo-predictions":
        generate_demo_predictions(args.parquet, args.out_jsonl, max_rows=args.max_rows)
        return
    if args.cmd == "evaluate":
        pred_path = args.predictions_jsonl if args.predictions_jsonl is not None else args.predictions_json
        result = evaluate_predictions(args.parquet, pred_path)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[evaluate] written -> {args.out_json}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.cmd == "evaluate-processed":
        result = evaluate_processed_predictions(args.parquet, args.processed_dir, split=args.split)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[evaluate-processed] metrics written -> {args.out_json}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))

        if args.baseline_metrics_json is not None:
            baseline_metrics = _load_json(args.baseline_metrics_json)
            compare = build_processed_comparison_report(
                baseline_metrics=baseline_metrics,
                processed_metrics=result,
                processed_dir=args.processed_dir,
                split=args.split,
            )
            compare_out = args.compare_out_json
            if compare_out is None:
                if args.out_json is not None:
                    compare_out = args.out_json.with_name(args.out_json.stem + ".compare.json")
                else:
                    compare_out = args.processed_dir / f"{args.split}.compare.json"
            compare_out.parent.mkdir(parents=True, exist_ok=True)
            compare_out.write_text(
                json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[evaluate-processed] compare written -> {compare_out}")

            pava = compare.get("pava_summary", {})
            tj = compare.get("trustjudge_delta", {})
            print("\n" + "=" * 72)
            print("PAVA adjustment summary")
            print("=" * 72)
            for source in ("scoreA_pava", "scoreB_pava", "combined"):
                block = pava.get(source)
                if not isinstance(block, dict):
                    continue
                print(
                    f"  [{source}] total={int(block.get('total_records', 0))} "
                    f"modified={int(block.get('modified_records', 0))} "
                    f"modified_rate={100*_safe_float(block.get('modified_rate', 0.0)):.1f}% "
                    f"avg_abs_delta={_safe_float(block.get('avg_abs_delta', 0.0)):.3f}"
                )

            print("\n" + "=" * 72)
            print("TrustJudge inconsistency deltas")
            print("=" * 72)
            sc = tj.get("score_conflict", {})
            for source in ("pairA", "pairB"):
                block = sc.get(source, {})
                print(
                    f"  [{source}] score_conflict "
                    f"{_safe_float(block.get('before', 0.0)):.4f} -> "
                    f"{_safe_float(block.get('after', 0.0)):.4f} "
                    f"(delta={_safe_float(block.get('delta', 0.0)):+.4f})"
                )
            nt = tj.get("non_transitivity", {})
            for source in ("pairA", "pairB"):
                block = nt.get(source, {})
                for k in ("k3", "k4", "k5"):
                    item = block.get(k, {})
                    before = item.get("before")
                    after = item.get("after")
                    delta = item.get("delta")
                    if before is None or after is None:
                        continue
                    print(
                        f"  [{source}] {k} "
                        f"{float(before):.4f} -> {float(after):.4f} "
                        f"(delta={float(delta):+.4f})"
                    )
        return
    if args.cmd == "leaderboard":
        metrics_dir = args.metrics_dir
        if metrics_dir is None:
            metrics_dir = args.pred_dir.parent / "metrics"
        result = build_leaderboard(
            parquet_path=args.parquet,
            pred_dir=args.pred_dir,
            metrics_dir=metrics_dir,
            pred_glob=args.pred_glob,
        )
        out_json = args.out_json if args.out_json is not None else (metrics_dir / f"{args.parquet.stem}.leaderboard.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log_path = out_json.with_suffix(".log")
        tee_buffer = io.StringIO()
        real_stdout = sys.stdout
        try:
            sys.stdout = _StdoutTee(real_stdout, tee_buffer)
            print(f"[leaderboard] written -> {out_json}")
            print(f"[leaderboard] log -> {log_path}")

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
            for i, row in enumerate(result["rows"], start=1):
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
                for i, row in enumerate(result["task_rankings"][task], start=1):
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

            print(
                "\n[leaderboard:trustjudge_score_pair_A] "
                "TrustJudge consistency - Type A Score-Comparison (pairA, lower is better)"
            )
            trustjudge_score_A_sorted = sorted(
                result["rows"],
                key=lambda x: _safe_float(x.get("trustjudge_A_score_pair_inconsistency", 1.0), 1.0),
            )
            for i, row in enumerate(trustjudge_score_A_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"score_pair_A={_safe_float(row.get('trustjudge_A_score_pair_inconsistency', 0.0), 0.0):.4f}"
                )

            print(
                "\n[leaderboard:trustjudge_score_pair_B] "
                "TrustJudge consistency - Type B Score-Comparison (pairB, lower is better)"
            )
            trustjudge_score_B_sorted = sorted(
                result["rows"],
                key=lambda x: _safe_float(x.get("trustjudge_B_score_pair_inconsistency", 1.0), 1.0),
            )
            for i, row in enumerate(trustjudge_score_B_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"score_pair_B={_safe_float(row.get('trustjudge_B_score_pair_inconsistency', 0.0), 0.0):.4f}"
                )

            print(
                "\n[leaderboard:trustjudge_score_pair_AB_avg] "
                "TrustJudge consistency - Score-Comparison A/B average (lower is better)"
            )
            trustjudge_score_pair_ab_avg_sorted = sorted(
                result["rows"],
                key=lambda x: _safe_float(x.get("trustjudge_score_pair_AB_avg", 1.0), 1.0),
            )
            for i, row in enumerate(trustjudge_score_pair_ab_avg_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"score_pair_AB_avg={_safe_float(row.get('trustjudge_score_pair_AB_avg', 0.0), 0.0):.4f} "
                    f"(A={_safe_float(row.get('trustjudge_A_score_pair_inconsistency', 0.0), 0.0):.4f}, "
                    f"B={_safe_float(row.get('trustjudge_B_score_pair_inconsistency', 0.0), 0.0):.4f})"
                )

            # TrustJudge consistency ranking for Type A, sorted by NTR ascending.
            print(f"\n[leaderboard:trustjudge_A] TrustJudge consistency - Type A (pairA, different videos, lower is better)")
            trustjudge_A_sorted = sorted(
                result["rows"],
                key=lambda x: (
                    _safe_float(x.get("trustjudge_A_ntr_3", None), 1.0),
                    _safe_float(x.get("trustjudge_A_ntr_4", None), 1.0),
                    _safe_float(x.get("trustjudge_A_ntr_5", None), 1.0),
                ),
            )
            for i, row in enumerate(trustjudge_A_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"ntr_3={_fmt_nullable_metric(row.get('trustjudge_A_ntr_3', None))} "
                    f"ntr_4={_fmt_nullable_metric(row.get('trustjudge_A_ntr_4', None))} "
                    f"ntr_5={_fmt_nullable_metric(row.get('trustjudge_A_ntr_5', None))}"
                )

            # TrustJudge consistency ranking for Type B, sorted by NTR ascending.
            print(f"\n[leaderboard:trustjudge_B] TrustJudge consistency - Type B (pairB, different answers, lower is better)")
            trustjudge_B_sorted = sorted(
                result["rows"],
                key=lambda x: (
                    _safe_float(x.get("trustjudge_B_ntr_3", None), 1.0),
                    _safe_float(x.get("trustjudge_B_ntr_4", None), 1.0),
                    _safe_float(x.get("trustjudge_B_ntr_5", None), 1.0),
                ),
            )
            for i, row in enumerate(trustjudge_B_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"ntr_3={_fmt_nullable_metric(row.get('trustjudge_B_ntr_3', None))} "
                    f"ntr_4={_fmt_nullable_metric(row.get('trustjudge_B_ntr_4', None))} "
                    f"ntr_5={_fmt_nullable_metric(row.get('trustjudge_B_ntr_5', None))}"
                )

            print(
                "\n[leaderboard:trustjudge_ntr_AB_avg] "
                "TrustJudge consistency - NTR A/B average (lower is better)"
            )
            trustjudge_ntr_ab_avg_sorted = sorted(
                result["rows"],
                key=lambda x: _safe_float(x.get("trustjudge_ntr_AB_avg", None), 1.0),
            )
            for i, row in enumerate(trustjudge_ntr_ab_avg_sorted, start=1):
                print(
                    f"{i:>2}. {row['model']} | "
                    f"ntr_AB_avg={_fmt_nullable_metric(row.get('trustjudge_ntr_AB_avg', None))} "
                    f"(A_avg={_fmt_nullable_metric(row.get('trustjudge_A_ntr_avg', None))}, "
                    f"B_avg={_fmt_nullable_metric(row.get('trustjudge_B_ntr_avg', None))})"
                )
        finally:
            sys.stdout = real_stdout
            log_path.write_text(tee_buffer.getvalue(), encoding="utf-8")
        return
    raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
