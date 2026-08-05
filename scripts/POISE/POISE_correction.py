from __future__ import annotations

import argparse
import heapq
import json
import logging
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _read_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str, rows: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            count += 1
    return count


def _round_score(score_f: float) -> int:
    return max(1, min(5, math.floor(score_f + 0.5)))


def _trust_score(row: dict) -> int:
    value = row.get("trust_judge_score")
    if isinstance(value, (int, float)):
        return int(value)
    label = row.get("label", {}) or {}
    for key in ("score_pava", "score_1to5", "score_expected"):
        val = label.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 3


def _pair_order(uid: str) -> str:
    uid = _text(uid).strip()
    if uid.endswith("/order_ab"):
        return "order_ab"
    if uid.endswith("/order_ba"):
        return "order_ba"
    return ""


def _pair_nodes(source: str, row: dict) -> Tuple[Optional[str], Optional[str]]:
    if source == "pairA":
        cands = row.get("candidates", []) or []
        if len(cands) < 2:
            return None, None
        return (
            _text((cands[0] or {}).get("video_path")).strip() or None,
            _text((cands[1] or {}).get("video_path")).strip() or None,
        )

    provenance = row.get("provenance", {}) or {}
    source_uids = provenance.get("source_uids", []) or []
    if len(source_uids) >= 2:
        return (
            _text(source_uids[0]).strip() or None,
            _text(source_uids[1]).strip() or None,
        )
    return None, None


def _build_pair_output_row(source: str, row: dict) -> dict:
    meta = row.get("dag_build_meta", {}) or {}
    canonical_after = _text(meta.get("canonical_label_after")).strip() or _text(row.get("canonical_label")).strip()
    winner_after = _text(meta.get("label_for_order_after")).strip() or _text(row.get("aggregated_label_for_order")).strip()

    out = dict(row)
    out["label"] = {
        "winner": winner_after,
        "canonical_label": canonical_after,
        "canonical_label_before": _text(meta.get("canonical_label_before")).strip() or _text(row.get("canonical_label")).strip(),
    }
    out["model_output"] = _text(row.get("trust_judge_cot")).strip()
    out["dag_meta"] = {
        "source": source,
        "group_key": _text(meta.get("group_key")).strip(),
        "in_cycle_group": bool(meta.get("group_has_cycle", False)),
        "relation_status": _text(meta.get("relation_status")).strip(),
        "was_changed": bool(meta.get("changed", False)),
        "was_removed": bool(meta.get("removed", False)),
        "keep_ab": bool(meta.get("keep_ab", False)),
        "keep_ba": bool(meta.get("keep_ba", False)),
        "remove_ab": bool(meta.get("remove_ab", False)),
        "remove_ba": bool(meta.get("remove_ba", False)),
    }
    return out


def _should_export_pair_row(row: dict) -> Tuple[bool, str]:
    meta = row.get("dag_build_meta", {}) or {}
    removed = bool(meta.get("removed", False))
    canonical_before = _text(row.get("canonical_label")).strip().upper()

    if not removed:
        return True, "dag_kept"
    if canonical_before == "C":
        return True, "readded_original_tie"
    return False, "removed_non_tie"


def export_dag_pairs(
    source: str,
    rows: List[dict],
    output_dir: str,
    split: str,
) -> dict:
    logger.info("=" * 60)
    logger.info(
        "Phase 1: export downstream %s_pava (preserve original C labels; keep PAVA constraints in memory only)",
        source,
    )
    logger.info("=" * 60)

    pair_ids_all: Set[str] = set()
    constraint_pair_ids_kept: Set[str] = set()
    constraint_pair_ids_removed: Set[str] = set()
    cycle_related_pair_ids: Set[str] = set()
    readded_tie_pair_ids: Set[str] = set()
    output_pair_ids: Set[str] = set()
    output_rows: List[dict] = []

    for row in rows:
        pair_id = _text(row.get("pair_id")).strip()
        meta = row.get("dag_build_meta", {}) or {}
        removed = bool(meta.get("removed", False))
        in_cycle = bool(meta.get("group_has_cycle", False))
        if pair_id:
            pair_ids_all.add(pair_id)
            if in_cycle:
                cycle_related_pair_ids.add(pair_id)
            if removed:
                constraint_pair_ids_removed.add(pair_id)
            else:
                constraint_pair_ids_kept.add(pair_id)

        keep_for_output, keep_reason = _should_export_pair_row(row)
        if not keep_for_output:
            continue
        if pair_id:
            output_pair_ids.add(pair_id)
            if keep_reason == "readded_original_tie":
                readded_tie_pair_ids.add(pair_id)
        output_rows.append(_build_pair_output_row(source, row))

    output_subdir = f"{source}_pava"
    out_path = os.path.join(output_dir, output_subdir, f"{split}.jsonl")
    written = _write_jsonl(out_path, output_rows)

    stats = {
        "source": source,
        "output_subdir": output_subdir,
        "input_rows": len(rows),
        "output_rows": written,
        "total_pair_ids": len(pair_ids_all),
        "constraint_kept_pair_ids": len(constraint_pair_ids_kept),
        "constraint_removed_pair_ids": len(constraint_pair_ids_removed),
        "cycle_related_pair_ids": len(cycle_related_pair_ids),
        "readded_tie_pair_ids": len(readded_tie_pair_ids),
        "output_pair_ids": len(output_pair_ids),
        "output_path": out_path,
    }

    logger.info(
        "  %s: input_rows=%s output_rows=%s constraint_kept=%s constraint_removed=%s readded_ties=%s output_pairs=%s cycle_related=%s",
        output_subdir,
        stats["input_rows"],
        stats["output_rows"],
        stats["constraint_kept_pair_ids"],
        stats["constraint_removed_pair_ids"],
        stats["readded_tie_pair_ids"],
        stats["output_pair_ids"],
        stats["cycle_related_pair_ids"],
    )
    logger.info("  -> %s", out_path)
    return stats


def build_group_constraints(source: str, rows: List[dict]) -> Tuple[Dict[str, dict], dict]:
    """
    Read only ``order_ab`` rows and build the group partial order from the DAG
    after-label.
    """
    groups: Dict[str, dict] = {}
    stats = {
        "rows_total": len(rows),
        "rows_order_ab": 0,
        "rows_removed": 0,
        "rows_invalid": 0,
        "rows_kept_for_constraints": 0,
        "groups": 0,
        "edges": 0,
        "nodes": 0,
    }

    for row in rows:
        if _pair_order(row.get("uid")) != "order_ab":
            continue
        stats["rows_order_ab"] += 1

        meta = row.get("dag_build_meta", {}) or {}
        if bool(meta.get("removed", False)):
            stats["rows_removed"] += 1
            continue

        canonical_after = _text(meta.get("canonical_label_after")).strip()
        if canonical_after not in {"A", "B"}:
            stats["rows_invalid"] += 1
            continue

        node_a, node_b = _pair_nodes(source, row)
        group_key = _text(meta.get("group_key")).strip()
        if not node_a or not node_b or not group_key:
            stats["rows_invalid"] += 1
            continue

        if group_key not in groups:
            groups[group_key] = {
                "source": source,
                "group_key": group_key,
                "edges": [],
                "nodes": set(),
                "group_has_cycle": bool(meta.get("group_has_cycle", False)),
            }

        if canonical_after == "A":
            better, worse = node_a, node_b
        else:
            better, worse = node_b, node_a

        groups[group_key]["edges"].append(
            {
                "better": better,
                "worse": worse,
                "pair_id": _text(row.get("pair_id")).strip(),
            }
        )
        groups[group_key]["nodes"].add(node_a)
        groups[group_key]["nodes"].add(node_b)
        stats["rows_kept_for_constraints"] += 1

    stats["groups"] = len(groups)
    stats["edges"] = sum(len(g["edges"]) for g in groups.values())
    stats["nodes"] = sum(len(g["nodes"]) for g in groups.values())
    return groups, stats


def load_scoreA(score_path: str) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    rows = _read_jsonl(score_path)
    node_to_info: Dict[str, dict] = {}
    uid_to_row: Dict[str, dict] = {}
    for row in rows:
        uid = _text(row.get("uid")).strip()
        video_path = _text((row.get("input", {}) or {}).get("video_path")).strip()
        if not uid or not video_path:
            continue
        uid_to_row[uid] = row
        node_to_info[video_path] = {
            "uid": uid,
            "node_key": video_path,
            "row": row,
            "score_original": _trust_score(row),
            "model_output": _text(row.get("trust_judge_cot")).strip(),
            "group_hint": "|".join(
                [
                    _text((row.get("provenance", {}) or {}).get("subset")).strip(),
                    _text((row.get("input", {}) or {}).get("action_text")).strip(),
                    _text((row.get("provenance", {}) or {}).get("a_group_name")).strip(),
                ]
            ),
        }
    logger.info("  scoreA: %s rows, %s usable video nodes", len(rows), len(node_to_info))
    return node_to_info, uid_to_row


def load_scoreB(score_path: str) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    rows = _read_jsonl(score_path)
    node_to_info: Dict[str, dict] = {}
    uid_to_row: Dict[str, dict] = {}
    for row in rows:
        uid = _text(row.get("uid")).strip()
        provenance = row.get("provenance", {}) or {}
        source_uid = _text(provenance.get("source_uid")).strip()
        if not uid or not source_uid:
            continue
        uid_to_row[uid] = row
        node_to_info[source_uid] = {
            "uid": uid,
            "node_key": source_uid,
            "row": row,
            "score_original": _trust_score(row),
            "model_output": _text(row.get("trust_judge_cot")).strip(),
            "group_hint": "|".join(
                [
                    _text(provenance.get("subset")).strip(),
                    _text(provenance.get("b_group_name") or provenance.get("pairb_video_group_name")).strip(),
                ]
            ),
        }
    logger.info("  scoreB: %s rows, %s usable source_uid nodes", len(rows), len(node_to_info))
    return node_to_info, uid_to_row


def topological_sort_with_score_hint(
    nodes: Dict[str, int],
    adj: Dict[str, Set[str]],
) -> List[str]:
    all_nodes = set(nodes.keys())
    rev_adj: Dict[str, Set[str]] = defaultdict(set)
    in_degree: Dict[str, int] = defaultdict(int)

    for better, worse_set in adj.items():
        for worse in worse_set:
            rev_adj[worse].add(better)
            in_degree[better] += 1

    for node in all_nodes:
        in_degree.setdefault(node, 0)

    queue: List[Tuple[int, str]] = []
    for node in all_nodes:
        if in_degree[node] == 0:
            heapq.heappush(queue, (nodes.get(node, 0), node))

    ordered: List[str] = []
    while queue:
        _, node = heapq.heappop(queue)
        ordered.append(node)
        for nxt in rev_adj.get(node, set()):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(queue, (nodes.get(nxt, 0), nxt))

    remaining = all_nodes - set(ordered)
    ordered.extend(sorted(remaining, key=lambda node: nodes.get(node, 0)))
    return ordered


def pava_isotonic_regression(
    ordered_nodes: List[str],
    original_scores: Dict[str, int],
    score_min: int = 1,
    score_max: int = 5,
) -> Dict[str, float]:
    if not ordered_nodes:
        return {}

    blocks: List[List[Any]] = []
    for idx, node in enumerate(ordered_nodes):
        val = float(original_scores.get(node, 3))
        blocks.append([val, 1.0, [idx]])

    merged = [blocks[0]]
    for idx in range(1, len(blocks)):
        merged.append(blocks[idx])
        while len(merged) >= 2:
            prev_val = merged[-2][0] / merged[-2][1]
            last_val = merged[-1][0] / merged[-1][1]
            if prev_val > last_val:
                merged[-2][0] += merged[-1][0]
                merged[-2][1] += merged[-1][1]
                merged[-2][2] += merged[-1][2]
                merged.pop()
            else:
                break

    result: Dict[str, float] = {}
    for block in merged:
        val = block[0] / block[1]
        val = max(score_min, min(score_max, val))
        for idx in block[2]:
            result[ordered_nodes[idx]] = val
    return result


def run_pava_for_source(
    source: str,
    groups: Dict[str, dict],
    score_info: Dict[str, dict],
) -> Tuple[Dict[str, dict], dict]:
    logger.info("[PAVA] source=%s groups=%s", source, len(groups))
    results: Dict[str, dict] = {}
    stats = {
        "groups_total": len(groups),
        "groups_used": 0,
        "nodes_seen": 0,
        "nodes_modified": 0,
        "nodes_missing_score": 0,
        "groups_with_cycle": 0,
        "duplicate_node_assignments": 0,
    }

    for group_key, group in groups.items():
        if group.get("group_has_cycle"):
            stats["groups_with_cycle"] += 1

        adj: Dict[str, Set[str]] = defaultdict(set)
        nodes_in_group: Set[str] = set()
        missing_nodes = 0

        for edge in group["edges"]:
            better = edge["better"]
            worse = edge["worse"]
            if better not in score_info or worse not in score_info:
                if better not in score_info:
                    missing_nodes += 1
                if worse not in score_info:
                    missing_nodes += 1
                continue
            adj[better].add(worse)
            nodes_in_group.add(better)
            nodes_in_group.add(worse)

        if not nodes_in_group:
            stats["nodes_missing_score"] += missing_nodes
            continue

        node_scores = {
            node: int(score_info[node]["score_original"])
            for node in nodes_in_group
        }
        ordered_nodes = topological_sort_with_score_hint(node_scores, adj)
        ordered_nodes = [node for node in ordered_nodes if node in node_scores]

        if not ordered_nodes:
            stats["nodes_missing_score"] += missing_nodes
            continue

        pava_float = pava_isotonic_regression(ordered_nodes, node_scores)
        stats["groups_used"] += 1
        stats["nodes_seen"] += len(ordered_nodes)
        stats["nodes_missing_score"] += missing_nodes

        for node in ordered_nodes:
            original = node_scores[node]
            corrected = _round_score(pava_float[node])
            was_modified = corrected != original
            if was_modified:
                stats["nodes_modified"] += 1

            payload = {
                "source_constraint": source,
                "group_key": group_key,
                "score_original": original,
                "score_pava": corrected,
                "score_pava_float": round(pava_float[node], 4),
                "delta": corrected - original,
                "was_modified": was_modified,
                "participates_in_pava": True,
                "group_has_cycle": bool(group.get("group_has_cycle", False)),
            }

            if node in results:
                stats["duplicate_node_assignments"] += 1
                old = results[node]
                if (
                    old["score_pava"] == payload["score_pava"]
                    and old["score_original"] == payload["score_original"]
                ):
                    continue
                logger.warning(
                    "node %s appears in multiple %s groups; keeping the first assignment: old=%s new=%s",
                    node,
                    source,
                    old,
                    payload,
                )
                continue

            results[node] = payload

    return results, stats


def export_score_pava(
    source_name: str,
    uid_to_row: Dict[str, dict],
    score_info: Dict[str, dict],
    node_key_fn,
    pava_results: Dict[str, dict],
    output_dir: str,
    split: str,
) -> dict:
    out_dir = os.path.join(output_dir, source_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{split}.jsonl")

    total = 0
    modified = 0
    not_in_pava = 0
    isolated = 0
    pair_ineligible = 0

    rows_out: List[dict] = []
    for uid, original in uid_to_row.items():
        row = dict(original)
        node_key = node_key_fn(original)
        info = score_info.get(node_key)
        provenance = row.get("provenance", {}) or {}
        original_score = int(info["score_original"]) if info else _trust_score(row)
        pava = pava_results.get(node_key)

        row["model_output"] = _text(row.get("trust_judge_cot")).strip()
        row["trust_judge_score_original"] = original_score
        row["trust_judge_score"] = int(pava["score_pava"]) if pava else original_score

        label = dict(row.get("label", {}) or {})
        if "score_1to5" in label:
            label["score_1to5_before_pava"] = label.get("score_1to5")
        label["score_original"] = original_score
        label["score_pava"] = int(pava["score_pava"]) if pava else original_score
        label["score_1to5"] = int(pava["score_pava"]) if pava else original_score
        row["label"] = label

        excluded_reason = ""
        participates_in_pava = False
        was_modified = False
        delta = 0
        score_pava_float = float(original_score)
        group_key = ""
        source_constraint = "pairA" if source_name == "scoreA_pava" else "pairB"
        group_has_cycle = False

        if pava:
            participates_in_pava = True
            was_modified = bool(pava["was_modified"])
            delta = int(pava["delta"])
            score_pava_float = float(pava["score_pava_float"])
            group_key = _text(pava["group_key"]).strip()
            source_constraint = _text(pava["source_constraint"]).strip() or source_constraint
            group_has_cycle = bool(pava.get("group_has_cycle", False))
            if was_modified:
                modified += 1
        else:
            not_in_pava += 1
            if bool(provenance.get("is_isolated", False)):
                excluded_reason = "is_isolated"
                isolated += 1
            elif not bool(provenance.get("pair_eligible", False)):
                excluded_reason = "pair_ineligible"
                pair_ineligible += 1
            else:
                excluded_reason = "not_in_dag_constraints"

        row["pava_meta"] = {
            "method": "pava_isotonic_regression",
            "source_constraint": source_constraint,
            "group_key": group_key,
            "participates_in_pava": participates_in_pava,
            "group_has_cycle": group_has_cycle,
            "was_modified": was_modified,
            "delta": delta,
            "score_pava_float": round(score_pava_float, 4),
            "excluded_reason": excluded_reason,
        }
        row["can_be_sft"] = not was_modified
        rows_out.append(row)
        total += 1

    written = _write_jsonl(out_path, rows_out)
    logger.info(
        "  %s: total=%s modified=%s not_in_pava=%s isolated=%s pair_ineligible=%s -> %s",
        source_name,
        total,
        modified,
        not_in_pava,
        isolated,
        pair_ineligible,
        out_path,
    )
    return {
        "source": source_name,
        "total_records": total,
        "modified_records": modified,
        "not_in_pava": not_in_pava,
        "isolated": isolated,
        "pair_ineligible": pair_ineligible,
        "output_path": out_path,
        "written": written,
    }


def export_combined_processed_parquet(output_dir: str, split: str) -> dict:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception:
        logger.warning("pyarrow is unavailable; skipping parquet export")
        return {"skipped": True, "reason": "pyarrow_unavailable"}

    source_map = {
        "pairA_pava": "pairA",
        "pairB_pava": "pairB",
        "scoreA_pava": "scoreA",
        "scoreB_pava": "scoreB",
    }
    rows: List[dict] = []
    per_source_counts: Dict[str, int] = {}

    for subdir, data_source in source_map.items():
        path = os.path.join(output_dir, subdir, f"{split}.jsonl")
        count = 0
        if not os.path.exists(path):
            per_source_counts[subdir] = 0
            continue
        for row in _read_jsonl(path):
            item = dict(row)
            item.setdefault("data_source", data_source)
            item["processed_source"] = subdir
            rows.append(item)
            count += 1
        per_source_counts[subdir] = count

    out_dir = os.path.join(output_dir, "rl_parquet")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{split}.parquet")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path, compression="snappy")

    logger.info("  parquet -> %s (rows=%s)", out_path, len(rows))
    return {
        "skipped": False,
        "parquet_path": out_path,
        "total_records": len(rows),
        "per_source_counts": per_source_counts,
    }


def generate_report(
    *,
    split: str,
    pair_stats: Dict[str, dict],
    constraint_stats: Dict[str, dict],
    pava_stats: Dict[str, dict],
    score_export_stats: Dict[str, dict],
    parquet_stats: dict,
    log_dir: str,
    elapsed_seconds: float,
) -> Tuple[str, str]:
    os.makedirs(log_dir, exist_ok=True)

    lines: List[str] = []

    def L(text: str = "") -> None:
        lines.append(text)

    L("=" * 72)
    L(f"PAVA Report (split={split})")
    L(f"generated_at={time.strftime('%Y-%m-%d %H:%M:%S')}")
    L(f"elapsed_seconds={elapsed_seconds:.2f}")
    L("=" * 72)
    L()
    L("[1] Pair export (DAG-clean constraints stay in memory)")
    for source in ("pairA", "pairB"):
        stat = pair_stats.get(source, {})
        output_name = stat.get("output_subdir", source)
        L(
            f"  {output_name}: input_rows={stat.get('input_rows', 0)} "
            f"output_rows={stat.get('output_rows', 0)} "
            f"pairs_total={stat.get('total_pair_ids', 0)} "
            f"constraint_kept={stat.get('constraint_kept_pair_ids', 0)} "
            f"constraint_removed={stat.get('constraint_removed_pair_ids', 0)} "
            f"readded_ties={stat.get('readded_tie_pair_ids', 0)} "
            f"output_pairs={stat.get('output_pair_ids', 0)} "
            f"cycle_related={stat.get('cycle_related_pair_ids', 0)}"
        )
    L()
    L("[2] Constraint groups")
    for source in ("pairA", "pairB"):
        stat = constraint_stats.get(source, {})
        L(
            f"  {source}: groups={stat.get('groups', 0)} edges={stat.get('edges', 0)} "
            f"nodes={stat.get('nodes', 0)} order_ab_rows={stat.get('rows_order_ab', 0)} "
            f"kept_for_constraints={stat.get('rows_kept_for_constraints', 0)}"
        )
    L()
    L("[3] PAVA")
    for source in ("pairA", "pairB"):
        stat = pava_stats.get(source, {})
        nodes_seen = stat.get("nodes_seen", 0)
        nodes_modified = stat.get("nodes_modified", 0)
        ratio = 100.0 * nodes_modified / max(1, nodes_seen)
        L(
            f"  {source}: groups_used={stat.get('groups_used', 0)} "
            f"nodes_seen={nodes_seen} nodes_modified={nodes_modified} "
            f"ratio={ratio:.1f}% missing_score_refs={stat.get('nodes_missing_score', 0)} "
            f"cycle_groups={stat.get('groups_with_cycle', 0)}"
        )
    L()
    L("[4] Score export")
    for source in ("scoreA_pava", "scoreB_pava"):
        stat = score_export_stats.get(source, {})
        L(
            f"  {source}: total={stat.get('total_records', 0)} "
            f"modified={stat.get('modified_records', 0)} "
            f"not_in_pava={stat.get('not_in_pava', 0)} "
            f"isolated={stat.get('isolated', 0)} "
            f"pair_ineligible={stat.get('pair_ineligible', 0)}"
        )
    L()
    L("[5] Parquet")
    if parquet_stats.get("skipped"):
        L(f"  skipped: {parquet_stats.get('reason')}")
    else:
        L(
            f"  path={parquet_stats.get('parquet_path', '')} "
            f"rows={parquet_stats.get('total_records', 0)}"
        )

    txt_path = os.path.join(log_dir, f"{split}.pava_report.txt")
    json_path = os.path.join(log_dir, f"{split}.pava_report.json")
    report_text = "\n".join(lines) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    report_json = {
        "split": split,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "pair_export": pair_stats,
        "constraint_stats": constraint_stats,
        "pava_stats": pava_stats,
        "score_export_stats": score_export_stats,
        "parquet_stats": parquet_stats,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    logger.info("\n%s", report_text)
    logger.info("report txt -> %s", txt_path)
    logger.info("report json -> %s", json_path)
    return txt_path, json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use DAG-clean pair constraints in-memory to run PAVA, and export downstream pair/score outputs.",
    )
    parser.add_argument("--paira-dag-rows", required=True)
    parser.add_argument("--pairb-dag-rows", required=True)
    parser.add_argument("--scorea", required=True)
    parser.add_argument("--scoreb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--export-parquet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()

    logger.info("[load] pairA dag rows -> %s", args.paira_dag_rows)
    pairA_rows = _read_jsonl(args.paira_dag_rows)
    logger.info("[load] pairB dag rows -> %s", args.pairb_dag_rows)
    pairB_rows = _read_jsonl(args.pairb_dag_rows)
    logger.info("[load] scoreA -> %s", args.scorea)
    scoreA_info, scoreA_uid_to_row = load_scoreA(args.scorea)
    logger.info("[load] scoreB -> %s", args.scoreb)
    scoreB_info, scoreB_uid_to_row = load_scoreB(args.scoreb)

    pair_stats = {
        "pairA": export_dag_pairs("pairA", pairA_rows, args.output_dir, args.split),
        "pairB": export_dag_pairs("pairB", pairB_rows, args.output_dir, args.split),
    }

    pairA_groups, pairA_constraint_stats = build_group_constraints("pairA", pairA_rows)
    pairB_groups, pairB_constraint_stats = build_group_constraints("pairB", pairB_rows)
    constraint_stats = {
        "pairA": pairA_constraint_stats,
        "pairB": pairB_constraint_stats,
    }

    logger.info("=" * 60)
    logger.info("Phase 2: apply PAVA score corrections")
    logger.info("=" * 60)
    pava_A_results, pava_A_stats = run_pava_for_source("pairA", pairA_groups, scoreA_info)
    pava_B_results, pava_B_stats = run_pava_for_source("pairB", pairB_groups, scoreB_info)
    pava_stats = {
        "pairA": pava_A_stats,
        "pairB": pava_B_stats,
    }

    score_export_stats = {
        "scoreA_pava": export_score_pava(
            "scoreA_pava",
            scoreA_uid_to_row,
            scoreA_info,
            lambda row: _text((row.get("input", {}) or {}).get("video_path")).strip(),
            pava_A_results,
            args.output_dir,
            args.split,
        ),
        "scoreB_pava": export_score_pava(
            "scoreB_pava",
            scoreB_uid_to_row,
            scoreB_info,
            lambda row: _text((row.get("provenance", {}) or {}).get("source_uid")).strip(),
            pava_B_results,
            args.output_dir,
            args.split,
        ),
    }

    if args.export_parquet:
        logger.info("=" * 60)
        logger.info("Phase 3: export parquet")
        logger.info("=" * 60)
        parquet_stats = export_combined_processed_parquet(args.output_dir, args.split)
    else:
        parquet_stats = {"skipped": True, "reason": "disabled"}

    elapsed = time.time() - t_start
    report_txt, report_json = generate_report(
        split=args.split,
        pair_stats=pair_stats,
        constraint_stats=constraint_stats,
        pava_stats=pava_stats,
        score_export_stats=score_export_stats,
        parquet_stats=parquet_stats,
        log_dir=args.log_dir,
        elapsed_seconds=elapsed,
    )

    logger.info("")
    logger.info("Output directory: %s", args.output_dir)
    logger.info("  pairA_pava/%s.jsonl  (original C labels kept; removed non-C edges are not exported)", args.split)
    logger.info("  pairB_pava/%s.jsonl  (original C labels kept; removed non-C edges are not exported)", args.split)
    logger.info("  scoreA_pava/%s.jsonl", args.split)
    logger.info("  scoreB_pava/%s.jsonl", args.split)
    logger.info("  report txt: %s", report_txt)
    logger.info("  report json: %s", report_json)
    logger.info("Completed.")


if __name__ == "__main__":
    main()
