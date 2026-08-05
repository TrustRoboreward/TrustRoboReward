from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import pulp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


RawEdge = Tuple[str, str, str, float]
FIXED_EXPORT_MODE = "partial_order"


def _safe_text(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def _source_from_pair_id(pair_id: str) -> str:
    pair_id = _safe_text(pair_id).strip()
    if pair_id.startswith("pairA/"):
        return "pairA"
    if pair_id.startswith("pairB/"):
        return "pairB"
    return ""


def _parse_sources(sources: str) -> List[str]:
    items = [
        part.strip()
        for part in re.split(r"[,\s]+", _safe_text(sources).strip())
        if part.strip()
    ]
    if not items:
        return ["pairA", "pairB"]

    normalized = []
    seen = set()
    for item in items:
        if item not in {"pairA", "pairB"}:
            raise ValueError(f"未知 source: {item!r}，只支持 pairA / pairB")
        if item not in seen:
            normalized.append(item)
            seen.add(item)
    return normalized


def _load_jsonl(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} JSON 解析失败: {exc}") from exc


@dataclass
class Edge:
    src: str
    dst: str
    confidence: float

    def key(self) -> Tuple[str, str]:
        return (self.src, self.dst)


@dataclass
class MFASResult:
    kept_edges: List[Edge]
    removed_edges: List[Edge]
    total_confidence_kept: float
    total_confidence_removed: float
    num_removed: int
    is_optimal: bool


def _build_nx_digraph(edges: List[Edge]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for edge in edges:
        graph.add_edge(edge.src, edge.dst, confidence=edge.confidence, edge_obj=edge)
    return graph


def _decompose_sccs(graph: nx.DiGraph) -> List[Set[str]]:
    return [scc for scc in nx.strongly_connected_components(graph) if len(scc) >= 2]


def _find_violated_cycles(
    graph: nx.DiGraph,
    x_values: Dict[Tuple[str, str], float],
    max_cycles: int = 50,
) -> List[List[str]]:
    retained = nx.DiGraph()
    for u, v in graph.edges():
        if x_values.get((u, v), 0.0) > 0.5:
            retained.add_edge(u, v)

    cycles: List[List[str]] = []
    try:
        for cycle in nx.simple_cycles(retained):
            if len(cycle) >= 2:
                cycles.append(cycle)
                if len(cycles) >= max_cycles:
                    break
    except nx.NetworkXError:
        pass
    return cycles


def _ilp_phase(
    edge_map: Dict[Tuple[str, str], Edge],
    objective: str,
    confidence_lower_bound: Optional[float],
    time_limit: int,
    verbose: bool,
    phase_name: str,
) -> Tuple[List[Edge], List[Edge], float, bool]:
    graph = nx.DiGraph()
    for (src, dst), edge in edge_map.items():
        graph.add_edge(src, dst, confidence=edge.confidence)

    problem = pulp.LpProblem(f"MFAS_{phase_name}", pulp.LpMaximize)
    x = {
        key: pulp.LpVariable(f"x_{key[0]}_{key[1]}", cat="Binary")
        for key in edge_map
    }

    if objective == "max_confidence":
        problem += pulp.lpSum(edge_map[key].confidence * x[key] for key in edge_map)
    else:
        problem += pulp.lpSum(x[key] for key in edge_map)

    if confidence_lower_bound is not None:
        problem += (
            pulp.lpSum(edge_map[key].confidence * x[key] for key in edge_map)
            >= confidence_lower_bound - 1e-9,
            "confidence_floor",
        )

    solver = pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=1 if verbose else 0)

    max_iterations = 200
    for iteration in range(max_iterations):
        problem.solve(solver)

        status = pulp.LpStatus[problem.status]
        if status not in ("Optimal", "Not Solved"):
            logger.warning("%s iter %s: status = %s", phase_name, iteration, status)
            break

        x_values = {key: pulp.value(x[key]) or 0.0 for key in edge_map}
        violated_cycles = _find_violated_cycles(graph, x_values)

        if not violated_cycles:
            logger.debug(
                "%s 收敛: %s 轮, obj = %.6f",
                phase_name,
                iteration + 1,
                pulp.value(problem.objective) or 0.0,
            )
            break

        for cycle in violated_cycles:
            cycle_edges = []
            for index in range(len(cycle)):
                src = cycle[index]
                dst = cycle[(index + 1) % len(cycle)]
                if (src, dst) in x:
                    cycle_edges.append(x[(src, dst)])
            if cycle_edges:
                import hashlib as _hashlib

                cycle_hash = _hashlib.md5("_".join(cycle).encode()).hexdigest()[:12]
                problem += (
                    pulp.lpSum(cycle_edges) <= len(cycle_edges) - 1,
                    f"cyc_{phase_name}_{iteration}_{cycle_hash}_L{len(cycle)}",
                )

        logger.debug("%s iter %s: +%s 环约束", phase_name, iteration, len(violated_cycles))
    else:
        logger.warning("%s: 达到最大迭代 %s", phase_name, max_iterations)

    is_optimal = pulp.LpStatus[problem.status] == "Optimal"
    obj_value = pulp.value(problem.objective) or 0.0
    x_final = {key: pulp.value(x[key]) or 0.0 for key in edge_map}

    kept = [edge_map[key] for key, value in x_final.items() if value > 0.5]
    removed = [edge_map[key] for key, value in x_final.items() if value <= 0.5]
    return kept, removed, obj_value, is_optimal


def _solve_scc_ilp(
    edges_in_scc: List[Edge],
    time_limit: int = 300,
    verbose: bool = False,
) -> Tuple[List[Edge], List[Edge], bool]:
    edge_map = {edge.key(): edge for edge in edges_in_scc}

    kept1, removed1, _, is_opt1 = _ilp_phase(
        edge_map=edge_map,
        objective="max_confidence",
        confidence_lower_bound=None,
        time_limit=time_limit,
        verbose=verbose,
        phase_name="P1",
    )

    if not is_opt1:
        logger.warning("Phase 1 未达最优，跳过 Phase 2")
        return kept1, removed1, False

    opt_confidence = sum(edge.confidence for edge in kept1)
    logger.debug("Phase 1 最优保留 confidence = %.6f", opt_confidence)

    kept2, removed2, _, is_opt2 = _ilp_phase(
        edge_map=edge_map,
        objective="max_edges",
        confidence_lower_bound=opt_confidence,
        time_limit=time_limit,
        verbose=verbose,
        phase_name="P2",
    )
    return kept2, removed2, is_opt2


def solve_mfas(
    edges: List[Edge],
    time_limit: int = 300,
    verbose: bool = False,
) -> MFASResult:
    if not edges:
        return MFASResult([], [], 0.0, 0.0, 0, True)

    graph = _build_nx_digraph(edges)
    if nx.is_directed_acyclic_graph(graph):
        total = sum(edge.confidence for edge in edges)
        return MFASResult(list(edges), [], total, 0.0, 0, True)

    sccs = _decompose_sccs(graph)
    logger.debug("图: %s 节点, %s 边", graph.number_of_nodes(), graph.number_of_edges())
    logger.debug("非平凡 SCC: %s 个, 大小: %s", len(sccs), sorted([len(s) for s in sccs], reverse=True))

    node_to_scc: Dict[str, int] = {}
    for idx, scc in enumerate(sccs):
        for node in scc:
            node_to_scc[node] = idx

    edges_by_scc: Dict[int, List[Edge]] = {idx: [] for idx in range(len(sccs))}
    safe_edges: List[Edge] = []
    for edge in edges:
        src_scc = node_to_scc.get(edge.src, -1)
        dst_scc = node_to_scc.get(edge.dst, -1)
        if src_scc == dst_scc and src_scc >= 0:
            edges_by_scc[src_scc].append(edge)
        else:
            safe_edges.append(edge)

    all_kept = list(safe_edges)
    all_removed: List[Edge] = []
    global_optimal = True

    for idx, scc in enumerate(sccs):
        scc_edges = edges_by_scc[idx]
        if not scc_edges:
            continue
        logger.debug("求解 SCC #%s: %s 节点, %s 边", idx, len(scc), len(scc_edges))
        kept, removed, is_optimal = _solve_scc_ilp(
            edges_in_scc=scc_edges,
            time_limit=time_limit,
            verbose=verbose,
        )
        all_kept.extend(kept)
        all_removed.extend(removed)
        if not is_optimal:
            global_optimal = False

    total_kept = sum(edge.confidence for edge in all_kept)
    total_removed = sum(edge.confidence for edge in all_removed)
    return MFASResult(
        kept_edges=all_kept,
        removed_edges=all_removed,
        total_confidence_kept=total_kept,
        total_confidence_removed=total_removed,
        num_removed=len(all_removed),
        is_optimal=global_optimal,
    )


def solve_from_tuples(
    edge_tuples: List[Tuple[str, str, float]],
    time_limit: int = 300,
    verbose: bool = False,
) -> MFASResult:
    edges = [Edge(src, dst, confidence) for src, dst, confidence in edge_tuples]
    return solve_mfas(edges=edges, time_limit=time_limit, verbose=verbose)


def _format_edge_details(
    edges: List[Edge],
    edge_to_pids: Dict[Tuple[str, str], List[str]],
) -> List[dict]:
    details = []
    for e in edges:
        pair_ids = list(edge_to_pids.get((e.src, e.dst), []))
        details.append(
            {
                "better": e.src,
                "worse": e.dst,
                "pair_ids": pair_ids,
                "support_count": len(pair_ids),
                "weight": e.confidence,
            }
        )
    return details


def _select_preferred_rows(
    aggregated_jsonl: str,
    expected_source: str,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], dict]:
    selected: Dict[str, dict] = {}
    all_rows_by_pair: Dict[str, List[dict]] = defaultdict(list)
    stats = {
        "total_rows": 0,
        "rows_wrong_source": 0,
        "rows_missing_pair_id": 0,
        "selected_pairs": 0,
        "fallback_non_ab_pairs": 0,
    }

    for row in _load_jsonl(aggregated_jsonl):
        stats["total_rows"] += 1

        pid = _safe_text(row.get("pair_id")).strip()
        if not pid:
            stats["rows_missing_pair_id"] += 1
            continue

        source = _source_from_pair_id(pid)
        if source and source != expected_source:
            stats["rows_wrong_source"] += 1
            continue

        all_rows_by_pair[pid].append(row)
        uid = _safe_text(row.get("uid")).strip()
        prev = selected.get(pid)
        prefer_current = uid.endswith("/order_ab")
        prefer_prev = _safe_text(prev.get("uid") if prev else "").endswith("/order_ab")

        if prev is None or (prefer_current and not prefer_prev):
            selected[pid] = row

    stats["selected_pairs"] = len(selected)
    stats["fallback_non_ab_pairs"] = sum(
        1 for row in selected.values() if not _safe_text(row.get("uid")).endswith("/order_ab")
    )
    return selected, dict(all_rows_by_pair), stats


def _normalized_nodes_from_aggregated_row(row: dict, source: str) -> Tuple[str, str]:
    uid = _safe_text(row.get("uid")).strip()
    is_order_ba = uid.endswith("/order_ba")

    if source == "pairA":
        cands = row.get("candidates") or []
        if len(cands) < 2:
            raise ValueError("pairA candidates 数量不足 2")
        first = _safe_text(cands[0].get("video_path")).strip()
        second = _safe_text(cands[1].get("video_path")).strip()
    elif source == "pairB":
        source_uids = (row.get("provenance") or {}).get("source_uids") or []
        if len(source_uids) < 2:
            raise ValueError("pairB provenance.source_uids 数量不足 2")
        first = _safe_text(source_uids[0]).strip()
        second = _safe_text(source_uids[1]).strip()
    else:
        raise ValueError(f"未知 source: {source}")

    if not first or not second:
        raise ValueError("节点键为空")

    if is_order_ba:
        return second, first
    return first, second


def _group_key_from_aggregated_row(row: dict, source: str) -> str:
    prov = row.get("provenance") or {}
    inp = row.get("input") or {}
    subset = _safe_text(prov.get("subset")).strip()

    if source == "pairA":
        action_text = _safe_text(inp.get("action_text")).strip()
        group_name = _safe_text(prov.get("a_group_name")).strip()
        if subset and action_text and group_name:
            return f"{subset}|{action_text}|{group_name}"
        fallback = action_text or group_name
    elif source == "pairB":
        group_name = _safe_text(prov.get("pairb_video_group_name")).strip()
        fallback = (
            _safe_text(prov.get("physical_video_path")).strip()
            or _safe_text(inp.get("video_path")).strip()
        )
    else:
        raise ValueError(f"未知 source: {source}")

    core = group_name or fallback
    if subset and core:
        return f"{subset}|{core}"
    if core:
        return core
    if subset:
        return subset
    raise ValueError("缺少可用的分组键")


def load_pairwise_edges_from_aggregated(
    aggregated_jsonl: str,
    source: str,
) -> Tuple[Dict[str, List[RawEdge]], Dict[str, List[str]], dict, Dict[str, dict], Dict[str, List[dict]]]:
    logger.info(f"加载 aggregated JSONL: {aggregated_jsonl}")
    t0 = time.time()
    selected_rows, all_rows_by_pair, select_stats = _select_preferred_rows(aggregated_jsonl, source)
    logger.info(
        "  选行完成: total_rows=%s, selected_pairs=%s, fallback_non_ab=%s, elapsed=%.1fs",
        select_stats["total_rows"],
        select_stats["selected_pairs"],
        select_stats["fallback_non_ab_pairs"],
        time.time() - t0,
    )

    groups: Dict[str, List[RawEdge]] = defaultdict(list)
    c_groups: Dict[str, List[str]] = defaultdict(list)
    pair_meta: Dict[str, dict] = {}
    stats = {
        **select_stats,
        "input_pairs": 0,
        "ab_pairs": 0,
        "canonical_c_pairs": 0,
        "raw_directed_edges": 0,
        "skip_invalid_row": 0,
        "skip_invalid_label": 0,
    }

    for pid, row in selected_rows.items():
        try:
            node_a, node_b = _normalized_nodes_from_aggregated_row(row, source)
            group_key = _group_key_from_aggregated_row(row, source)
        except Exception as exc:
            stats["skip_invalid_row"] += 1
            logger.warning("  跳过无效行 pair_id=%s: %s", pid, exc)
            continue

        canonical = _safe_text(row.get("canonical_label")).strip().upper()
        pair_meta[pid] = {
            "source": source,
            "group_key": group_key,
            "node_a": node_a,
            "node_b": node_b,
            "canonical_label_before": canonical,
            "selected_uid": _safe_text(row.get("uid")).strip(),
        }
        stats["input_pairs"] += 1

        if canonical == "A":
            groups[group_key].append((node_a, node_b, pid, 1.0))
            stats["ab_pairs"] += 1
            stats["raw_directed_edges"] += 1
        elif canonical == "B":
            groups[group_key].append((node_b, node_a, pid, 1.0))
            stats["ab_pairs"] += 1
            stats["raw_directed_edges"] += 1
        elif canonical == "C":
            c_groups[group_key].append(pid)
            stats["canonical_c_pairs"] += 1
        else:
            stats["skip_invalid_label"] += 1
            continue

    logger.info(
        "  [%s][aggregated] input_pairs=%s, canonical_C=%s, raw_directed_edges=%s, "
        "skip_invalid_row=%s, skip_invalid_label=%s",
        source,
        stats["input_pairs"],
        stats["canonical_c_pairs"],
        stats["raw_directed_edges"],
        stats["skip_invalid_row"],
        stats["skip_invalid_label"],
    )
    return dict(groups), {k: sorted(v) for k, v in c_groups.items()}, stats, pair_meta, all_rows_by_pair


@dataclass
class GroupDAGResult:
    group_key: str
    num_nodes: int
    num_edges_original: int
    num_raw_edges: int
    num_pair_ids: int
    has_cycle: bool
    num_edges_removed: int
    removed_pair_ids: List[str]
    kept_edges: List[dict]
    removed_edges: List[dict]
    tie_pair_ids: List[str] = field(default_factory=list)
    mfas_optimal: bool = True


def _deduplicate_edges(
    edges: List[RawEdge],
) -> Tuple[List[Edge], Dict[Tuple[str, str], List[str]]]:
    edge_agg: Dict[Tuple[str, str], dict] = {}
    for better, worse, pid, conf in edges:
        key = (better, worse)
        if key not in edge_agg:
            edge_agg[key] = {"conf_sum": 0.0, "pair_ids": []}
        edge_agg[key]["conf_sum"] += conf
        edge_agg[key]["pair_ids"].append(pid)

    mfas_edges: List[Edge] = []
    edge_to_pids: Dict[Tuple[str, str], List[str]] = {}
    for (src, dst), agg in edge_agg.items():
        pair_ids = list(agg["pair_ids"])
        mfas_edges.append(Edge(src=src, dst=dst, confidence=agg["conf_sum"]))
        edge_to_pids[(src, dst)] = pair_ids

    return mfas_edges, edge_to_pids


def solve_group(
    group_key: str,
    raw_edges: List[RawEdge],
    nodes_override: Optional[Set[str]] = None,
    time_limit: int = 60,
) -> GroupDAGResult:
    mfas_edges, edge_to_pids = _deduplicate_edges(raw_edges)
    unique_pair_ids = sorted({pid for _, _, pid, _ in raw_edges})

    nodes: Set[str] = set(nodes_override or set())
    for e in mfas_edges:
        nodes.add(e.src)
        nodes.add(e.dst)

    G = nx.DiGraph()
    for e in mfas_edges:
        G.add_edge(e.src, e.dst)
    is_dag = nx.is_directed_acyclic_graph(G)

    if is_dag:
        return GroupDAGResult(
            group_key=group_key,
            num_nodes=len(nodes),
            num_edges_original=len(mfas_edges),
            num_raw_edges=len(raw_edges),
            num_pair_ids=len(unique_pair_ids),
            has_cycle=False,
            num_edges_removed=0,
            removed_pair_ids=[],
            kept_edges=_format_edge_details(mfas_edges, edge_to_pids),
            removed_edges=[],
        )

    result: MFASResult = solve_mfas(mfas_edges, time_limit=time_limit)
    removed_pair_ids = sorted(
        {
            pid
            for e in result.removed_edges
            for pid in edge_to_pids.get((e.src, e.dst), [])
        }
    )

    return GroupDAGResult(
        group_key=group_key,
        num_nodes=len(nodes),
        num_edges_original=len(mfas_edges),
        num_raw_edges=len(raw_edges),
        num_pair_ids=len(unique_pair_ids),
        has_cycle=True,
        num_edges_removed=result.num_removed,
        removed_pair_ids=removed_pair_ids,
        kept_edges=_format_edge_details(result.kept_edges, edge_to_pids),
        removed_edges=_format_edge_details(result.removed_edges, edge_to_pids),
        mfas_optimal=result.is_optimal,
    )


def _serialize_group_results(
    source: str,
    quotient_results: List[GroupDAGResult],
    equivalence_conflict_groups: Set[str],
) -> List[dict]:
    return [
        {
            "source": source,
            "graph_role": "quotient_partial_order",
            "group_key": result.group_key,
            "num_nodes": result.num_nodes,
            "num_components": result.num_nodes,
            "num_edges": result.num_edges_original,
            "num_raw_edges": result.num_raw_edges,
            "num_pair_ids": result.num_pair_ids,
            "has_cycle": result.has_cycle,
            "had_equivalence_conflict": result.group_key in equivalence_conflict_groups,
            "edges_removed": result.num_edges_removed,
            "mfas_optimal": result.mfas_optimal,
            "removed_pair_ids": result.removed_pair_ids,
            "kept_edges": result.kept_edges,
            "removed_edges": result.removed_edges,
        }
        for result in quotient_results
    ]


def _summarize_partial_order_results(
    source: str,
    quotient_results: List[GroupDAGResult],
    load_stats: dict,
    partial_order_stats: Dict[str, object],
    elapsed: float,
    input_mode: str,
    equivalence_conflict_groups: Set[str],
) -> dict:
    total_components = sum(result.num_nodes for result in quotient_results)
    total_edges = sum(result.num_edges_original for result in quotient_results)
    total_raw_edges = sum(result.num_raw_edges for result in quotient_results)
    total_pair_ids = sum(result.num_pair_ids for result in quotient_results)
    cycle_count = sum(1 for result in quotient_results if result.has_cycle)
    total_removed_edges = sum(result.num_edges_removed for result in quotient_results)
    removed_pair_ids = sorted({pid for result in quotient_results for pid in result.removed_pair_ids})

    logger.info(f"\n--- {source} 汇总 ({elapsed:.1f}s) ---")
    logger.info(f"  输入模式:               {input_mode}")
    logger.info(f"  主链语义:               final partial_order")
    logger.info(f"  总组数:                 {len(quotient_results)}")
    logger.info(f"  含 quotient 环组数:     {cycle_count}")
    logger.info(f"  有等价矛盾组数:         {len(equivalence_conflict_groups)}")
    logger.info(f"  quotient 组件总数:      {total_components}")
    logger.info(f"  输入 pair_id:           {load_stats.get('input_pairs', 0)}")
    logger.info(f"  输入 strict pair:       {load_stats.get('ab_pairs', 0)}")
    logger.info(f"  输入 canonical C pair:  {load_stats.get('canonical_c_pairs', 0)}")
    logger.info(f"  quotient 原始边:        {total_raw_edges}")
    logger.info(f"  quotient 去重边:        {total_edges}")
    logger.info(f"  quotient MFAS 删边数:   {total_removed_edges}")
    logger.info(f"  quotient MFAS 保留边数: {total_edges - total_removed_edges}")
    logger.info(f"  quotient MFAS 受影响 pair: {len(removed_pair_ids)}")

    source_summary = {
        "input_mode": input_mode,
        "summary_basis": "partial_order_final",
        "graph_role": "quotient_partial_order",
        "total_groups": len(quotient_results),
        "cycle_groups": cycle_count,
        "equivalence_conflict_groups": len(equivalence_conflict_groups),
        "total_nodes": total_components,
        "total_components": total_components,
        "total_input_pairs": load_stats.get("input_pairs", total_pair_ids),
        "total_strict_pairs_input": load_stats.get("ab_pairs", 0),
        "canonical_c_pairs": load_stats.get("canonical_c_pairs", 0),
        "total_edges_raw": total_raw_edges,
        "total_raw_pairs": total_raw_edges,
        "total_edges_dedup": total_edges,
        "edges_removed": total_removed_edges,
        "edges_kept": total_edges - total_removed_edges,
        "mfas_removed_pair_ids_count": len(removed_pair_ids),
        "removed_pair_ids_count": len(removed_pair_ids),
        "elapsed_seconds": round(elapsed, 2),
        "load_stats": load_stats,
        **{
            key: value
            for key, value in partial_order_stats.items()
            if not isinstance(value, list)
        },
    }

    return {
        "summary": source_summary,
        "groups": _serialize_group_results(source, quotient_results, equivalence_conflict_groups),
        "mfas_removed_pair_ids": removed_pair_ids,
        "removed_pair_ids": [],
    }


def _collect_pair_direction_status(
    all_results: List[GroupDAGResult],
) -> Tuple[Dict[str, Set[Tuple[str, str]]], Dict[str, Set[Tuple[str, str]]], Set[str]]:
    kept_dirs: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    removed_dirs: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    cycle_group_keys: Set[str] = set()

    for result in all_results:
        if result.has_cycle:
            cycle_group_keys.add(result.group_key)
        for edge in result.kept_edges:
            direction = (edge["better"], edge["worse"])
            for pair_id in edge.get("pair_ids", []):
                kept_dirs[pair_id].add(direction)
        for edge in result.removed_edges:
            direction = (edge["better"], edge["worse"])
            for pair_id in edge.get("pair_ids", []):
                removed_dirs[pair_id].add(direction)

    return dict(kept_dirs), dict(removed_dirs), cycle_group_keys


def _original_direction(
    canonical_label: str,
    node_a: str,
    node_b: str,
) -> Optional[Tuple[str, str]]:
    if canonical_label == "A":
        return (node_a, node_b)
    if canonical_label == "B":
        return (node_b, node_a)
    return None


class _DSU:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item

    def find(self, item: str) -> str:
        self.add(item)
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if _safe_text(root_right) < _safe_text(root_left):
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left


def _build_component_ranks(
    group_components: Dict[str, Set[str]],
    kept_dirs_by_group: Dict[str, Set[Tuple[str, str]]],
) -> Dict[str, Dict[str, int]]:
    ranks_by_group: Dict[str, Dict[str, int]] = {}
    for group_key in sorted(group_components.keys()):
        nodes = sorted(group_components[group_key], key=lambda x: _safe_text(x))
        graph = nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(sorted(kept_dirs_by_group.get(group_key, set())))

        try:
            ordered_nodes = list(nx.lexicographical_topological_sort(graph, key=lambda x: _safe_text(x)))
        except nx.NetworkXUnfeasible:
            logger.warning("partial_order fallback: kept quotient edges 仍有环，group=%s，改用组件字典序", group_key)
            ordered_nodes = nodes

        ranks_by_group[group_key] = {node: rank for rank, node in enumerate(ordered_nodes)}
    return ranks_by_group


def _orient_by_component_rank(
    before: str,
    comp_a: str,
    comp_b: str,
    ranks: Dict[str, int],
) -> Tuple[str, Optional[int], Optional[int], Optional[str]]:
    rank_a = ranks.get(comp_a)
    rank_b = ranks.get(comp_b)
    if rank_a is None or rank_b is None:
        return ("B" if before == "A" else "A", rank_a, rank_b, "missing_component_rank")
    if rank_a == rank_b:
        return "C", rank_a, rank_b, "same_component_rank"
    return ("A" if rank_a < rank_b else "B", rank_a, rank_b, None)


def _orient_c_by_component_rank(
    comp_a: str,
    comp_b: str,
    ranks: Dict[str, int],
) -> Tuple[str, Optional[int], Optional[int], Optional[str]]:
    rank_a = ranks.get(comp_a)
    rank_b = ranks.get(comp_b)
    if comp_a == comp_b:
        return "C", rank_a, rank_b, "same_component_after_cut"
    if rank_a is None or rank_b is None:
        label = "A" if _safe_text(comp_a) <= _safe_text(comp_b) else "B"
        return label, rank_a, rank_b, "missing_component_rank"
    if rank_a == rank_b:
        label = "A" if _safe_text(comp_a) <= _safe_text(comp_b) else "B"
        return label, rank_a, rank_b, "same_component_rank"
    return ("A" if rank_a < rank_b else "B", rank_a, rank_b, None)


def _demands_resolved_after_edits(
    nodes: Set[str],
    c_edges: List[Tuple[str, str, str]],
    demands: List[Tuple[str, str, str]],
    cut_indexes: Set[int],
    strict_to_c_indexes: Set[int],
) -> bool:
    dsu = _DSU()
    for node in nodes:
        dsu.add(node)
    for idx, (_, node_a, node_b) in enumerate(c_edges):
        if idx not in cut_indexes:
            dsu.union(node_a, node_b)
    for idx, (node_a, node_b, _) in enumerate(demands):
        if idx in strict_to_c_indexes:
            dsu.union(node_a, node_b)
    for idx, (node_a, node_b, _) in enumerate(demands):
        if idx in strict_to_c_indexes:
            continue
        if dsu.find(node_a) == dsu.find(node_b):
            return False
    return True


def _shortest_equality_path_c_indexes(
    c_edges: List[Tuple[str, str, str]],
    cut_indexes: Set[int],
    demands: List[Tuple[str, str, str]],
    strict_to_c_indexes: Set[int],
    start: str,
    goal: str,
) -> List[int]:
    adjacency: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for idx, (_, node_a, node_b) in enumerate(c_edges):
        if idx in cut_indexes:
            continue
        adjacency[node_a].append((node_b, idx))
        adjacency[node_b].append((node_a, idx))
    for idx, (node_a, node_b, _) in enumerate(demands):
        if idx not in strict_to_c_indexes:
            continue
        adjacency[node_a].append((node_b, -1))
        adjacency[node_b].append((node_a, -1))

    queue = [start]
    parent: Dict[str, Optional[str]] = {start: None}
    parent_edge: Dict[str, int] = {}
    for node in queue:
        if node == goal:
            break
        for nxt, edge_idx in adjacency.get(node, []):
            if nxt in parent:
                continue
            parent[nxt] = node
            parent_edge[nxt] = edge_idx
            queue.append(nxt)

    if goal not in parent:
        return []

    out: List[int] = []
    cur = goal
    while parent[cur] is not None:
        edge_idx = parent_edge[cur]
        if edge_idx >= 0:
            out.append(edge_idx)
        cur = parent[cur]
    return out


def _choose_c_cut_indexes(
    nodes: Set[str],
    c_edges: List[Tuple[str, str, str]],
    demands: List[Tuple[str, str, str]],
    strict_to_c_indexes: Optional[Set[int]] = None,
    exact_limit: int = 20,
) -> Tuple[Optional[Set[int]], bool]:
    strict_to_c_indexes = strict_to_c_indexes or set()
    if not demands:
        return set(), True
    if _demands_resolved_after_edits(nodes, c_edges, demands, set(), strict_to_c_indexes):
        return set(), True

    edge_count = len(c_edges)
    if edge_count <= exact_limit:
        indexes = range(edge_count)
        for cut_size in range(edge_count + 1):
            for combo in itertools.combinations(indexes, cut_size):
                cut = set(combo)
                if _demands_resolved_after_edits(
                    nodes,
                    c_edges,
                    demands,
                    cut,
                    strict_to_c_indexes,
                ):
                    return cut, True

    cut: Set[int] = set()
    for _ in range(edge_count + 1):
        if _demands_resolved_after_edits(nodes, c_edges, demands, cut, strict_to_c_indexes):
            return cut, False

        votes: Counter[int] = Counter()
        for idx, (node_a, node_b, _) in enumerate(demands):
            if idx in strict_to_c_indexes:
                continue
            path = _shortest_equality_path_c_indexes(
                c_edges,
                cut,
                demands,
                strict_to_c_indexes,
                node_a,
                node_b,
            )
            for idx in path:
                votes[idx] += 1
        if not votes:
            break
        cut.add(max(votes, key=lambda idx: (votes[idx], -idx)))

    return None, False


def _choose_equivalence_resolution(
    nodes: Set[str],
    c_edges: List[Tuple[str, str, str]],
    demands: List[Tuple[str, str, str]],
    exact_limit: int = 24,
) -> Tuple[Set[int], Set[int], bool]:
    if not demands:
        return set(), set(), True

    target_strict_ratio = 0.5
    min_strict_ratio = 0.4
    max_strict_ratio = 0.6
    single_demand_two_c_strict_fraction = 0.6

    edge_count = len(c_edges)
    demand_count = len(demands)

    simple_exact_tie_prefers_strict = False
    if demand_count == 1 and edge_count == 2:
        import hashlib

        anchor_pair_id = _safe_text(demands[0][2]).strip()
        digest = hashlib.md5(anchor_pair_id.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        simple_exact_tie_prefers_strict = bucket < single_demand_two_c_strict_fraction

    if edge_count + demand_count <= exact_limit:
        best_choice: Optional[Tuple[Tuple[int, int, int, int, int], Set[int], Set[int]]] = None
        for strict_size in range(demand_count + 1):
            for strict_combo in itertools.combinations(range(demand_count), strict_size):
                strict_to_c_indexes = set(strict_combo)
                cut_indexes, exact = _choose_c_cut_indexes(
                    nodes=nodes,
                    c_edges=c_edges,
                    demands=demands,
                    strict_to_c_indexes=strict_to_c_indexes,
                    exact_limit=edge_count,
                )
                if cut_indexes is None:
                    continue
                if not exact:
                    continue
                cut_count = len(cut_indexes)
                strict_count = len(strict_to_c_indexes)
                total_edits = cut_count + strict_count
                if demand_count == 1 and edge_count == 2:
                    if simple_exact_tie_prefers_strict:
                        simple_tie_penalty = 0 if (strict_count == 1 and cut_count == 0) else 1
                    else:
                        simple_tie_penalty = 0 if (strict_count == 0 and cut_count == 1) else 1
                else:
                    simple_tie_penalty = 0
                strict_ratio = (strict_count / total_edits) if total_edits else 0.0
                if strict_ratio < min_strict_ratio:
                    band_gap = min_strict_ratio - strict_ratio
                elif strict_ratio > max_strict_ratio:
                    band_gap = strict_ratio - max_strict_ratio
                else:
                    band_gap = 0.0
                target_gap = abs(strict_ratio - target_strict_ratio)
                all_strict_penalty = int(edge_count > 0 and total_edits > 1 and cut_count == 0 and strict_count == total_edits)
                zero_strict_penalty = int(edge_count > 0 and demand_count >= 4 and total_edits >= 4 and strict_count == 0)
                score = (
                    total_edits,
                    simple_tie_penalty,
                    all_strict_penalty,
                    zero_strict_penalty,
                    band_gap,
                    target_gap,
                    abs(cut_count - strict_count),
                    -cut_count,
                )
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, cut_indexes, strict_to_c_indexes)
        if best_choice is not None:
            return best_choice[1], best_choice[2], True

    cut_indexes: Set[int] = set()
    strict_to_c_indexes: Set[int] = set()
    for _ in range(edge_count + demand_count + 1):
        if _demands_resolved_after_edits(nodes, c_edges, demands, cut_indexes, strict_to_c_indexes):
            return cut_indexes, strict_to_c_indexes, False

        dsu = _DSU()
        for node in nodes:
            dsu.add(node)
        for idx, (_, node_a, node_b) in enumerate(c_edges):
            if idx not in cut_indexes:
                dsu.union(node_a, node_b)
        for idx, (node_a, node_b, _) in enumerate(demands):
            if idx in strict_to_c_indexes:
                dsu.union(node_a, node_b)

        unresolved: List[int] = []
        votes: Counter[int] = Counter()
        for idx, (node_a, node_b, _) in enumerate(demands):
            if idx in strict_to_c_indexes:
                continue
            if dsu.find(node_a) != dsu.find(node_b):
                continue
            unresolved.append(idx)
            path = _shortest_equality_path_c_indexes(
                c_edges,
                cut_indexes,
                demands,
                strict_to_c_indexes,
                node_a,
                node_b,
            )
            for edge_idx in path:
                votes[edge_idx] += 1

        if not unresolved:
            return cut_indexes, strict_to_c_indexes, False

        if demand_count == 1 and edge_count == 2 and len(unresolved) == 1:
            if simple_exact_tie_prefers_strict:
                strict_to_c_indexes.add(unresolved[0])
            elif votes:
                best_c_edge = max(votes, key=lambda idx: (votes[idx], -idx))
                cut_indexes.add(best_c_edge)
            else:
                strict_to_c_indexes.add(unresolved[0])
            continue

        best_c_vote = 0 if not votes else max(votes.values())
        current_cut = len(cut_indexes)
        current_strict = len(strict_to_c_indexes)
        current_total = current_cut + current_strict
        next_total = current_total + 1
        next_ratio_if_strict = (current_strict + 1) / next_total
        next_ratio_if_cut = current_strict / next_total
        too_many_strict = current_total > 0 and (current_strict / current_total) > max_strict_ratio
        too_few_strict = current_total > 0 and (current_strict / current_total) < min_strict_ratio
        force_cut_guard = edge_count > 0 and current_cut == 0 and current_strict > 0

        if votes and (best_c_vote >= 3 or too_many_strict or force_cut_guard):
            best_c_edge = max(votes, key=lambda idx: (votes[idx], -idx))
            cut_indexes.add(best_c_edge)
            continue

        if next_ratio_if_strict <= max_strict_ratio and (best_c_vote < 3 or too_few_strict or next_ratio_if_cut < min_strict_ratio):
            strict_to_c_indexes.add(unresolved[0])
            continue

        if votes:
            best_c_edge = max(votes, key=lambda idx: (votes[idx], -idx))
            cut_indexes.add(best_c_edge)
            continue

        strict_to_c_indexes.add(unresolved[0])

    return cut_indexes, strict_to_c_indexes, False


def _build_partial_order_plan(
    pair_meta: Dict[str, dict],
    time_limit: int,
) -> Tuple[Dict[str, dict], Dict[str, object], Dict[str, object]]:
    pair_groups: Dict[str, List[str]] = defaultdict(list)
    group_nodes: Dict[str, Set[str]] = defaultdict(set)
    group_c_edges: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    group_strict_edges: Dict[str, List[Tuple[str, str, str, str]]] = defaultdict(list)

    for pair_id, meta in pair_meta.items():
        group_key = meta["group_key"]
        node_a = meta["node_a"]
        node_b = meta["node_b"]
        before = meta["canonical_label_before"]
        pair_groups[group_key].append(pair_id)
        group_nodes[group_key].update([node_a, node_b])
        if before == "C":
            group_c_edges[group_key].append((pair_id, node_a, node_b))
        elif before in {"A", "B"}:
            group_strict_edges[group_key].append((pair_id, node_a, node_b, before))

    c_cut_pair_ids: Set[str] = set()
    strict_to_c_pair_ids: Set[str] = set()
    equivalence_resolution_exact_components = 0
    equivalence_resolution_fallback_components = 0
    equivalence_conflict_components = 0
    equivalence_conflict_groups: Set[str] = set()
    contradictory_strict_pair_ids: Set[str] = set()

    for group_key in sorted(pair_groups.keys()):
        dsu_all_c = _DSU()
        for node in group_nodes[group_key]:
            dsu_all_c.add(node)
        for _, node_a, node_b in group_c_edges.get(group_key, []):
            dsu_all_c.union(node_a, node_b)

        comp_nodes: Dict[str, Set[str]] = defaultdict(set)
        comp_c_edges: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        comp_demands: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

        for node in group_nodes[group_key]:
            comp_nodes[dsu_all_c.find(node)].add(node)
        for pid, node_a, node_b in group_c_edges.get(group_key, []):
            comp_c_edges[dsu_all_c.find(node_a)].append((pid, node_a, node_b))
        for pid, node_a, node_b, _ in group_strict_edges.get(group_key, []):
            if dsu_all_c.find(node_a) == dsu_all_c.find(node_b):
                root = dsu_all_c.find(node_a)
                comp_demands[root].append((node_a, node_b, pid))
                contradictory_strict_pair_ids.add(pid)

        group_has_conflict = False
        for comp, demands in comp_demands.items():
            if not demands:
                continue
            group_has_conflict = True
            equivalence_conflict_components += 1
            cut_indexes, strict_to_c_indexes, exact = _choose_equivalence_resolution(
                nodes=comp_nodes.get(comp, set()),
                c_edges=comp_c_edges.get(comp, []),
                demands=demands,
            )
            if exact:
                equivalence_resolution_exact_components += 1
            else:
                equivalence_resolution_fallback_components += 1
            for idx in cut_indexes:
                c_cut_pair_ids.add(comp_c_edges[comp][idx][0])
            for idx in strict_to_c_indexes:
                strict_to_c_pair_ids.add(demands[idx][2])
        if group_has_conflict:
            equivalence_conflict_groups.add(group_key)

    dsu_by_group: Dict[str, _DSU] = defaultdict(_DSU)
    for group_key in sorted(pair_groups.keys()):
        dsu = dsu_by_group[group_key]
        for node in group_nodes[group_key]:
            dsu.add(node)
        for pid, node_a, node_b in group_c_edges.get(group_key, []):
            if pid not in c_cut_pair_ids:
                dsu.union(node_a, node_b)
        for pid, node_a, node_b, _ in group_strict_edges.get(group_key, []):
            if pid in strict_to_c_pair_ids:
                dsu.union(node_a, node_b)

    quotient_edges_by_group: Dict[str, List[RawEdge]] = defaultdict(list)
    pair_comp_info: Dict[str, dict] = {}
    residual_strict_inside_equal: Set[str] = set()
    group_components: Dict[str, Set[str]] = defaultdict(set)

    for pair_id, meta in pair_meta.items():
        group_key = meta["group_key"]
        node_a = meta["node_a"]
        node_b = meta["node_b"]
        before = meta["canonical_label_before"]
        dsu = dsu_by_group[group_key]
        comp_a = dsu.find(node_a)
        comp_b = dsu.find(node_b)
        group_components[group_key].add(comp_a)
        group_components[group_key].add(comp_b)

        info = {
            "group_key": group_key,
            "component_a": comp_a,
            "component_b": comp_b,
            "component_src": None,
            "component_dst": None,
        }
        if before in {"A", "B"}:
            if pair_id in strict_to_c_pair_ids:
                pair_comp_info[pair_id] = info
                continue
            src_node, dst_node = _original_direction(before, node_a, node_b) or (node_a, node_b)
            comp_src = dsu.find(src_node)
            comp_dst = dsu.find(dst_node)
            info["component_src"] = comp_src
            info["component_dst"] = comp_dst
            if comp_src == comp_dst:
                residual_strict_inside_equal.add(pair_id)
            else:
                quotient_edges_by_group[group_key].append((comp_src, comp_dst, pair_id, 1.0))

        pair_comp_info[pair_id] = info

    quotient_results: List[GroupDAGResult] = []
    for group_key in sorted(pair_groups.keys()):
        quotient_results.append(
            solve_group(
                group_key=group_key,
                raw_edges=quotient_edges_by_group.get(group_key, []),
                nodes_override=group_components.get(group_key, set()),
                time_limit=time_limit,
            )
        )

    kept_dirs_map, removed_dirs_map, cycle_group_keys = _collect_pair_direction_status(quotient_results)

    kept_dirs_by_group: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    removed_pair_ids: Set[str] = set()
    for result in quotient_results:
        for edge in result.kept_edges:
            kept_dirs_by_group[result.group_key].add((edge["better"], edge["worse"]))
        for edge in result.removed_edges:
            for pair_id in edge.get("pair_ids", []):
                removed_pair_ids.add(pair_id)

    ranks_by_group = _build_component_ranks(group_components, kept_dirs_by_group)
    plan: Dict[str, dict] = {}
    changed_pair_ids: Set[str] = set()
    reoriented_pair_ids: Set[str] = set()
    c_to_strict_pair_ids: Set[str] = set()
    missing_rank_pair_ids: Set[str] = set()

    for pair_id in sorted(pair_meta.keys()):
        meta = pair_meta[pair_id]
        before = meta["canonical_label_before"]
        group_key = meta["group_key"]
        comp_info = pair_comp_info[pair_id]
        comp_a = comp_info["component_a"]
        comp_b = comp_info["component_b"]
        removed_dirs = removed_dirs_map.get(pair_id, set())
        was_mfas_removed = pair_id in removed_pair_ids
        rank_a = None
        rank_b = None
        partial_order_issue = None

        if before == "C":
            if pair_id in c_cut_pair_ids:
                after, rank_a, rank_b, partial_order_issue = _orient_c_by_component_rank(
                    comp_a,
                    comp_b,
                    ranks_by_group.get(group_key, {}),
                )
                relation_status = "equivalence_cut_to_strict_by_partial_order"
                c_to_strict_pair_ids.add(pair_id)
                if partial_order_issue:
                    missing_rank_pair_ids.add(pair_id)
            else:
                after = "C"
                relation_status = "equal_preserved"
                ranks = ranks_by_group.get(group_key, {})
                rank_a = ranks.get(comp_a)
                rank_b = ranks.get(comp_b)
        elif pair_id in strict_to_c_pair_ids:
            after = "C"
            relation_status = "equivalence_repair_strict_to_c"
            strict_to_c_pair_ids.add(pair_id)
            ranks = ranks_by_group.get(group_key, {})
            rank_a = ranks.get(comp_a)
            rank_b = ranks.get(comp_b)
        elif pair_id in residual_strict_inside_equal:
            after = "C"
            relation_status = "residual_strict_inside_equal_component_to_c"
            ranks = ranks_by_group.get(group_key, {})
            rank_a = ranks.get(comp_a)
            rank_b = ranks.get(comp_b)
        elif was_mfas_removed:
            after, rank_a, rank_b, partial_order_issue = _orient_by_component_rank(
                before,
                comp_a,
                comp_b,
                ranks_by_group.get(group_key, {}),
            )
            relation_status = "mfas_removed_reoriented_by_partial_order"
            if partial_order_issue:
                missing_rank_pair_ids.add(pair_id)
        else:
            after = before
            relation_status = "kept_same"
            ranks = ranks_by_group.get(group_key, {})
            rank_a = ranks.get(comp_a)
            rank_b = ranks.get(comp_b)

        changed = before != after
        reoriented = before in {"A", "B"} and after in {"A", "B"} and before != after
        broken_tie = before == "C" and after in {"A", "B"}
        if changed:
            changed_pair_ids.add(pair_id)
        if reoriented:
            reoriented_pair_ids.add(pair_id)

        plan[pair_id] = {
            "after": after,
            "relation_status": relation_status,
            "change_reason": relation_status,
            "changed": changed,
            "removed": False,
            "was_mfas_removed": was_mfas_removed,
            "reoriented": reoriented,
            "broken_tie_from_c": broken_tie,
            "broke_equivalence_to_strict": pair_id in c_to_strict_pair_ids,
            "resolved_strict_to_c": pair_id in strict_to_c_pair_ids,
            "group_has_cycle": group_key in cycle_group_keys or group_key in equivalence_conflict_groups,
            "keep_ab": (comp_a, comp_b) in kept_dirs_map.get(pair_id, set()),
            "keep_ba": (comp_b, comp_a) in kept_dirs_map.get(pair_id, set()),
            "remove_ab": (comp_a, comp_b) in removed_dirs,
            "remove_ba": (comp_b, comp_a) in removed_dirs,
            "component_a": comp_a,
            "component_b": comp_b,
            "component_rank_a": rank_a,
            "component_rank_b": rank_b,
            "partial_order_issue": partial_order_issue,
        }

    stats = {
        "partial_order_groups": len(pair_groups),
        "partial_order_cycle_groups_count": len(cycle_group_keys),
        "partial_order_mfas_removed_pair_ids_count": len(removed_pair_ids),
        "partial_order_reoriented_pair_ids_count": len(reoriented_pair_ids),
        "partial_order_strict_to_c_pair_ids_count": len(strict_to_c_pair_ids),
        "partial_order_c_to_strict_pair_ids_count": len(c_to_strict_pair_ids),
        "partial_order_c_cut_pair_ids_count": len(c_cut_pair_ids),
        "partial_order_equivalence_conflict_groups_count": len(equivalence_conflict_groups),
        "partial_order_equivalence_conflict_components_count": equivalence_conflict_components,
        "partial_order_contradictory_strict_pair_ids_count": len(contradictory_strict_pair_ids),
        "partial_order_c_cut_exact_components_count": equivalence_resolution_exact_components,
        "partial_order_c_cut_greedy_components_count": equivalence_resolution_fallback_components,
        "partial_order_equivalence_resolution_exact_components_count": equivalence_resolution_exact_components,
        "partial_order_equivalence_resolution_fallback_components_count": equivalence_resolution_fallback_components,
        "partial_order_changed_pair_ids_count": len(changed_pair_ids),
        "partial_order_missing_rank_pair_ids_count": len(missing_rank_pair_ids),
        "partial_order_mfas_removed_pair_ids": sorted(removed_pair_ids),
        "partial_order_strict_to_c_pair_ids": sorted(strict_to_c_pair_ids),
        "partial_order_c_to_strict_pair_ids": sorted(c_to_strict_pair_ids),
        "partial_order_contradictory_strict_pair_ids": sorted(contradictory_strict_pair_ids),
    }
    diagnostics = {
        "quotient_results": quotient_results,
        "kept_dirs_map": kept_dirs_map,
        "removed_dirs_map": removed_dirs_map,
        "cycle_group_keys": cycle_group_keys,
        "equivalence_conflict_groups": equivalence_conflict_groups,
    }
    return plan, stats, diagnostics


def _label_for_order(canonical_label: Optional[str], uid: str) -> Optional[str]:
    if canonical_label is None:
        return None
    if canonical_label == "C":
        return "C"
    if uid.endswith("/order_ab"):
        return canonical_label
    if uid.endswith("/order_ba"):
        return "B" if canonical_label == "A" else "A"
    return canonical_label


def export_aggregated_pair_annotations(
    source: str,
    output_dir: str,
    split: str,
    pair_meta: Dict[str, dict],
    all_rows_by_pair: Dict[str, List[dict]],
    partial_order_plan: Dict[str, dict],
    partial_order_stats: Dict[str, object],
) -> Dict[str, object]:
    os.makedirs(output_dir, exist_ok=True)

    summary_path = os.path.join(output_dir, f"{split}.{source}.dag_pair_summary.jsonl")
    annotated_rows_path = os.path.join(output_dir, f"{split}.{source}.dag_annotated_rows.jsonl")
    changed_pairs_path = os.path.join(output_dir, f"{split}.{source}.dag_changed_pairs.jsonl")

    summary_count = 0
    annotated_row_count = 0
    changed_pair_count = 0
    final_removed_pair_ids: Set[str] = set()
    mfas_removed_reoriented_pair_ids: Set[str] = set()
    partial_order_reoriented_pair_ids: Set[str] = set()
    partial_order_c_to_strict_pair_ids: Set[str] = set()
    partial_order_strict_to_c_pair_ids: Set[str] = set()
    missing_rank_pair_ids: Set[str] = set()

    with open(summary_path, "w", encoding="utf-8") as f_summary, open(
        annotated_rows_path, "w", encoding="utf-8"
    ) as f_rows, open(changed_pairs_path, "w", encoding="utf-8") as f_changed:
        for pair_id in sorted(pair_meta.keys()):
            meta = pair_meta[pair_id]
            before = meta["canonical_label_before"]

            plan = partial_order_plan.get(pair_id)
            if plan is None:
                raise RuntimeError(f"partial_order plan missing pair_id={pair_id}")
            after = plan["after"]
            relation_status = plan["relation_status"]
            change_reason = plan["change_reason"]
            removed = bool(plan["removed"])
            was_mfas_removed = bool(plan["was_mfas_removed"])
            reoriented = bool(plan["reoriented"])
            broken_tie = bool(plan["broken_tie_from_c"])
            broke_equivalence_to_strict = bool(plan.get("broke_equivalence_to_strict", False))
            resolved_strict_to_c = bool(plan.get("resolved_strict_to_c", False))
            component_a = plan.get("component_a")
            component_b = plan.get("component_b")
            rank_a = plan.get("component_rank_a")
            rank_b = plan.get("component_rank_b")
            partial_order_issue = plan.get("partial_order_issue")
            changed = bool(plan["changed"])
            group_has_cycle = bool(plan.get("group_has_cycle", False))
            keep_ab = bool(plan.get("keep_ab", False))
            keep_ba = bool(plan.get("keep_ba", False))
            remove_ab = bool(plan.get("remove_ab", False))
            remove_ba = bool(plan.get("remove_ba", False))

            if removed:
                final_removed_pair_ids.add(pair_id)
            if was_mfas_removed and after in {"A", "B"}:
                mfas_removed_reoriented_pair_ids.add(pair_id)
            if reoriented:
                partial_order_reoriented_pair_ids.add(pair_id)
            if broken_tie:
                partial_order_c_to_strict_pair_ids.add(pair_id)
            if resolved_strict_to_c:
                partial_order_strict_to_c_pair_ids.add(pair_id)
            if partial_order_issue:
                missing_rank_pair_ids.add(pair_id)

            summary_record = {
                "pair_id": pair_id,
                "source": source,
                "group_key": meta["group_key"],
                "selected_uid": meta["selected_uid"],
                "node_a": meta["node_a"],
                "node_b": meta["node_b"],
                "canonical_label_before": before,
                "canonical_label_after": after,
                "dag_export_mode": FIXED_EXPORT_MODE,
                "dag_relation_status": relation_status,
                "dag_change_reason": change_reason,
                "dag_changed": changed,
                "dag_removed": removed,
                "dag_was_mfas_removed": was_mfas_removed,
                "dag_reoriented": reoriented,
                "dag_broken_tie_from_c": broken_tie,
                "dag_broke_equivalence_to_strict": broke_equivalence_to_strict,
                "dag_resolved_strict_to_c": resolved_strict_to_c,
                "dag_group_has_cycle": group_has_cycle,
                "dag_keep_ab": keep_ab,
                "dag_keep_ba": keep_ba,
                "dag_remove_ab": remove_ab,
                "dag_remove_ba": remove_ba,
                "partial_order_component_a": component_a,
                "partial_order_component_b": component_b,
                "partial_order_rank_a": rank_a,
                "partial_order_rank_b": rank_b,
                "partial_order_issue": partial_order_issue,
            }
            f_summary.write(json.dumps(summary_record, ensure_ascii=False) + "\n")
            summary_count += 1
            if changed or was_mfas_removed or broken_tie or partial_order_issue:
                f_changed.write(json.dumps(summary_record, ensure_ascii=False) + "\n")
                changed_pair_count += 1

            rows = sorted(
                all_rows_by_pair.get(pair_id, []),
                key=lambda row: _safe_text(row.get("uid")).strip(),
            )
            for row in rows:
                annotated = dict(row)
                annotated["dag_build_meta"] = {
                    "source": source,
                    "group_key": meta["group_key"],
                    "group_has_cycle": group_has_cycle,
                    "canonical_label_before": before,
                    "canonical_label_after": after,
                    "label_for_order_after": _label_for_order(after, _safe_text(row.get("uid")).strip()),
                    "export_mode": FIXED_EXPORT_MODE,
                    "relation_status": relation_status,
                    "change_reason": change_reason,
                    "changed": changed,
                    "removed": removed,
                    "was_mfas_removed": was_mfas_removed,
                    "reoriented": reoriented,
                    "broken_tie_from_c": broken_tie,
                    "broke_equivalence_to_strict": broke_equivalence_to_strict,
                    "resolved_strict_to_c": resolved_strict_to_c,
                    "keep_ab": keep_ab,
                    "keep_ba": keep_ba,
                    "remove_ab": remove_ab,
                    "remove_ba": remove_ba,
                    "partial_order_component_a": component_a,
                    "partial_order_component_b": component_b,
                    "partial_order_rank_a": rank_a,
                    "partial_order_rank_b": rank_b,
                    "partial_order_issue": partial_order_issue,
                }
                f_rows.write(json.dumps(annotated, ensure_ascii=False) + "\n")
                annotated_row_count += 1

    return {
        "summary_path": summary_path,
        "annotated_rows_path": annotated_rows_path,
        "changed_pairs_path": changed_pairs_path,
        "pair_summary_count": summary_count,
        "annotated_row_count": annotated_row_count,
        "changed_pair_count": changed_pair_count,
        "final_removed_pair_ids": sorted(final_removed_pair_ids),
        "final_removed_pair_ids_count": len(final_removed_pair_ids),
        "mfas_removed_reoriented_pair_ids_count": len(mfas_removed_reoriented_pair_ids),
        "partial_order_reoriented_pair_ids_count": len(partial_order_reoriented_pair_ids),
        "partial_order_c_to_strict_pair_ids_count": len(partial_order_c_to_strict_pair_ids),
        "partial_order_strict_to_c_pair_ids_count": len(partial_order_strict_to_c_pair_ids),
        "missing_rank_pair_ids_count": len(missing_rank_pair_ids),
        **partial_order_stats,
    }


def process_source_aggregated(
    source: str,
    aggregated_jsonl: str,
    output_dir: str,
    split: str,
    time_limit: int,
    max_cycle_logs: int,
) -> dict:
    banner = f" {source} "
    logger.info(f"\n{'=' * 20}{banner:=<40}")

    if not aggregated_jsonl or not os.path.exists(aggregated_jsonl):
        logger.warning("Aggregated 文件不存在: %s, 跳过", aggregated_jsonl)
        return {"source": source, "status": "skipped"}

    logger.info("[1/2] 加载 aggregated pairwise: %s", aggregated_jsonl)
    _, _, load_stats, pair_meta, all_rows_by_pair = load_pairwise_edges_from_aggregated(
        aggregated_jsonl, source
    )
    logger.info(
        "  → %s 个 group, %s 个 strict pair, %s 个 canonical C pair",
        len({meta['group_key'] for meta in pair_meta.values()}),
        load_stats.get("ab_pairs", 0),
        load_stats.get("canonical_c_pairs", 0),
    )

    logger.info("[2/2] 构建 final partial-order 主链...")
    t0 = time.time()
    partial_order_plan, partial_order_stats, diagnostics = _build_partial_order_plan(
        pair_meta=pair_meta,
        time_limit=time_limit,
    )
    quotient_results = diagnostics["quotient_results"]
    equivalence_conflict_groups = diagnostics["equivalence_conflict_groups"]

    cycle_idx = 0
    cycle_logs_suppressed = 0
    for result in quotient_results:
        if not result.has_cycle and result.group_key not in equivalence_conflict_groups:
            continue
        cycle_idx += 1
        if cycle_idx <= max_cycle_logs:
            logger.info(
                "  问题组 [%s] %s : quotient=%sn/%se/%sp, quotient_mfas_remove=%s, equality_conflict=%s",
                cycle_idx,
                result.group_key[:80],
                result.num_nodes,
                result.num_edges_original,
                result.num_pair_ids,
                result.num_edges_removed,
                result.group_key in equivalence_conflict_groups,
            )
        else:
            cycle_logs_suppressed += 1

    if cycle_logs_suppressed:
        logger.info("  其余 %s 个问题组已省略详细日志", cycle_logs_suppressed)

    elapsed = time.time() - t0
    summarized = _summarize_partial_order_results(
        source=source,
        quotient_results=quotient_results,
        load_stats=load_stats,
        partial_order_stats=partial_order_stats,
        elapsed=elapsed,
        input_mode="aggregated",
        equivalence_conflict_groups=equivalence_conflict_groups,
    )
    export_info = export_aggregated_pair_annotations(
        source=source,
        output_dir=output_dir,
        split=split,
        pair_meta=pair_meta,
        all_rows_by_pair=all_rows_by_pair,
        partial_order_plan=partial_order_plan,
        partial_order_stats=partial_order_stats,
    )
    logger.info(
        "  pair summary → %s (%s 条)",
        export_info["summary_path"],
        export_info["pair_summary_count"],
    )
    logger.info(
        "  annotated rows → %s (%s 条)",
        export_info["annotated_rows_path"],
        export_info["annotated_row_count"],
    )
    logger.info(
        "  changed pairs → %s (%s 条)",
        export_info["changed_pairs_path"],
        export_info["changed_pair_count"],
    )
    logger.info(
        "  final_mode=%s, final_removed=%s, quotient_reoriented=%s, c_to_strict=%s, strict_to_c=%s",
        FIXED_EXPORT_MODE,
        export_info["final_removed_pair_ids_count"],
        export_info.get("partial_order_reoriented_pair_ids_count", 0),
        export_info.get("partial_order_c_to_strict_pair_ids_count", 0),
        export_info["partial_order_strict_to_c_pair_ids_count"],
    )
    summarized["summary"]["export_mode"] = FIXED_EXPORT_MODE
    summarized["summary"]["final_removed_pair_ids_count"] = export_info["final_removed_pair_ids_count"]
    summarized["summary"]["mfas_removed_reoriented_pair_ids_count"] = export_info[
        "mfas_removed_reoriented_pair_ids_count"
    ]
    summarized["summary"]["partial_order_reoriented_pair_ids_count"] = export_info.get(
        "partial_order_reoriented_pair_ids_count", 0
    )
    summarized["summary"]["partial_order_strict_to_c_pair_ids_count"] = export_info[
        "partial_order_strict_to_c_pair_ids_count"
    ]
    summarized["summary"]["partial_order_c_to_strict_pair_ids_count"] = export_info.get(
        "partial_order_c_to_strict_pair_ids_count", 0
    )
    summarized["summary"]["partial_order_c_cut_pair_ids_count"] = export_info.get(
        "partial_order_c_cut_pair_ids_count", 0
    )
    summarized["summary"]["partial_order_equivalence_conflict_groups_count"] = export_info.get(
        "partial_order_equivalence_conflict_groups_count", 0
    )
    summarized["summary"]["partial_order_equivalence_conflict_components_count"] = export_info.get(
        "partial_order_equivalence_conflict_components_count", 0
    )
    summarized["summary"]["partial_order_contradictory_strict_pair_ids_count"] = export_info.get(
        "partial_order_contradictory_strict_pair_ids_count", 0
    )
    summarized["summary"]["partial_order_changed_pair_ids_count"] = export_info.get(
        "partial_order_changed_pair_ids_count", 0
    )
    summarized["summary"]["partial_order_missing_rank_pair_ids_count"] = export_info.get(
        "partial_order_missing_rank_pair_ids_count",
        export_info["missing_rank_pair_ids_count"],
    )
    summarized["summary"]["missing_rank_pair_ids_count"] = export_info["missing_rank_pair_ids_count"]
    summarized["mfas_removed_pair_ids"] = list(partial_order_stats.get("partial_order_mfas_removed_pair_ids", []))
    summarized["removed_pair_ids"] = export_info["final_removed_pair_ids"]
    summarized["exports"] = export_info
    return summarized


def _resolve_input_mode(args: argparse.Namespace) -> str:
    if args.input_mode != "aggregated":
        raise SystemExit("当前脚本只支持 --input-mode aggregated")
    if not (args.paira_aggregated or args.pairb_aggregated):
        raise SystemExit("至少要提供一个 aggregated JSONL 路径")
    return "aggregated"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 Pairwise 聚合结果直接构建 final partial-order DAG 修复结果",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-mode",
        choices=["aggregated"],
        default="aggregated",
        help="输入模式。当前仅支持 aggregated。",
    )
    parser.add_argument(
        "--paira-aggregated",
        default="",
        help="pairA 聚合 JSONL 路径，如 .../trustjudge/pairA/train_aggregated.jsonl",
    )
    parser.add_argument(
        "--pairb-aggregated",
        default="",
        help="pairB 聚合 JSONL 路径，如 .../trustjudge/pairB/train_aggregated.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="输出目录",
    )
    parser.add_argument("--split", default="train", help="数据 split (default: train)")
    parser.add_argument(
        "--time-limit",
        type=int,
        default=60,
        help="每个组 MFAS ILP 时间上限/秒 (default: 60)",
    )
    parser.add_argument(
        "--max-cycle-logs",
        type=int,
        default=50,
        help="最多打印多少个含环组的详细日志，默认 50",
    )
    parser.add_argument(
        "--sources",
        default="pairA,pairB",
        help="处理哪些 source，逗号或空格分隔，默认 pairA,pairB",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_mode = _resolve_input_mode(args)
    sources = _parse_sources(args.sources)

    logger.info("输入模式: %s", input_mode)
    logger.info("处理 sources: %s", ", ".join(sources))
    logger.info("split=%s, time_limit=%ss", args.split, args.time_limit)
    logger.info("max_cycle_logs=%s", args.max_cycle_logs)
    logger.info("final_mode=%s", FIXED_EXPORT_MODE)

    merged_groups = []
    merged_removed_pids: Set[str] = set()
    merged_mfas_removed_pids: Set[str] = set()
    per_source_summary = {}

    for source in sources:
        aggregated_jsonl = args.paira_aggregated if source == "pairA" else args.pairb_aggregated
        result = process_source_aggregated(
            source=source,
            aggregated_jsonl=aggregated_jsonl,
            output_dir=args.output_dir,
            split=args.split,
            time_limit=args.time_limit,
            max_cycle_logs=max(0, args.max_cycle_logs),
        )

        if result.get("summary"):
            per_source_summary[source] = result["summary"]
            merged_groups.extend(result["groups"])
            merged_removed_pids.update(result["removed_pair_ids"])
            merged_mfas_removed_pids.update(result.get("mfas_removed_pair_ids", result["removed_pair_ids"]))

    os.makedirs(args.output_dir, exist_ok=True)

    merged_output = {
        "split": args.split,
        "input_mode": input_mode,
        "sources": sources,
        "config": {
            "time_limit": args.time_limit,
            "export_mode": FIXED_EXPORT_MODE,
            "algorithm_version": "final_partial_order_b",
        },
        "inputs": {
            "paira_aggregated": args.paira_aggregated,
            "pairb_aggregated": args.pairb_aggregated,
        },
        "per_source": per_source_summary,
        "groups": merged_groups,
    }

    out_dag = os.path.join(args.output_dir, f"{args.split}.pair.dag_result.json")
    with open(out_dag, "w", encoding="utf-8") as f:
        json.dump(merged_output, f, ensure_ascii=False, indent=2)
    logger.info("\nDAG 结果 → %s", out_dag)

    removed_list = sorted(merged_removed_pids)
    out_removed = os.path.join(args.output_dir, f"{args.split}.pair.removed_pairs.json")
    with open(out_removed, "w", encoding="utf-8") as f:
        json.dump(removed_list, f, ensure_ascii=False, indent=2)
    logger.info("移除的 pair_ids → %s (%s 条)", out_removed, len(removed_list))

    mfas_removed_list = sorted(merged_mfas_removed_pids)
    out_mfas_removed = os.path.join(args.output_dir, f"{args.split}.pair.mfas_removed_pairs.json")
    with open(out_mfas_removed, "w", encoding="utf-8") as f:
        json.dump(mfas_removed_list, f, ensure_ascii=False, indent=2)
    logger.info("quotient MFAS 需改动 pair_ids → %s (%s 条)", out_mfas_removed, len(mfas_removed_list))

    logger.info("\n✅ 全部完成")


if __name__ == "__main__":
    main()
