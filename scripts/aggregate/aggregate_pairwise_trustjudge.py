from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple


VALID_LABELS = {"A", "B", "C"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--intermediate-json", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--attempt-index",
        type=int,
        default=-1,
        help="Which attempt to use per pair entry. Default: -1 (last attempt).",
    )
    return parser.parse_args()


def normalize_label(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text == "TIE":
        return "C"
    if text in VALID_LABELS:
        return text
    return "C"


def swap_pair_label(label: str) -> str:
    if label == "A":
        return "B"
    if label == "B":
        return "A"
    return "C"


def canonical_from_two_orders(label_ab: str, label_ba: str) -> str:
    label_ab = normalize_label(label_ab)
    label_ba = normalize_label(label_ba)
    if label_ab == "A" and swap_pair_label(label_ba) == "A":
        return "A"
    if label_ab == "B" and swap_pair_label(label_ba) == "B":
        return "B"
    return "C"


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse jsonl line {line_no} in {path}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at line {line_no} in {path}, got {type(row).__name__}")
            yield row


def load_intermediate(path: Path, attempt_index: int) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    pair_entries = data.get("pair_entries")
    if not isinstance(pair_entries, list):
        raise ValueError(f"{path} does not contain a valid pair_entries list")

    aggregated: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(pair_entries):
        if not isinstance(item, dict):
            raise ValueError(f"pair_entries[{idx}] is not an object")
        pair_id = str(item.get("pair_id") or "").strip()
        attempts = item.get("attempts") or []
        if not pair_id:
            raise ValueError(f"pair_entries[{idx}] missing pair_id")
        if not attempts:
            raise ValueError(f"pair_entries[{idx}] pair_id={pair_id} has no attempts")

        try:
            attempt = attempts[attempt_index]
        except IndexError as exc:
            raise ValueError(
                f"pair_entries[{idx}] pair_id={pair_id} does not have attempt index {attempt_index}"
            ) from exc
        if not isinstance(attempt, dict):
            raise ValueError(f"pair_entries[{idx}] pair_id={pair_id} selected attempt is not an object")

        raw_ab = normalize_label(attempt.get("label_ab"))
        raw_ba = normalize_label(attempt.get("label_ba"))
        canonical = canonical_from_two_orders(raw_ab, raw_ba)

        aggregated[pair_id] = {
            "pair_id": pair_id,
            "uid_ab": item.get("uid_ab"),
            "uid_ba": item.get("uid_ba"),
            "raw_label_ab": raw_ab,
            "raw_label_ba": raw_ba,
            "trust_judge_cot_ab": str(attempt.get("output_ab") or ""),
            "trust_judge_cot_ba": str(attempt.get("output_ba") or ""),
            "canonical_label": canonical,
            "aggregated_label_ab": canonical,
            "aggregated_label_ba": swap_pair_label(canonical),
        }
    return aggregated


def detect_order(uid: str) -> str:
    if uid.endswith("/order_ab"):
        return "ab"
    if uid.endswith("/order_ba"):
        return "ba"
    raise ValueError(f"Unsupported uid order suffix: {uid}")


def enrich_row(row: Dict[str, Any], pair_meta: Dict[str, Any]) -> Dict[str, Any]:
    uid = str(row.get("uid") or "")
    order = detect_order(uid)
    if order == "ab":
        raw_label = pair_meta["raw_label_ab"]
        aggregated_label = pair_meta["aggregated_label_ab"]
        trust_judge_cot = pair_meta["trust_judge_cot_ab"]
    else:
        raw_label = pair_meta["raw_label_ba"]
        aggregated_label = pair_meta["aggregated_label_ba"]
        trust_judge_cot = pair_meta["trust_judge_cot_ba"]

    enriched = dict(row)
    enriched["canonical_label"] = pair_meta["canonical_label"]
    enriched["aggregated_label_for_order"] = aggregated_label
    enriched["raw_label"] = raw_label
    enriched["trust_judge_cot"] = trust_judge_cot
    enriched["can_be_sft"] = raw_label == aggregated_label
    return enriched


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    pair_meta_by_id = load_intermediate(args.intermediate_json, args.attempt_index)

    rows_seen = 0
    pair_id_counts: Counter[str] = Counter()
    canonical_counts: Counter[str] = Counter()
    order_stats: Counter[Tuple[str, str, bool]] = Counter()
    missing_pairs = set()

    ensure_parent(args.output_jsonl)
    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for row in iter_jsonl(args.input_jsonl):
            rows_seen += 1
            pair_id = str(row.get("pair_id") or "").strip()
            uid = str(row.get("uid") or "").strip()
            pair_id_counts[pair_id] += 1

            pair_meta = pair_meta_by_id.get(pair_id)
            if pair_meta is None:
                missing_pairs.add(pair_id)
                continue

            enriched = enrich_row(row, pair_meta)
            canonical_counts[enriched["canonical_label"]] += 1
            order = detect_order(uid)
            order_stats[(order, enriched["aggregated_label_for_order"], enriched["can_be_sft"])] += 1
            out_f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    if missing_pairs:
        raise SystemExit(
            f"Missing {len(missing_pairs)} pair_ids from intermediate json, "
            f"for example: {sorted(missing_pairs)[:5]}"
        )

    invalid_pair_counts = {pair_id: count for pair_id, count in pair_id_counts.items() if count != 2}
    if invalid_pair_counts:
        example = next(iter(invalid_pair_counts.items()))
        raise SystemExit(
            f"Expected exactly 2 rows per pair_id in input jsonl, found {len(invalid_pair_counts)} invalid pairs. "
            f"Example: {example[0]} -> {example[1]}"
        )

    unused_pairs = sorted(set(pair_meta_by_id) - set(pair_id_counts))
    print(f"[done] wrote {rows_seen} rows to {args.output_jsonl}")
    print(f"[pairs] input={len(pair_id_counts)} intermediate={len(pair_meta_by_id)} unused_intermediate={len(unused_pairs)}")
    print(f"[canonical_label] {dict(sorted(canonical_counts.items()))}")
    print("[order_stats]")
    for key in sorted(order_stats):
        order, aggregated_label, can_be_sft = key
        print(
            f"  order={order} aggregated_label={aggregated_label} "
            f"can_be_sft={str(can_be_sft).lower()} count={order_stats[key]}"
        )


if __name__ == "__main__":
    main()
