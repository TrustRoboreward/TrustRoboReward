from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--intermediate-json", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--attempt-index",
        type=int,
        default=-1,
        help="Which attempt to use per score entry. Default: -1 (last attempt).",
    )
    return parser.parse_args()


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


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def normalize_score(value: Any) -> int:
    try:
        score = int(value)
    except Exception as exc:
        raise ValueError(f"Invalid score value: {value!r}") from exc
    if score < 1 or score > 5:
        raise ValueError(f"Score out of range [1, 5]: {score}")
    return score


def load_intermediate(path: Path, attempt_index: int) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    score_entries = data.get("score_entries")
    if not isinstance(score_entries, list):
        raise ValueError(f"{path} does not contain a valid score_entries list")

    score_by_uid: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(score_entries):
        if not isinstance(item, dict):
            raise ValueError(f"score_entries[{idx}] is not an object")
        uid = str(item.get("uid") or "").strip()
        attempts = item.get("attempts") or []
        if not uid:
            raise ValueError(f"score_entries[{idx}] missing uid")
        if not attempts:
            raise ValueError(f"score_entries[{idx}] uid={uid} has no attempts")

        try:
            attempt = attempts[attempt_index]
        except IndexError as exc:
            raise ValueError(
                f"score_entries[{idx}] uid={uid} does not have attempt index {attempt_index}"
            ) from exc
        if not isinstance(attempt, dict):
            raise ValueError(f"score_entries[{idx}] uid={uid} selected attempt is not an object")

        raw_score = attempt.get("used_score", attempt.get("parsed_score"))
        score_by_uid[uid] = {
            "trust_judge_score": normalize_score(raw_score),
            "trust_judge_cot": str(attempt.get("output") or ""),
        }

    return score_by_uid


def compute_can_be_sft(row: Dict[str, Any]) -> Any:
    provenance = row.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise ValueError(f"Row uid={row.get('uid')} has invalid provenance: {type(provenance).__name__}")
    if "pair_eligible" not in provenance:
        raise ValueError(f"Row uid={row.get('uid')} missing provenance.pair_eligible")
    if bool(provenance["pair_eligible"]):
        return None
    return True


def main() -> None:
    args = parse_args()
    score_by_uid = load_intermediate(args.intermediate_json, args.attempt_index)

    rows_seen = 0
    missing_uids = set()
    score_counts: Counter[int] = Counter()
    can_be_sft_counts: Counter[bool] = Counter()

    ensure_parent(args.output_jsonl)
    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for row in iter_jsonl(args.input_jsonl):
            rows_seen += 1
            uid = str(row.get("uid") or "").strip()
            score_meta = score_by_uid.get(uid)
            if score_meta is None:
                missing_uids.add(uid)
                continue

            enriched = dict(row)
            enriched["trust_judge_score"] = score_meta["trust_judge_score"]
            enriched["trust_judge_cot"] = score_meta["trust_judge_cot"]
            enriched["can_be_sft"] = compute_can_be_sft(row)
            score_counts[score_meta["trust_judge_score"]] += 1
            can_be_sft_counts[enriched["can_be_sft"]] += 1
            out_f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    if missing_uids:
        raise SystemExit(
            f"Missing {len(missing_uids)} uids from intermediate json, "
            f"for example: {sorted(missing_uids)[:5]}"
        )

    unused_uids = sorted(set(score_by_uid) - {row["uid"] for row in iter_jsonl(args.input_jsonl)})
    print(f"[done] wrote {rows_seen} rows to {args.output_jsonl}")
    print(f"[uids] input={rows_seen} intermediate={len(score_by_uid)} unused_intermediate={len(unused_uids)}")
    print(f"[trust_judge_score] {dict(sorted(score_counts.items()))}")
    ordered_can_be_sft = {
        "true": can_be_sft_counts.get(True, 0),
        "null": can_be_sft_counts.get(None, 0),
    }
    print(f"[can_be_sft] {ordered_can_be_sft}")


if __name__ == "__main__":
    main()
