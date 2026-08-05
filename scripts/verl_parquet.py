#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from verl_common import (
    PAIRA_USER_TEMPLATE,
    PAIRB_USER_TEMPLATE,
    SCOREA_USER_TEMPLATE,
    SCOREB_USER_TEMPLATE,
    SYSTEM_PROMPT,
    count_video_placeholders,
    round_half_up,
)


DATASET_NAME = "teetone/RoboReward"
FRAME_INDEX_CACHE_VERSION = 1


def _import_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise SystemExit(
            "pyarrow is required to write parquet. Install it first: pip install pyarrow"
        ) from exc
    return pa, pq


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def discover_splits(input_dir: Path) -> List[str]:
    if not input_dir.exists():
        return []
    return sorted(p.stem for p in input_dir.glob("*.jsonl"))


def resolve_splits(splits_arg: str, dirs: List[Path]) -> List[str]:
    if splits_arg and splits_arg != "auto":
        return [s.strip() for s in splits_arg.split(",") if s.strip()]
    split_sets = [set(discover_splits(d)) for d in dirs]
    split_sets = [s for s in split_sets if s]
    if not split_sets:
        raise SystemExit("No split jsonl files found in provided input dirs.")
    common = sorted(set.intersection(*split_sets))
    if not common:
        raise SystemExit("No common split among scoreA/scoreB/pairA/pairB dirs.")
    return common


def _json(value) -> str:
    if not value:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


EXTRA_INFO_DEFAULTS = {
    "split": "",
    "uid": "",
    "pair_id": "",
    "source_dataset": "",
    "source_uid": "",
    "video_relpath": "",
    "video_relpath_b": "",
    "action_text": "",
    "question_id": "",
    "question": "",
    "answer_source": "",
    "prompt_family": "",
    "gpt_check_raw": "",
    "pair_sampling": "",
    "order": "",
    "gold_score_int": -1,
    "gold_winner": "",
    "derived_from_json": "",
    "reward_hints_json": "",
    "scoreB_hints_json": "",
    "super_judge_meta_json": "",
    "trustjudge_meta_json": "",
}


def make_extra_info(**kwargs) -> Dict:
    out = dict(EXTRA_INFO_DEFAULTS)
    out.update(kwargs)
    for k, default in EXTRA_INFO_DEFAULTS.items():
        if k not in out or out[k] is None:
            out[k] = default
    out["gold_score_int"] = int(out["gold_score_int"])
    return out


def build_schema(pa):
    return pa.schema(
        [
            pa.field(
                "prompt",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("role", pa.string()),
                            pa.field("content", pa.string()),
                        ]
                    )
                ),
            ),
            pa.field(
                "videos",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("video", pa.list_(pa.string())),
                            pa.field("fps", pa.float64()),
                        ]
                    )
                ),
            ),
            pa.field("data_source", pa.string()),
            pa.field("ability", pa.string()),
            pa.field(
                "reward_model",
                pa.struct(
                    [
                        pa.field("style", pa.string()),
                        pa.field("ground_truth", pa.string()),
                    ]
                ),
            ),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("split", pa.string()),
                        pa.field("uid", pa.string()),
                        pa.field("pair_id", pa.string()),
                        pa.field("source_dataset", pa.string()),
                        pa.field("source_uid", pa.string()),
                        pa.field("video_relpath", pa.string()),
                        pa.field("video_relpath_b", pa.string()),
                        pa.field("action_text", pa.string()),
                        pa.field("question_id", pa.string()),
                        pa.field("question", pa.string()),
                        pa.field("answer_source", pa.string()),
                        pa.field("prompt_family", pa.string()),
                        pa.field("gpt_check_raw", pa.string()),
                        pa.field("pair_sampling", pa.string()),
                        pa.field("order", pa.string()),
                        pa.field("gold_score_int", pa.int32()),
                        pa.field("gold_winner", pa.string()),
                        pa.field("derived_from_json", pa.string()),
                        pa.field("reward_hints_json", pa.string()),
                        pa.field("scoreB_hints_json", pa.string()),
                        pa.field("super_judge_meta_json", pa.string()),
                        pa.field("trustjudge_meta_json", pa.string()),
                    ]
                ),
            ),
        ]
    )


def _load_frame_index_cache(cache_path: Path, frames_dir: Path) -> Optional[Dict[str, Dict]]:
    if not cache_path.exists():
        return None
    try:
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != FRAME_INDEX_CACHE_VERSION:
        return None
    if payload.get("frames_dir") != str(frames_dir):
        return None
    index = payload.get("index")
    if not isinstance(index, dict):
        return None
    print(f"[verl_parquet] loaded frame index cache: {cache_path}")
    return index


def _write_frame_index_cache(cache_path: Path, frames_dir: Path, index: Dict[str, Dict]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + ".tmp")
    payload = {
        "version": FRAME_INDEX_CACHE_VERSION,
        "frames_dir": str(frames_dir),
        "index": index,
    }
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(cache_path)
    print(f"[verl_parquet] wrote frame index cache: {cache_path}")


def build_frame_index(
    frames_dir: Path,
    *,
    cache_path: Optional[Path] = None,
) -> Dict[str, Dict]:
    # Build an index from video_relpath -> {video: [frame_uri...], fps: float}.
    # This can touch a large number of files, so keep filesystem syscalls minimal.
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames dir does not exist: {frames_dir}")
    if cache_path is not None:
        cache_path = cache_path.resolve()
        cached = _load_frame_index_cache(cache_path, frames_dir)
        if cached is not None:
            return cached

    index: Dict[str, Dict] = {}

    meta_files = sorted(frames_dir.rglob("_frames_meta.json"))
    total_meta = len(meta_files)
    print(f"[verl_parquet] scanning frame meta files: {total_meta} under {frames_dir}")
    next_log_threshold = 5000
    for meta_path in meta_files:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        video_rel = meta.get("video_path")
        if not video_rel:
            continue
        fps = float(meta.get("fps", 1.0))
        frame_files = sorted(meta_path.parent.glob("frame_*.jpg"))
        if not frame_files:
            frame_files = sorted(meta_path.parent.glob("*.jpg"))
        if not frame_files:
            continue
        # NOTE:
        # `Path.resolve()` triggers `realpath/lstat` per frame and is very slow on
        # large datasets / network filesystems. Paths yielded by glob here are
        # already absolute (frames_dir is resolved in main), so `as_uri()` is enough.
        frames = [p.as_uri() for p in frame_files]
        old = index.get(video_rel)
        if old is None or len(frames) > len(old["video"]):
            index[video_rel] = {"video": frames, "fps": fps}
        if len(index) >= next_log_threshold:
            print(f"[verl_parquet] frame index progress: {len(index)} unique videos")
            next_log_threshold += 5000
    if cache_path is not None:
        _write_frame_index_cache(cache_path, frames_dir, index)
    return index


def resolve_video(
    video_rel: str,
    frame_index: Dict[str, Dict],
    on_missing_video: str,
    video_root: Optional[Path],
    default_fps: float,
) -> Optional[Dict]:
    entry = frame_index.get(video_rel)
    if entry is not None:
        return {
            "video": list(entry["video"]),
            "fps": float(entry.get("fps", default_fps)),
        }

    if on_missing_video == "skip":
        return None
    if on_missing_video == "use-video-file":
        if video_root is None:
            raise ValueError("--video-root is required when on-missing-video=use-video-file")
        abs_video = (video_root / video_rel).resolve()
        if not abs_video.exists():
            raise FileNotFoundError(f"Video file not found for fallback: {abs_video}")
        return {
            "video": [abs_video.as_uri()],
            "fps": float(default_fps),
        }

    raise FileNotFoundError(f"Missing frame bundle for video_relpath={video_rel}")


def _prompt_placeholder_count(prompt: List[Dict]) -> int:
    return sum(count_video_placeholders(msg.get("content", "")) for msg in prompt)


def _order_from_uid(uid: str) -> str:
    if not uid:
        return ""
    tail = uid.rsplit("/", 1)[-1]
    return tail if tail in {"order_ab", "order_ba"} else ""


def _normalize_gold_score(value: object, field_name: str) -> int:
    try:
        score = int(value)
    except Exception as exc:
        raise ValueError(f"{field_name} is not an integer-like value: {value!r}") from exc
    if score < 1 or score > 5:
        raise ValueError(f"{field_name} is out of range [1,5]: {score!r}")
    return score


def map_scoreA(
    row: Dict,
    split: str,
    frame_index: Dict[str, Dict],
    args: argparse.Namespace,
) -> Optional[Dict]:
    uid = row["uid"]
    action_text = row["input"]["action_text"]
    video_rel = row["input"]["video_path"]
    score = _normalize_gold_score(row["label"]["score_1to5"], "scoreA.label.score_1to5")
    video_item = resolve_video(
        video_rel, frame_index, args.on_missing_video, args.video_root, args.default_fps
    )
    if video_item is None:
        return None
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": SCOREA_USER_TEMPLATE.format(action_text=action_text)},
    ]
    return {
        "prompt": prompt,
        "videos": [video_item],
        "data_source": "scoreA",
        "ability": args.ability,
        "reward_model": {
            "style": "rule",
            "ground_truth": str(score),
        },
        "extra_info": make_extra_info(
            split=split,
            uid=uid,
            source_dataset=row.get("provenance", {}).get("source_dataset", DATASET_NAME),
            source_uid=row.get("provenance", {}).get("source_uid", ""),
            video_relpath=video_rel,
            action_text=action_text,
            prompt_family=row.get("judge_meta", {}).get("prompt_family", ""),
            gpt_check_raw=row.get("judge_meta", {}).get("gpt5_mini_check", ""),
            gold_score_int=score,
        ),
    }


def _scoreB_gold_score(row: Dict) -> int:
    label = row.get("label", {})
    if "score_1to5" in label:
        return _normalize_gold_score(label["score_1to5"], "scoreB.label.score_1to5")
    if "score_expected" in label:
        score = round_half_up(float(label["score_expected"]))
        return _normalize_gold_score(score, "scoreB.label.score_expected")
    if "score_mode" in label:
        return _normalize_gold_score(label["score_mode"], "scoreB.label.score_mode")
    raise KeyError("scoreB row is missing label.score_1to5/score_expected/score_mode")


def map_scoreB(
    row: Dict,
    split: str,
    frame_index: Dict[str, Dict],
    args: argparse.Namespace,
) -> Optional[Dict]:
    uid = row["uid"]
    video_rel = row["input"]["video_path"]
    question = row["input"]["question"]
    question_id = row["input"].get("question_id", "")
    answer_text = row["output"]["answer_text"]
    score = _scoreB_gold_score(row)

    video_item = resolve_video(
        video_rel, frame_index, args.on_missing_video, args.video_root, args.default_fps
    )
    if video_item is None:
        return None
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SCOREB_USER_TEMPLATE.format(question=question, answer_text=answer_text),
        },
    ]
    return {
        "prompt": prompt,
        "videos": [video_item],
        "data_source": "scoreB",
        "ability": args.ability,
        "reward_model": {
            "style": "rule",
            "ground_truth": str(score),
        },
        "extra_info": make_extra_info(
            split=split,
            uid=uid,
            source_dataset=row.get("provenance", {}).get("source_dataset", DATASET_NAME),
            source_uid=row.get("provenance", {}).get("source_uid", ""),
            video_relpath=video_rel,
            question_id=question_id,
            question=question,
            answer_source=row.get("provenance", {}).get("answer_source", ""),
            gold_score_int=score,
            super_judge_meta_json=_json(row.get("judge_meta", {}).get("super_judge")),
        ),
    }


def _pair_winner(row: Dict) -> Optional[str]:
    winner = (
        row.get("label_hint", {}).get("winner")
        or row.get("label", {}).get("winner")
        or ""
    )
    winner = str(winner).upper()
    if winner == "TIE":
        return "C"
    if winner in {"A", "B", "C"}:
        return winner
    return None


def _pair_order(row: Dict, uid: str) -> str:
    raw = str(row.get("order", "") or "").strip()
    if raw in {"order_ab", "order_ba"}:
        return raw
    return _order_from_uid(uid)


def map_pairA(
    row: Dict,
    split: str,
    frame_index: Dict[str, Dict],
    args: argparse.Namespace,
) -> Optional[Dict]:
    winner = _pair_winner(row)
    if winner is None:
        return None
    uid = row["uid"]
    pair_id = row["pair_id"]
    action_text = row["input"]["action_text"]
    v0 = row["candidates"][0]["video_path"]
    v1 = row["candidates"][1]["video_path"]

    video0 = resolve_video(v0, frame_index, args.on_missing_video, args.video_root, args.default_fps)
    video1 = resolve_video(v1, frame_index, args.on_missing_video, args.video_root, args.default_fps)
    if video0 is None or video1 is None:
        return None

    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PAIRA_USER_TEMPLATE.format(action_text=action_text)},
    ]
    reward_hints = [row["candidates"][0].get("reward_hint"), row["candidates"][1].get("reward_hint")]
    return {
        "prompt": prompt,
        "videos": [video0, video1],
        "data_source": "pairA",
        "ability": args.ability,
        "reward_model": {
            "style": "rule",
            "ground_truth": winner,
        },
        "extra_info": make_extra_info(
            split=split,
            uid=uid,
            pair_id=pair_id,
            source_dataset=row.get("provenance", {}).get("source_dataset", DATASET_NAME),
            video_relpath=v0,
            video_relpath_b=v1,
            action_text=action_text,
            pair_sampling=row.get("provenance", {}).get("pair_sampling", ""),
            order=_pair_order(row, uid),
            gold_winner=winner,
            reward_hints_json=_json(reward_hints),
            trustjudge_meta_json=_json(row.get("meta", {}).get("trustjudge")),
        ),
    }


def map_pairB(
    row: Dict,
    split: str,
    frame_index: Dict[str, Dict],
    args: argparse.Namespace,
) -> Optional[Dict]:
    winner = _pair_winner(row)
    if winner is None:
        return None
    uid = row["uid"]
    pair_id = row["pair_id"]
    video_rel = row["input"]["video_path"]
    question = row["input"]["question"]
    question_id = row["input"].get("question_id", "")
    answer_a = row["candidates"][0]["answer_text"]
    answer_b = row["candidates"][1]["answer_text"]
    score_hints = [row["candidates"][0].get("score_hint"), row["candidates"][1].get("score_hint")]
    derived_from = row.get("provenance", {}).get("derived_from", [])
    if not isinstance(derived_from, list) or len(derived_from) < 2:
        fallback = [
            str(c.get("source_uid", "") or "").strip()
            for c in row.get("candidates", [])
            if isinstance(c, dict)
        ]
        fallback = [x for x in fallback if x]
        if len(fallback) >= 2:
            derived_from = fallback[:2]
        else:
            derived_from = []

    video_item = resolve_video(
        video_rel, frame_index, args.on_missing_video, args.video_root, args.default_fps
    )
    if video_item is None:
        return None

    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": PAIRB_USER_TEMPLATE.format(
                question=question, answer_a=answer_a, answer_b=answer_b
            ),
        },
    ]
    return {
        "prompt": prompt,
        "videos": [video_item],
        "data_source": "pairB",
        "ability": args.ability,
        "reward_model": {
            "style": "rule",
            "ground_truth": winner,
        },
        "extra_info": make_extra_info(
            split=split,
            uid=uid,
            pair_id=pair_id,
            source_dataset=row.get("provenance", {}).get("source_dataset", DATASET_NAME),
            video_relpath=video_rel,
            question_id=question_id,
            question=question,
            order=_pair_order(row, uid),
            gold_winner=winner,
            derived_from_json=_json(derived_from),
            scoreB_hints_json=_json(score_hints),
            trustjudge_meta_json=_json(row.get("meta", {}).get("trustjudge")),
        ),
    }


def _flush_buffer(pa, pq, writer, schema, out_path: Path, compression: str, buf: List[Dict]):
    if not buf:
        return writer
    table = pa.Table.from_pylist(buf, schema=schema)
    if writer is None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(out_path, schema=schema, compression=compression)
    writer.write_table(table)
    buf.clear()
    return writer


def build_split_parquet(
    split: str,
    schema,
    pa,
    pq,
    args: argparse.Namespace,
    frame_index: Dict[str, Dict],
) -> None:
    scoreA_path = args.scoreA_dir / f"{split}.jsonl"
    scoreB_path = args.scoreB_dir / f"{split}.jsonl"
    pairA_path = args.pairA_dir / f"{split}.jsonl"
    pairB_path = args.pairB_dir / f"{split}.jsonl"

    for p in [scoreA_path, scoreB_path, pairA_path, pairB_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing split input: {p}")

    out_path = args.out_dir / f"{split}.parquet"

    source_jobs = [
        ("scoreA", scoreA_path, map_scoreA),
        ("scoreB", scoreB_path, map_scoreB),
        ("pairA", pairA_path, map_pairA),
        ("pairB", pairB_path, map_pairB),
    ]

    kept = defaultdict(int)
    skipped = defaultdict(int)
    seen_uid = set()
    buffer: List[Dict] = []
    writer = None

    try:
        for source_name, input_path, mapper in source_jobs:
            for raw in read_jsonl(input_path):
                rec = mapper(raw, split, frame_index, args)
                if rec is None:
                    skipped[source_name] += 1
                    continue
                expected = _prompt_placeholder_count(rec["prompt"])
                actual = len(rec["videos"])
                if expected != actual:
                    raise ValueError(
                        f"split={split} uid={rec['extra_info']['uid']} placeholder={expected} videos={actual}"
                    )
                uid = rec["extra_info"]["uid"]
                if uid in seen_uid:
                    raise ValueError(f"Duplicate uid found in split={split}: {uid}")
                seen_uid.add(uid)
                kept[source_name] += 1
                buffer.append(rec)
                if len(buffer) >= args.batch_size:
                    writer = _flush_buffer(
                        pa, pq, writer, schema, out_path, args.compression, buffer
                    )
        writer = _flush_buffer(pa, pq, writer, schema, out_path, args.compression, buffer)
        if writer is None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            empty = pa.Table.from_pylist([], schema=schema)
            pq.write_table(empty, out_path, compression=args.compression)
    finally:
        if writer is not None:
            writer.close()

    total = sum(kept.values())
    print(
        f"[verl_parquet:{split}] total={total} kept={dict(kept)} "
        f"skipped={dict(skipped)} output={out_path}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build VERL-compatible parquet from RoboReward score/pairwise JSONL files."
    )
    p.add_argument("--scoreA-dir", type=Path, default=Path("data/processed/scoreA"))
    p.add_argument("--scoreB-dir", type=Path, default=Path("data/processed/scoreB"))
    p.add_argument(
        "--pairA-dir",
        type=Path,
        default=Path("data/processed/pairA"),
        help="Pair-A jsonl dir. If not found, auto-fallback to processed/intermediate pairA_candidates.",
    )
    p.add_argument(
        "--pairB-dir",
        type=Path,
        default=Path("data/processed/pairB"),
        help="Pair-B jsonl dir. If not found, auto-fallback to processed/intermediate pairB_candidates.",
    )
    p.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    p.add_argument("--video-root", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed/rl_parquet"))
    p.add_argument("--splits", default="auto", help="train,val,test or auto(common splits)")
    p.add_argument(
        "--on-missing-video",
        default="error",
        choices=["error", "skip", "use-video-file"],
        help="How to handle missing frame bundles.",
    )
    p.add_argument("--default-fps", type=float, default=1.0)
    p.add_argument("--ability", default="video-judge")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--compression", default="zstd")
    return p.parse_args()


def _resolve_existing_dir(primary: Path, candidates: List[Path]) -> Path:
    if primary.exists():
        return primary
    for cand in candidates:
        if cand.exists():
            print(f"[verl_parquet] fallback dir: {primary} -> {cand}")
            return cand
    return primary


def main() -> None:
    args = parse_args()
    pa, pq = _import_pyarrow()
    schema = build_schema(pa)

    args.scoreA_dir = args.scoreA_dir.resolve()
    args.scoreB_dir = args.scoreB_dir.resolve()
    args.pairA_dir = args.pairA_dir.resolve()
    args.pairB_dir = args.pairB_dir.resolve()
    args.frames_dir = args.frames_dir.resolve()
    args.video_root = args.video_root.resolve() if args.video_root else None
    args.out_dir = args.out_dir.resolve()

    args.pairA_dir = _resolve_existing_dir(
        args.pairA_dir,
        [
            (Path("data/processed/pairA_candidates")).resolve(),
            (Path("data/intermediate/pairA_candidates")).resolve(),
        ],
    )
    args.pairB_dir = _resolve_existing_dir(
        args.pairB_dir,
        [
            (Path("data/processed/pairB_candidates")).resolve(),
            (Path("data/intermediate/pairB_candidates")).resolve(),
        ],
    )

    splits = resolve_splits(
        args.splits, [args.scoreA_dir, args.scoreB_dir, args.pairA_dir, args.pairB_dir]
    )
    frame_index = build_frame_index(args.frames_dir)
    print(f"[verl_parquet] loaded frame index size={len(frame_index)} from {args.frames_dir}")

    for split in splits:
        build_split_parquet(split, schema, pa, pq, args, frame_index)


if __name__ == "__main__":
    main()
