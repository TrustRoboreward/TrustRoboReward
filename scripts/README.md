# Scripts

Utilities for preparing, running, evaluating, and post-processing RoboReward-style VERL evaluation data.

## Files

- `verl_common.py`: Shared prompt templates, output parsers, label utilities, and rule-based reward helpers.
- `verl_parquet.py`: Converts score and pairwise JSONL files into VERL-compatible parquet files.
- `verl_infer.py`: Runs incremental chat-completions inference on a VERL parquet file and optionally evaluates the predictions.
- `verl_eval.py`: Evaluates prediction files, validates parquet files, builds vLLM request files, and prints leaderboard summaries.
- `verl_infer_trustjudge_prob.py`: Runs one-pass logprob inference and aggregates answer-label probabilities for TrustJudge-style prediction.
- `verl_repair.py`: Re-runs selected failed or inconsistent samples and writes repaired prediction outputs.
- `verl_repair_apply.py`: Applies saved repair attempts to existing prediction files using deterministic selection rules.
- `POISE/POISE_correction.py`: Applies pairwise constraints in memory, runs PAVA-style score correction, and exports downstream pair/score files.

## Typical Workflow

1. Build VERL parquet data with `verl_parquet.py`.
2. Run model inference with `verl_infer.py` or `verl_infer_trustjudge_prob.py`.
3. Evaluate predictions with `verl_eval.py`.
4. Optionally repair inconsistent predictions with `verl_repair.py` and `verl_repair_apply.py`.
5. Optionally run POISE/PAVA post-processing with `POISE/POISE_correction.py`.

## Configuration

Model endpoints and API keys should be provided at runtime through environment variables or command-line arguments. Do not hard-code private paths, keys, tokens, or service addresses in these scripts.

Common runtime inputs include parquet files, JSONL files, prediction directories, output directories, model names, base URLs, and API keys. Use each script's `--help` output for the exact arguments.
