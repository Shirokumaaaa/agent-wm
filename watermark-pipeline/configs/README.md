# Reproduction configs

This directory contains the pipeline's example and experiment-specific configs.
The dataset detection settings are in `detect.dataset.toml` and
`detect.dataset-smoke.toml`. Their plaintext detector values are in
`watermark.env`.

The parameters match the detector formulas:

- `L = len(WATERMARK_BITS) = 128`
- `P = code_modulus = 256`
- `Np = detection_modulus = 4`
- final predicate target = `0`
- algorithm version = `head-patch-v1`

From this directory's parent (`watermark-pipeline/`), load the values and run in
tmux:

```bash
set -a
source configs/watermark.env
set +a
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline detect --config configs/detect.dataset-smoke.toml
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline detect --config configs/detect.dataset.toml
```
## Rewriter profiles

Use `configs/rewriters/deepseek-v41-flash.toml` or `configs/rewriters/openai-gpt-41-mini.toml`. Set the credential referenced by the profile through the process environment.

In an experiment config stored in `configs/`, select a profile and set the search budget in the same table:

```toml
[semantic_hyperplane.rewriter]
profile = "rewriters/deepseek-v41-flash.toml"
max_rounds = 64
top_k_sentences = 1
candidates_per_sentence = 10
max_tokens = 2048
```

The SWE-Gym pilot example is `configs/semantic_hyperplane.swegym.example.toml`. Prepare the selected input JSONL and set the experiment keys before running it.

For a synthetic request that checks the provider and candidate parser, run `watermark-pipeline smoke-rewriter --profile configs/rewriters/deepseek-v41-flash.toml` from the package directory.

The pilot runner freezes 30 distinct tasks from `prepare-swegym` output, extracts task SRO, and checkpoints each watermark result. Use the same output directory to resume. Keep the directory private, since it contains the experiment keys needed to reproduce detection.

```bash
watermark-pipeline run-swegym-pilot \
  --config configs/semantic_hyperplane.swegym.example.toml \
  --candidates /path/to/prepared/candidates.jsonl \
  --output-dir /path/to/pilot-run
```
