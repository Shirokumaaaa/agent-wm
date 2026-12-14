# watermark-pipeline

Standalone, plug-in based watermark detector for multiple task domains. The core package defines shared records, orchestration, hashing, aggregation, and reporting. Task sources, model backends, harnesses, environments, problem-key resolvers, and key builders are independently selected plugins. A key builder reads the observable result from a run artifact and combines it with the resolved problem key to produce `KeyMaterial` in one step.

SWE-smith and SWE-agent are optional integrations. Their task artifacts, commands, and environments are supplied by the user; the pipeline does not import their code. New domains such as computer-use add plugins that implement the public interfaces, without changing detector core.

The native SWE-agent harness adapter is implemented. It converts `TaskRecord` items to SWE-agent's file-instance format, writes an isolated runtime YAML beside the run, invokes the supplied `sweagent run-batch` executable, and validates the native status report and `.traj` files. The adapter does not import SWE-agent or SWE-smith Python modules.

Task import is implemented for generic JSON/JSONL bundles and SWE-smith task exports. It accepts a JSON array, one JSON object, a JSON object containing a configured or conventional `instances`/`tasks`/`records`/`data` array, JSONL, or an explicit list of files. Each input record is preserved in `TaskRecord.payload`; the importer only extracts the configured task ID, task type, and optional problem key. It rejects malformed records and duplicate IDs instead of silently dropping them.

The SWE-smith adapter defaults to `instance_id` and `software_issue`, and requires a non-empty `problem_statement` because the SWE-agent harness cannot execute a task without one. Use `require_problem_statement = false` only when importing artifacts for a later enrichment step. Fields such as `repo`, `patch`, `FAIL_TO_PASS`, and `PASS_TO_PASS` remain intact in the payload. In particular, the source field `repo` is retained as metadata; it is not automatically mapped to SWE-agent's `repo_name`, whose meaning is a runtime path or pre-existing repository name. The harness task-field map and supplied environment determine that separately.

To materialize imported records without starting a model, harness, or Docker, run `watermark-pipeline import-tasks --config <config.toml> --output <tasks.jsonl>` inside tmux. The command writes one untouched native task record per JSONL line, so the result can be re-imported with the same task-source field mapping. It refuses to overwrite an existing output file.

The OpenAI-compatible model backend converts `name`, `base_url`, an optional `api_key_env`, and a free-form `options` table into `ModelBinding`. `name` is passed through unchanged and must use the model identifier format accepted by SWE-agent/LiteLLM for the selected server. `base_url` must be reachable from the SWE-agent process. The backend does not send requests itself: the harness maps the binding into its native model configuration. `api_key_env` must be an environment variable name; the backend never reads or stores the secret. If it is omitted, the SWE-agent adapter removes any inherited `api_key` so a stale credential is not reused. Map option fields in `[plugins.harness.model_fields]`, as shown for `temperature` and `top_p` in the example. The endpoint is syntax-checked during binding preparation; endpoint reachability is checked only by a later runtime smoke.

The head-plus-patch key builder reads SWE-agent's patch artifact, normalizes line endings and the final newline, and serializes the canonical problem key and patch as versioned canonical JSON. Missing or empty patches become ineligible outcomes. Detection uses SHA-256 with length-prefixed components and separate domains for bit selection, bit encoding, and the final predicate. Key references `K`, `K1`, and `K2` are resolved from environment variables; they are never included in result evidence.

The detector calculates per-task bit selection and predicate results, then reports outcome coverage, conditional and end-to-end trigger rates, a Wilson 95% interval, and a one-sided binomial comparison against the uniform `1 / detection_modulus` null. `write_report` writes `summary.json`, `trigger_results.jsonl`, `key_evidence.jsonl`, and `report.md` (plus `manifest.json` when provided).

Run and offline-detect orchestration are connected through the configured plugins. A run saves `run_artifacts.jsonl` with each original task and its artifact references before writing the detection report, so a later `detect` command can recompute results without invoking the model or harness. The Docker environment plugin passes the selected image and deployment settings into SWE-agent; SWE-agent/SWE-ReX remains responsible for starting and cleaning up task containers.

From the `watermark-pipeline` directory, run the pipeline in a tmux session after editing the example paths and setting the watermark/key environment variables:

```bash
watermark-pipeline run --config configs/detect.example.toml
```

For offline detection, add a `[detect]` table with `run_dir` pointing to a completed run directory and optionally set `output_dir`, then run:

```bash
watermark-pipeline detect --config configs/detect.example.toml
```

The CLI does not start a model server. It uses the endpoint configured in `[plugins.model_backend]`, which must already be reachable from SWE-agent.

Configure the harness with the SWE-agent executable, its project directory, and a native SWE-agent YAML config. The example `configs/detect.example.toml` shows the task and model field mappings. The adapter writes credentials as SWE-agent environment references such as `$MODEL_API_KEY`; make the actual credential available to the SWE-agent process, either through its environment or its configured environment file.

The native YAML remains responsible for SWE-agent deployment settings. If a supplied Docker image does not contain `swerex-remote`, SWE-agent installs SWE-ReX inside the container on first startup, so the container needs working network access or the corresponding proxy arguments in `instances.deployment.docker_args`. Set `python_standalone_dir: ""` only when the image already has the Python runtime needed by your tasks; otherwise keep SWE-agent's default setup.

See `../docs/watermark_pipeline_scaffold.md` for the current architecture and file inventory.


## Semantic hyperplane experiment

The separate `semantic-watermark` and `semantic-detect` commands operate on JSON or JSONL records with a natural-language problem field and response field. The optional `trajectory_path_field` reads the final `trajectory[-1].response` when the response field is empty. The example config points to a `run_artifacts.jsonl` record and reads its query and trajectory path from the nested SWE-agent fields. They do not change the existing patch-hash detector.

Install the optional embedding dependencies from this directory:

```bash
../.venv/bin/python -m pip install -e '.[semantic]'
```

Edit `configs/semantic_hyperplane.example.toml` with input/output paths, direct experiment keys, and the response rewriting endpoint. The initial configuration uses BAAI/bge-small-en-v1.5, two ordered planes with target signs `+-`, and NumPy PCG64. Responses are split into sentence units; each unit gets an embedding and detection uses the mean projection across units. The generator sorts sentence-level target-margin deficits, asks for four alternatives for the worst three sentences per round, and accepts candidates that reduce the aggregate target-margin shortfall or improve the weakest target margin when shortfall is unchanged. It reranks after each round and stops after at most ten rounds. Trajectories that still miss the target interval are omitted from the watermarked JSONL and counted as rejected in the report. To create rewritten responses, run:

```bash
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline semantic-watermark --config configs/semantic_hyperplane.example.toml
```

To detect an input dataset or the generated JSONL, set `input_file` to that file and set `report_dir` to a new or empty directory, then use:

```bash
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline semantic-detect --config configs/semantic_hyperplane.example.toml
```

Reports include the selected bit index and code, observed and target signs, mean projection scores, signed target margins, sentence count, rewrite attempts and rounds, and the 25% random-sign baseline. `min_margin` is optional; when unset, generation requires the mean projections to be on the target side of each plane.

## Reproduction configs

Dataset reproduction configs and detector parameters are centralized in
`watermark-pipeline/configs/`. The plaintext random values are in
`configs/watermark.env`; the TOML files contain `L = 128`, `P = 256`,
`Np = 4`, target `0`, and algorithm version `head-patch-v1`.

From this directory, load the values and run in tmux:

```bash
set -a
source configs/watermark.env
set +a
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline detect --config configs/detect.dataset-smoke.toml
PYTHONPATH=src ../.venv/bin/python -m watermark_pipeline detect --config configs/detect.dataset.toml
```
