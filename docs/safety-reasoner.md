# Halos Safety Reasoner

[Halos Safety Reasoner](https://huggingface.co/nvidia/Halos-Safety-Reasoner)
reviews recorded driving simulation for two events: Did the ego vehicle cause a
collision? Did it leave the road? For each event, the model gives a verdict,
explains the evidence and cites the observations a reviewer can inspect.

## Process AlpaSim logs with Halos Safety Reasoner

Use Halos Safety Reasoner to evaluate completed AlpaSim rollouts and produce
structured safety decisions, evidence, and explanations. Complete the
[environment setup](../README.md) first; it downloads the Halos Safety Reasoner
weights and prepares separate evidence-processing and vLLM serving environments.
Run all commands from the repository root with your `paths=local` profile.

You need completed simulation runs and their USDZ scene assets. The commands
below use the nominal and stress-test runs from the
[Halos Scenario Transfer guide](scenario-transfer.md). For your own AlpaSim logs,
replace `source_run_dirs` with your completed run directories and set `usdz_dir`
to the matching USDZ cache if needed.

### 1. Evaluate the completed rollouts

For custom inputs, the evaluator reads these files from the completed Halos
campaign and its scene cache.

- At the campaign root, `halos.yaml`, `alpasim.yaml`, and
  `alpasim/aggregate/results-summary.json`.
- Under `alpasim/` (or each `alpasim/task-*/`), `run_metadata.yaml`,
  `scene-manifest.yaml`, and the rollout directories. Each completed rollout
  needs its `_complete` marker, ASL log with front-camera images, and adjacent
  `metrics.parquet` containing the `collision_any` and `offroad` time series.
- In the scene cache, the matching `<usdz_uuid>.usdz` for each rollout. Set
  `usdz_dir` if the cache differs from the simulator default.

Finish the simulations first to free GPU memory. The evaluator starts a local
vLLM server, waits for the model to load, and shuts down the server when the
evaluation ends. The default serving configuration uses one GPU, BF16 weights,
and a 65,536-token context.
[Halos Safety Reasoner serving settings](../configs/server/reasoner.yaml)

```bash
uv run --no-sync python scripts/evaluators/run_closed_loop_reasoner.py paths=local \
  run_name=a2e_local_pair \
  'source_run_dirs=[${paths.outputs_root}/closed_loop/a2e_tutorial_nurec_1gpu,${paths.outputs_root}/closed_loop/a2e_tutorial_transfer_1gpu]'
```

Use a one-element list to evaluate one run. The simulator populates the default
USDZ cache at `data/nre-artifacts/all-usdzs` during simulation.

Results are under `${paths.outputs_root}/reasoner/a2e_local_pair`, including
`evaluation_metadata.json`, `source_index.parquet`, `result_index.parquet`, and
sharded metric records. Records contain classification/explanation validity,
at-fault-collision and offroad decisions, and structured evidence and explanations.
Use a new `run_name` for fresh results, or `runtime.resume=true` to resume an
interrupted evaluation with the same inputs and settings.

### 2. Review the results in your browser

Start the dashboard in the evaluation environment. If you changed `outputs_root`,
substitute the path to your completed Halos Safety Reasoner output directory.

```bash
RESULTS="${XDG_DATA_HOME:-$HOME/.local/share}/halos-safe/outputs/reasoner/a2e_local_pair"
uv run --no-sync python dashboards/reasoner/launch.py "$RESULTS"
```

Open <http://127.0.0.1:8765> and select a rollout. In the top card, play or
scrub the video to follow the sampled front camera and bird’s-eye views. Select
a numbered sample to seek or an image to enlarge it.

The **Assessment** tab shows the model's decision for each event. `confirmed`
means the evidence supports the event, `not_observed` means the model found no
supported occurrence, and `uncertain` means the evidence is inconclusive. For
collisions, fault refers to the ego vehicle’s causal role in the recorded
interaction. Confidence (low, medium, or high) is the model’s rating of its
evidence.

Select a cited frame ID in the output navigator to seek the video to that
evidence. The **Raw output** tab shows the structured response as JSON. If
parsing failed, it shows the recorded text and parse error. When the explanation
disagrees with the first-pass decision, Assessment marks its confidence
unavailable.

When you first open a rollout, the dashboard reads its source ASL, screening
metrics and USDZ from the locations recorded by the evaluator. It reconstructs
the model inputs on CPU and checks their context against the saved record. If a
source asset cannot be read, you can still inspect the saved assessment. Stop
the server with Ctrl+C.

#### Open an evaluation on another machine

Export is optional. To review on another machine, run this command on the
evaluation machine while the original logs and maps are available.

```bash
uv run --no-sync python dashboards/reasoner/launch.py "$RESULTS" --export ./a2e-review
```

Copy `a2e-review/` and `dashboards/reasoner/` to your laptop, preserving each
directory's contents. From the directory containing both, run the launcher with
Python 3.9 or newer and open the printed address.

```bash
python3 reasoner/launch.py ./a2e-review
```

The exported review contains the videos, sampled images and outputs. Playback
uses the Python standard library and a browser with H.264 support. Use
`--port 8766` if port 8765 is occupied.

## Reuse a server for multiple evaluations

For multiple rounds in one session, start Halos Safety Reasoner in a separate
terminal so the model stays loaded between evaluations.

```bash
uv run --no-sync python -m halos_safe.evaluators.closed_loop.reasoner.server paths=local
```

The server uses `configs/server/reasoner.yaml`. You can override settings such
as `server.port=8001` or `server.gpu_memory_utilization=0.8` on the launch
command. If you change the port, use it in both URLs below.

Once the model loads, check readiness from another terminal. The response
should list `halos-safety-reasoner`.

```bash
curl --fail http://127.0.0.1:8000/v1/models
```

Pass the server's base URL to each evaluation. Set `source_run_dirs` for each
round and use a fresh `run_name` for each new set of results.

```bash
uv run --no-sync python scripts/evaluators/run_closed_loop_reasoner.py paths=local \
  run_name=a2e_local_pair_split \
  'source_run_dirs=[${paths.outputs_root}/closed_loop/a2e_tutorial_nurec_1gpu,${paths.outputs_root}/closed_loop/a2e_tutorial_transfer_1gpu]' \
  server.base_url=http://127.0.0.1:8000
```

Use the corresponding `run_name` in the dashboard output path. After your
final evaluation, stop the server with Ctrl+C in its terminal.
