# Halos Data Science

[Halos Data Science](https://github.com/NVlabs/halos-data-science) provides
statistical workflows for evaluating autonomous driving policies, focused on
combining diverse sources of validation evidence into high precision performance
estimates.

## Estimate policy metrics with X4Val

In this codebase, we use the [X4Val](https://github.com/NVlabs/x4val) package,
part of Halos Data Science, which provides algorithms to estimate confidence
intervals for the mean value of a metric, leveraging auxiliary data to improve
precision.

It can be used to combine expensive real-world validation tests with cheaper
signals from simulation. In this codebase, we illustrate the concept with
closed-loop simulation standing in for expensive real-world measurements, and
open-loop measurements standing in for cheaper validation evidence.

Any signal in the cheaper measurements that is correlated with the expensive
metric of interest can help improve the precision of an estimate, so long as
both measurements are sampled for the same policy operating under the same
distribution of conditions. See the
[X4Val paper](https://arxiv.org/abs/2606.05159) for more technical details.

Complete the [environment setup](../README.md), which includes the Halos Data Science
dependencies, then run all commands from the repository root.

### Run the prepared example on CPU

For this example, the following commands complete setup on Linux using uv 0.11.2
or newer, Git, and Git LFS. They install the Halos Data Science dependencies and
fetch seven prepared tables (16 MB).

```bash
cp -n configs/paths/example.yaml configs/paths/local.yaml
uv sync --frozen --no-dev --inexact --extra data-science
uv run --script scripts/download_tutorial.py paths=local scenes=false
```

The downloader verifies the tables and writes them under
`paths.tutorial_data_root` (default `data/tutorial`). Give each estimate a **new
output directory**, including reruns. For a first result, use the two scalar
controls, mean open-loop TTC and minimum 6.4-second clearance.

```bash
uv run --no-sync python scripts/data_science/estimate.py paths=local method=control_variates \
  'dataset_dir=${paths.tutorial_data_root}/a2e/nominal' \
  'output_dir=${paths.outputs_root}/analysis/a2e-controls'
```

Look for the estimate under `control_variates` in `results.json`.

Fit the X4Val neural estimator on the same tables with the following command.

```bash
uv run --no-sync python scripts/data_science/estimate.py paths=local \
  'dataset_dir=${paths.tutorial_data_root}/a2e/nominal' \
  'output_dir=${paths.outputs_root}/analysis/a2e-x4val'
```

### Collect Validation Evidence

Each target dataset contains `pairs.parquet` (closed-loop targets and open-loop
features) and `unpaired_open_loop.parquet` (additional open-loop features). For
data from your own runs, follow the
[evaluation workflow](#run-evaluations-at-scale).

Both tables need `clip_id`, `timestamp_us`, and the selected scalar or vector
feature columns. Paired rows also need `pair_id`, `scene_window_id`, and the
selected scalar target. X4Val defaults to `closed_loop_ttc` and uses the scenario
embedding, egomotion, mean open-loop TTC, and minimum 6.4-second clearance on their
recorded scales. [X4Val configuration](../configs/method/x4val.yaml)

Each of the three default backbones has two hidden layers of 128 units, a 25%
inner validation split, and early stopping with patience three (up to 15
fine-tuning epochs). With auxiliary policies, it first pretrains on their labels
for up to 20 epochs; single-policy runs skip pretraining. The pinned learner
normalizes the target separately and returns predictions in the original target
units.

The extraction config defines the target as minimum post-handover constant-velocity
TTC, clipped to [0, 10] seconds per rollout. The open-loop TTC input is mean hindsight
TTC, clipped to the same bounds before averaging observations. Positive infinity
(no predicted contact) becomes 10; missing values remain missing and must be
investigated before estimation. This estimates mean capped TTC, not collision
probability. Higher TTC means more time before predicted contact.

Repeated rollouts are averaged per scene window and must have identical inputs.
Select one scene window per clip. Targets and selected features must be finite,
and each vector column must have a consistent width across datasets. Missing
target rows cause an error rather than silently changing the population.
Paired clips are excluded from the unused open-loop population and counted in
the report. At least two unused clips and two paired scenes per fold are required
(eight paired scenes for four folds without an inner validation split). The
default inner validation split requires additional paired scenes so each training
stage has at least two inner training and two validation rows.
Direct control variates requires at least two paired and two unused scenes to
estimate variance. Fitting weights also requires an invertible paired control
covariance matrix. With the two tutorial controls, that takes at least three
paired scenes with noncollinear (TTC, clearance) values.

### Use auxiliary data

The prepared target and historical-policy tables use the same 64-component PCA
projection. Feature extraction from new runs produces 4,096-component
embeddings. To combine new target and auxiliary runs, extract all their features
using the same checkpoint and representation. Combining new data with the
prepared tables requires the original fitted projection, which is external to
this release.

This example uses the two prepared historical policies during training.

```bash
uv run --no-sync python scripts/data_science/estimate.py paths=local \
  'dataset_dir=${paths.tutorial_data_root}/a2e/nominal' \
  'auxiliary_dataset_dirs=[${paths.tutorial_data_root}/older-policy-b,${paths.tutorial_data_root}/older-policy-c]' \
  'output_dir=${paths.outputs_root}/analysis/a2e-historical'
```

Auxiliary directories need only `pairs.parquet`. The estimate remains for the
target policy. Every fold can train on all supplied auxiliary clips, including
clips that also occur in the target data. All inputs must use compatible
features, targets, and scoring settings.

For GPU training, add `method.learning_algorithm.device=cuda` to an X4Val
command and choose a fresh output directory.

The neural learner needs at least two examples per variance-loss batch,
including the last batch. Adjust
`method.learning_algorithm.dl_kwargs.batch_size` for your dataset. Each training
stage's inner training and validation split must also contain at least two rows
when validation is enabled.

Each Hydra method group supplies an estimator `_target_`. The runner calls
`estimate_mean` on the selected estimator after reading the feature dimensions.
The three backbones share training and validation clips and use Torch seeds 42,
43, and 44 for initialization and minibatch shuffling. Their predictions are
averaged per scene before the X4Val correction. Set
`'method.learning_algorithm.initialization_seeds=[42]'` to train one backbone
per fold.

Geographic transfer requires prefiltered directories: for example, use German
paired and unused scenes as the target dataset and US paired scenes as auxiliary
training data. Automatic geography filtering is not implemented.

### Read the results

The command prints and writes `results.json`
with the selected estimator and same-scene Monte Carlo means, normal confidence
intervals, mean variances, variance reduction, and projected total/additional MC
scene counts.
The report records input SHA-256 fingerprints and the number of model inputs
(zero for direct controls). The resolved `config.yaml` records all settings,
including the number of folds for X4Val.
The selected result is under `x4val` or `control_variates`, identified by `method`.
The projected total scene count is named
`mc_scenes_for_x4val_precision` or `mc_scenes_for_control_variates_precision`.

The projected MC scene count is `ceil(n * MC_mean_variance / estimator_mean_variance)`.
Additional scenes are that count minus `n`, floored at zero. Counts refer to
independent scene means using the same rollout-repeat protocol, not raw rollouts.
Negative variance reduction is retained. Zero estimated corrected-mean variance with
positive MC variance is represented as requiring unbounded MC samples.

These projections use observed variance and do not promise savings. Confidence
bounds use the pinned release's pooled plug-in variance; clip separation alone
does not establish representative sampling or independence between sessions.
This integration uses X4Val's learner and estimator APIs.

## Run evaluations at scale

Build validation evidence for an estimate of mean closed-loop time to collision
(TTC). Run open-loop inference across your target population and closed-loop
simulation on a representative subset. X4Val learns how the open-loop signals
relate to closed-loop TTC on the paired subset, then uses the remaining
open-loop evidence to improve precision.

Complete the
[GPU environment setup](../README.md#2-prepare-environments-and-model-weights)
before running simulation and inference. Use Slurm for both evaluation
campaigns. The examples use A2E and `paths=local`. Run the commands from the
repository root and keep Hydra path arguments single-quoted so Bash passes the
interpolations through.

### 1. Prepare the campaign inputs

Copy the example profiles if you haven't created them yet.

```bash
cp -n configs/paths/example.yaml configs/paths/local.yaml
cp -n configs/launch/default.yaml configs/launch/local.yaml
```

Set `data_root` in `configs/paths/local.yaml` to a shared directory. In
`configs/launch/local.yaml`, set `account`, `resources.partition` for GPU
inference, `merge.partition` for CPU scoring and merges, and `container.image`
for Pyxis. In `container.mounts`, add `host_path:container_path` entries for
the data, outputs, AlpaSim checkout, and Hugging Face cache, keeping the
absolute paths the same inside the containers. Set `HF_HOME` to the shared
cache populated during setup. The worker and merge image needs `uv`, a
compatible Python runtime, and access to the pinned package sources for
environment setup. The jobs load model weights from the shared cache.
[Launch settings](../configs/launch/default.yaml)

1. **Select the closed-loop subset.** This walkthrough uses AlpaSim's built-in
   `public_2604` suite of 1,606 nominal scenes. For a custom subset, choose one
   nominal scene window per clip and save a CSV as
   `scenes/closed_loop/evaluation_nurec.csv` with columns
   `clip_id,uuid,event_t0_us`. Use `AUTO` for the first recorded camera frame or
   specify the first shutter-close offset in microseconds from the asset's
   recording start. Put the custom suite's USDZ files and `clip_catalog.csv`
   under `paths.nurec_dir`. Keep stress-test scenes separate unless their
   sampling design is part of the target population.
   [Example scene CSV](../scenes/closed_loop/tutorial_nurec.csv)

2. **Select the open-loop population.** Include every clip in the closed-loop
   subset and additional clips from the same population. The default
   `scenes/open_loop/pai_av_test.csv` covers 29,451 clips, including all 1,606
   `public_2604` clips. It samples each clip at 3 through 9 seconds in one-second
   increments. The first observation roughly aligns with default policy
   handover. For a custom selection, prepare a CSV with
   bare clip UUIDs in `clip_id` and integer clip-relative microseconds in
   `eval_timestamp_us`. Pass it as `manifest_path` in step 3.
   Choose observations within each paired recording window, with enough camera
   and ego history for inference and future obstacle labels for scoring.
   [Scene selections and timing](../scenes/README.md#open-loop)

#### Download recorded inputs

Accept the recorded dataset’s access terms and authenticate with Hugging Face.
Its camera and label files come in chunks shared by multiple clips. The SDK
places them under `paths.pai_av_dataset_dir` and prompts before large downloads.
[PhysicalAI AV dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)

This example fetches the six A2E cameras, egomotion, navigation, and scoring
inputs for the eight clips in the smoke manifest. Set `PAI_DIR` to the directory
in your paths profile.

```bash
PAI_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/halos-safe/physical_ai_av"
MANIFEST=scenes/open_loop/smoke.csv
uv run --no-sync python -c '
import sys
import pandas as pd
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from physical_ai_av import PhysicalAIAVDatasetInterface

dataset = PhysicalAIAVDatasetInterface(local_dir=sys.argv[1])
clips = pd.read_csv(sys.argv[2])["clip_id"].unique().tolist()
dataset.download_file("navigation/navigation.parquet")
dataset.download_clip_features(clips, [*Alpamayo2EdgeModel.CAMERA_IDS, "egomotion", "obstacle.offline", "vehicle_dimensions"])
' "$PAI_DIR" "$MANIFEST"
```

The SDK also retrieves `features.csv`, `clip_index.parquet`, and
`metadata/feature_presence.parquet` for the local reader. To prepare the full
population, fetch the manifest with Git LFS and repeat the download above with
`MANIFEST=scenes/open_loop/pai_av_test.csv`. Keep the policy checkpoint,
observation schedule, rollout repeats, and scoring settings fixed across the
campaign.

```bash
git lfs pull --include='scenes/open_loop/pai_av_test.csv' --exclude=''
```

### 2. Collect closed-loop TTC targets

Submit the built-in `public_2604` suite through AlpaSim's Slurm launcher. Replace
the deployment, account, partition, and QoS placeholders with your cluster
settings. The deployment needs access to the scene assets and model cache.
The example uses one GPU per array element. Set `simulation=policy` for one
199-step rollout per scene with a three-second recorded-trajectory warm-up.

```bash
uv run --no-sync halos-closed-loop execution=slurm paths=local suite=native simulation=policy \
  run_name=a2e_cl_population \
  alpasim.deploy=YOUR_DEPLOYMENT alpasim.topology=1gpu \
  launch.slurm.account=YOUR_ACCOUNT launch.slurm.partition=YOUR_GPU_PARTITION \
  launch.slurm.qos=YOUR_QOS launch.array_size=8 launch.max_parallel=8
```

For a custom CSV from step 1, replace `suite=native` with
`suite=tutorial_nurec suite.csv_path=scenes/closed_loop/evaluation_nurec.csv`.
Make the CSV and its assets visible to the compute nodes. If you change
`alpasim.topology`, set `alpasim.gpus_per_node` to match it.

After the campaign finishes, check `alpasim/aggregate/results-summary.json` for
scene failures. Then submit CPU scoring for the completed rollouts. Keep the
ASL logs and matching USDZ cache available so the workers can compute minimum
post-handover constant-velocity TTC per rollout. Set `usdz_dir` if your
deployment uses a different scene cache.

```bash
uv run --no-sync python scripts/slurm/submit_array_job.py \
  --config-name eval/closed_loop_metrics paths=local launch=local \
  run_name=a2e_cl_ttc \
  'source_run_dirs=[${paths.outputs_root}/closed_loop/a2e_cl_population]' \
  'output_dir=${paths.outputs_root}/metrics/${run_name}' \
  'launch.resources.partition=${launch.merge.partition}' \
  launch.array_size=32
```

Wait for the metric merge to publish
`metrics/a2e_cl_ttc/result_index.parquet` under `paths.outputs_root`.

### 3. Collect open-loop measurements

Submit the inference array over the full manifest with the same pinned A2E
checkpoint as in step 2. The example uses one GPU worker per array element and
runs up to 16 elements concurrently.

```bash
uv run --no-sync python scripts/slurm/submit_array_job.py \
  --config-name eval/open_loop paths=local launch=local \
  run_name=a2e_ol_population manifest_path=scenes/open_loop/pai_av_test.csv \
  'output_dir=${paths.outputs_root}/open_loop/${run_name}' \
  launch.array_size=64 launch.max_parallel=16 launch.ranks_per_array_element=1 \
  launch.resources.time=04:00:00
```

For a smaller deployment check, run the inference command with
`run_name=a2e_ol_smoke`, `manifest_path=scenes/open_loop/smoke.csv`, and
`launch.array_size=2 launch.max_parallel=2`. This manifest covers eight clips.

Wait for the inference merge to succeed, then submit CPU scoring for hindsight
TTC and clearance. To submit scoring earlier, add
`launch.dependency=afterok:INFERENCE_MERGE_JOB_ID` using the merge job ID printed
by the launcher.

```bash
uv run --no-sync python scripts/slurm/submit_array_job.py \
  --config-name eval/open_loop_metrics paths=local launch=local \
  run_name=a2e_ol_ttc \
  'source_output_dir=${paths.outputs_root}/open_loop/a2e_ol_population' \
  'output_dir=${paths.outputs_root}/metrics/${run_name}' \
  'launch.resources.partition=${launch.merge.partition}' \
  launch.array_size=64 launch.max_parallel=16
```

Wait for the metric merge to publish
`metrics/a2e_ol_ttc/result_index.parquet` under `paths.outputs_root`.

To evaluate another compatible checkpoint, set `checkpoint_path` to the same
absolute path in both simulation and inference. Use fresh run names and make
the checkpoint available inside both containers.

On Linux x86-64, you can run a separate Qwen-Drive campaign by passing
`policy=qwen_drive` to both simulation and inference. For closed-loop runs,
publish or import the driver image built from the prepared AlpaSim checkout.
This codebase's Qwen-Drive preset expects `halos-qwen-drive:0fceec9-1` under
your deployment's registry prefix. The `0fceec9` part of the tag is the short
form of the pinned AlpaSim Git commit. Make the separately pinned Qwen-Drive
checkpoint available inside the container. Qwen-Drive receives the straight
driving command for recorded observations and route-derived commands in
simulation.
[Qwen-Drive preset](../plugins/qwen_drive/src/halos_qwen_drive/configs/exp/presets/qwen_drive.yaml)

### 4. Pair measurements and extract estimation features

#### Pair the closed-loop and open-loop measurements

Once both metric merges succeed, pass their output directories to the evidence
collector. It checks checkpoint and metric compatibility, matches each rollout
to open-loop observations in its recording window, and saves unused observations
separately. Replace `YOUR_CHECKPOINT_REVISION` with the exact A2E revision used
for both runs. [Model revisions](../configs/model_versions/default.yaml)

```bash
uv run --no-sync python scripts/data_science/collect_evidence.py \
  paths=local \
  checkpoint_id=a2e-YOUR_CHECKPOINT_REVISION \
  'open_loop_dirs=[${paths.outputs_root}/metrics/a2e_ol_ttc]' \
  'closed_loop_dirs=[${paths.outputs_root}/metrics/a2e_cl_ttc]' \
  'output_dir=${paths.outputs_root}/datasets/a2e-measurements'
```

Open `datasets/a2e-measurements/pairing_report.json` and compare the paired
rollouts and open-loop-only clip counts with your planned selection. Check
unmatched rollouts, simulation failures, and missing TTC summaries before
building the feature tables.

#### Generate scenario embeddings

You can use an existing indexed embedding store covering the selected clips
and observation times. To build one, create a manifest from the first
open-loop timestamp in each row of both measurement tables. Set
`HALOS_OUTPUTS` to match `paths.outputs_root` if you customized it.

```bash
HALOS_OUTPUTS="${XDG_DATA_HOME:-$HOME/.local/share}/halos-safe/outputs"

uv run --no-sync python - "$HALOS_OUTPUTS/datasets" <<'PYTHON'
import sys
from pathlib import Path

import pandas as pd

datasets_dir = Path(sys.argv[1])
measurements_dir = datasets_dir / "a2e-measurements"
tables = ("pairs.parquet", "unpaired_open_loop.parquet")
columns = ["clip_id", "metric_timestamps_us"]
rows = pd.concat(
    [pd.read_parquet(measurements_dir / table, columns=columns) for table in tables],
    ignore_index=True,
)
rows["eval_timestamp_us"] = rows["metric_timestamps_us"].map(lambda times: int(times[0]))
manifest = rows[["clip_id", "eval_timestamp_us"]].drop_duplicates()
manifest.to_csv(datasets_dir / "a2e-embedding-manifest.csv", index=False)
PYTHON

uv run --no-sync python scripts/data_science/extract_reasoner_embeddings.py paths=local \
  run_name=reasoner_population \
  manifest_path="$HALOS_OUTPUTS/datasets/a2e-embedding-manifest.csv"
```

The extractor uses one GPU to encode recorded frames at or before each
reference time into 4,096-component Halos Safety Reasoner embeddings. It
writes the indexed store under `outputs/embeddings/reasoner_population`.
For distributed extraction, use `scripts/slurm/submit_array_job.py` with
`--config-name eval/reasoner_embeddings` and wait for the merge to publish
`clip_index.parquet`.

#### Write the feature tables

Point feature extraction to the paired measurement snapshot and the indexed
embedding store. Use a fresh output directory.

```bash
uv run --no-sync python scripts/data_science/extract_features.py paths=local \
  'dataset_dir=${paths.outputs_root}/datasets/a2e-measurements' \
  'paths.embeddings_dir=${paths.outputs_root}/embeddings/reasoner_population' \
  'output_dir=${paths.outputs_root}/datasets/a2e-features'
```

The extractor caps the closed-loop TTC target at 10 seconds and computes mean
open-loop hindsight TTC and minimum 6.4-second clearance. It selects the latest
embedding whose context ends at or before the first open-loop observation,
within one second by default. Egomotion uses the latest recorded speed and
longitudinal and lateral acceleration at or before the last observation. Both
features record their actual context bounds.

The `a2e-features` directory contains the tables X4Val reads.

| File | Evidence |
| --- | --- |
| `pairs.parquet` | Closed-loop TTC targets and corresponding open-loop features |
| `unpaired_open_loop.parquet` | Unused open-loop features. Estimation excludes clips already in the paired set. |

### 5. Estimate from the collected evidence

Check that the target and selected features are finite and that the dataset
meets the estimator's sample requirements. Pass the feature directory as
`dataset_dir`. [Evidence requirements](#collect-validation-evidence)

```bash
uv run --no-sync python scripts/data_science/estimate.py paths=local \
  'dataset_dir=${paths.outputs_root}/datasets/a2e-features' \
  'output_dir=${paths.outputs_root}/analysis/a2e-population-ttc'
```

For auxiliary evidence, repeat the workflow per historical policy or region with
compatible scoring and feature definitions. Select geographic subsets before
estimation and pass the auxiliary feature directories in
`auxiliary_dataset_dirs`. This walkthrough uses full-width embeddings. The
prepared tables use a 64-component PCA projection fitted on held-out clips. See
[Use auxiliary data](#use-auxiliary-data) before combining datasets.

### Inspect and resume Slurm jobs

- **Preview a launch.** Append `--cfg job --resolve` to inspect the resolved
  configuration. For closed-loop campaigns, `dry_run=true` prints the
  submission command. For inference and metric arrays, `launch.dry_run=true`
  writes the launch files under `paths.outputs_root/slurm/<run_name>` for
  inspection. Use a fresh run name when you submit the array.
- **Find jobs and logs.** The array launcher records the worker and merge job
  IDs in `launch.json` under the launch directory. Keep the indexed metric
  shards and shared inputs available through evidence collection.
- **Resume inference or scoring.** Submit with a fresh launch name,
  `runtime.resume=true`, and the original inputs, output directory, and worker
  count. Keep `launch.array_size × launch.ranks_per_array_element` the same.
