# Integrate a driving policy

Integrate your policy with AlpaSim first, then select its driver configuration
in this codebase. Closed-loop simulation runs through AlpaSim, and open-loop
inference uses its trajectory-model interface.

Start with the AlpaSim documentation at the revision pinned by
[`configs/alpasim_version/default.yaml`](../configs/alpasim_version/default.yaml):

- [Plugin system](https://github.com/NVlabs/alpasim/blob/0fceec9ebc917a7f910811b677739ddebbabba51/docs/PLUGIN_SYSTEM.md):
  model registration, packaged Hydra configs, and installation.
- [Tutorial: Transfuser example](https://github.com/NVlabs/alpasim/blob/0fceec9ebc917a7f910811b677739ddebbabba51/docs/TUTORIAL.md#transfuser-provisional):
  an example policy integration.
- [Tutorial: custom components](https://github.com/NVlabs/alpasim/blob/0fceec9ebc917a7f910811b677739ddebbabba51/docs/TUTORIAL.md#custom-components):
  service images and the gRPC interface for an external driver.
- [Trajectory-model interface](https://github.com/NVlabs/alpasim/blob/0fceec9ebc917a7f910811b677739ddebbabba51/src/driver/src/alpasim_driver/models/base.py):
  the exact `BaseTrajectoryModel`, `PredictionInput`, and `ModelPrediction`
  contracts.

## Implement and package the AlpaSim adapter

For a policy used in both open and closed loop, implement `BaseTrajectoryModel`.
The adapter owns model loading, preprocessing, navigation-command conversion,
and trajectory conversion. Implement the required methods and properties in the
pinned interface, including `from_config`, `predict`, `camera_ids`,
`context_length`, `output_frequency_hz`, and `_encode_command`. The open-loop
runner calls `predict_batch`; the base class provides a sequential fallback.

Return `ModelPrediction` with finite waypoint positions and rotations in the
expected rig frame. Positions use meters, rotation matrices have shape
`[K, T, 3, 3]`, and positions have shape `[K, T, 3]`, where `K` is the candidate
count. Select the driven candidate using `selected_index`. When the model uses
an explicit planning origin, populate `model_t0_us`, `pose_local_to_rig_t0`, and
`waypoint_timestamps_us` consistently. This codebase requires explicit waypoint
times when `model_t0_us` is supplied. Otherwise, it generates times from the
evaluation timestamp and `output_frequency_hz`. Reasoning text is optional.

Register the adapter and its configuration package through Python entry points:

```toml
[project.entry-points."alpasim.models"]
my_policy = "my_policy.model:MyTrajectoryModel"

[project.entry-points."alpasim.configs"]
my_policy = "my_policy.configs"
```

Ship a `driver/my_policy.yaml` config and, preferably, an
`exp/presets/my_policy.yaml` experiment preset. Configure `model.model_type` to
match the model entry point. Define the camera rig, camera names, context length,
image decoding device, output frequency, batch size, and any controller or
trajectory-optimizer settings your policy needs. Include the YAML files as
package data so they remain discoverable after installation.

AlpaSim can use a custom gRPC driver service for closed-loop simulation. For
open-loop inference in this codebase, register a Python trajectory model that
the runner can load directly.

## Install in the environments that consume the policy

The integration spans separate environments:

| Environment | Required installation |
| --- | --- |
| Prepared AlpaSim Wizard at `paths.alpasim_root` | Plugin configuration package, so Hydra can discover the driver and experiment preset. |
| Host-mode driver (`execution=host_python`) | Install the adapter and inference dependencies in `paths.alpasim_root/.venv`. If they are packaged as an AlpaSim extra, list it in `policy.host_extras` so the launcher syncs it before starting the driver. |
| Closed-loop driver container (`execution=docker` or containerized Slurm) | Model adapter, inference dependencies, and readable checkpoint assets. Rebuild the image when adding dependencies. |
| Open-loop runtime environment in this codebase | Model adapter and inference dependencies, so the model registry can instantiate the policy. |

Use an immutable model revision or checkpoint directory. Keep the same absolute
checkpoint path visible inside the driver container and to the open-loop process;
the local deployment already mounts the shared Hugging Face cache, but other
locations need explicit mounts. A different `checkpoint_path` alone does not
select a different model architecture.

For a maintained integration, add the plugin and pinned dependencies to the
relevant project environments and update
[`scripts/setup_env.py`](../scripts/setup_env.py) to prepare them and download
the required weights. The current setup prepares the shipped policies; it does
not install arbitrary plugins. It also checks the AlpaSim revision and rejects
tracked checkout edits, so account for any necessary build changes in setup
rather than relying on an edited simulator checkout. Keep the AlpaSim Python
dependency pins in [`pyproject.toml`](../pyproject.toml) compatible with the
prepared checkout.

## Select the policy in this codebase

A2E is the default policy. On Linux x86-64, add `policy=qwen_drive` to an
open-loop inference or closed-loop rollout command to select Qwen-Drive. Setup
installs the bundled Qwen-Drive plugin in the prepared AlpaSim checkout for
Wizard discovery and Docker image builds. The A2E adapter takes the pinned
Hugging Face snapshot path as its checkpoint.
[Model revisions](../configs/model_versions/default.yaml)

The public profiles in `configs/simulation/` set rollout timing and count.
Native renderer, service, and scene settings live in `configs/wizard/`.
This codebase forwards `alpasim.overrides` to the Wizard, followed by
deployment, suite, and simulation overrides, then `alpasim.extra_overrides`.
For policy runs, it sets `driver.model.checkpoint_path` from the top-level
`checkpoint_path`. Replay skips that override and records no checkpoint.
[Configuration composition](../src/halos_safe/alpasim_config.py)

Replace the default A2E experiment preset with your own. The examples below
assume the plugin and `my_policy` preset are installed, its weights are at
`/absolute/path/to/checkpoint`, and local setup and scene downloads are complete.
Use a separate `run_name` for each policy and campaign; the local default name
contains the selected policy and suite.

Preview a one-scene closed-loop launch:

```bash
uv run --no-sync halos-closed-loop \
  paths=local suite=tutorial_nurec run_name=my_policy_nominal \
  policy.name=my_policy policy.preset=my_policy \
  checkpoint_path=/absolute/path/to/checkpoint \
  'alpasim.extra_overrides=["scenes.limit_to_first_n=1"]' \
  dry_run=true
```

Remove `dry_run=true` to run it. The demo uses 80 steps with a 2.2-second
warm-up. For a population campaign, `simulation=policy` selects 199 steps with a
three-second warm-up. Check that the warm-up provides enough history for your
policy and that the suite's navigation settings are appropriate. Cluster
launches additionally need the plugin's service image, checkpoint mounts, and
deployment/topology settings available on compute nodes.

For the eight-clip smoke test, first download the recorded inputs with the
cameras your policy uses.
[Prepare recorded inputs](data-science.md#download-recorded-inputs)

```bash
uv run --no-sync python scripts/runners/run_open_loop.py \
  paths=local manifest_path=scenes/open_loop/smoke.csv \
  checkpoint_path=/absolute/path/to/checkpoint \
  'alpasim.overrides=["+exp/presets=my_policy"]' \
  'output_dir=${paths.outputs_root}/open_loop/my-policy-smoke'
```

The manifest needs `clip_id` and integer `eval_timestamp_us` columns. The
open-loop loader supplies camera histories and recorded ego poses using
`sampling.dt_s` and `sampling.history_steps`; camera history length comes from
the model's `context_length`. It currently supplies decoded CPU `uint8` RGB
images, recorded textual navigation, and a fixed `DriveCommand.STRAIGHT`, with
`route=None` and `previous_plan=None`. A policy requiring route waypoints,
derived turn commands, previous plans, additional sensors, or other input fields
needs a loader extension before this is an equivalent open-loop evaluation.
See [`pai_dataset.py`](../src/halos_safe/runners/open_loop/pai_dataset.py).

## Validate the integration and reuse the evaluation workflows

Check camera order, history coverage, command encoding, trajectory frame and
timing, and finite outputs on a recorded input before scaling up. Then run one
closed-loop scene through completion and inspect its video, `_complete` marker,
and aggregate results. Confirm that the run metadata identifies the intended
checkpoint and that the open-loop runner produces a merged `result_index.parquet`.
The closed-loop dry run checks configuration and launch construction; it does not
load the model or verify its predictions.

Completed Halos campaign directories and matching USDZ assets can be processed
by the existing
[closed-loop metrics and Halos Data Science workflow](data-science.md#run-evaluations-at-scale)
and [Halos Safety Reasoner](safety-reasoner.md). Halos Safety Reasoner does not
require the driving policy to generate reasoning text. Preserve logs, source
assets, and recorded paths so those postprocessors can reconstruct the rollout.

For paired open-loop/closed-loop datasets, use the same immutable checkpoint
path and compatible metric definitions, align scene windows and observation
coverage, and explicitly account for navigation or input differences. Supply an
immutable `checkpoint_id` to `collect_evidence.py`. Run pairing and feature
extraction separately for each policy before using another policy's tables as
X4Val auxiliary data; see the [Halos Data Science guide](data-science.md).
