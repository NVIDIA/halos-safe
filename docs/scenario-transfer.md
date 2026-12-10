# Halos Scenario Transfer

Halos Scenario Transfer is a simulation workflow that transfers hazardous
interactions captured in real-world dashcam footage into neural reconstructions
of routine driving logs. With
[pregenerated scenes](https://huggingface.co/datasets/nvidia/Halos-Scenario-Transfer),
you can compare policy behavior with and without the added hazard, helping
uncover failures in high-risk situations. To create these scenarios, Halos
Scenario Transfer combines a video diffusion model built on Cosmos 3 with an
agentic workflow that edits simulation assets. The Halos Scenario Transfer
pipeline will be released soon

## Getting Started: Test Policies in Nominal and Stress-test Scenarios:

Run Alpamayo2-Edge (A2E) in closed loop on a nominal scene and its Halos Scenario
Transfer stress-test counterpart on a local Linux workstation with one GPU.
Complete the [environment setup](../README.md#getting-started) first, including
the local paths profile and model downloads. Run all commands from the
repository root.

### 1. Download the tutorial scenes

```bash
uv run --script scripts/download_tutorial.py paths=local tables.enabled=false dry_run=true
uv run --script scripts/download_tutorial.py paths=local tables.enabled=false
```

This fetches the pinned nominal scene and its transferred cut-in counterpart.
Both are NuRec USDZ artifacts, totaling approximately **3.65 GB** before cache
reuse.

Selections are the AlpaSim CSVs under `scenes/closed_loop/`. Both the
runner and downloader read these selections through the suite configs. Dataset
revisions are pinned in `configs/suite/tutorial_*.yaml`.

The downloader writes USDZ files under `scenario_transfer_dir` and `nurec_dir`,
preserving repository paths. It verifies each file's size, SHA-256 and scene
identity, then records its local path in the dataset's `clip_catalog.csv`.
Earlier catalog entries are retained when the selection changes. At rollout
time, AlpaSim's Wizard links the selected files into
`data/nre-artifacts/all-usdzs`. The completion receipt is
`scenario_transfer_dir/tutorial-download.json`. Reruns reuse verified dataset
files and convert earlier dataset symlinks into regular USDZ files. Omit
`tables.enabled=false` to also download the prepared X4Val tables.

### 2. Run closed-loop simulations

The examples use the experimental `execution=host_python` mode, which runs
AlpaSim's Python services on the host and the NuRec renderer in Docker. The
launcher syncs the required Python packages in the prepared AlpaSim environment
once per command. Install FFmpeg for evaluation videos and C and Rust toolchains
for native Python dependencies.

Use `execution=docker` to run the AlpaSim Wizard with Docker Compose, the
default for `halos-closed-loop`. Allow about 30 minutes for the first run to
pull or build the images. For cluster runs, see
[Slurm deployments](#slurm-deployments).
[AlpaSim Docker Compose instructions](https://github.com/NVlabs/alpasim/blob/0fceec9ebc917a7f910811b677739ddebbabba51/docs/TUTORIAL.md#running-with-docker-compose)

Choose a scene CSV or native catalog with `suite` and set rollout timing and
count with `simulation`. [Suite presets](../configs/suite/) ·
[Simulation presets](../configs/simulation/)

Both demo suites default to `simulation=stress_test`. Each rollout lasts 80
steps (8 seconds at the default 100 ms interval), including a 2.2-second
recorded warm-up and 5.8 seconds under policy control. Replay shares the same
80-step duration. Override `simulation.n_sim_steps` or
`simulation.force_gt_duration_us` to change that protocol.

Closed-loop runs enable Harmonizer by default and load the pinned weights from
the Hugging Face cache. To use another copy, pass
`models.harmonizer.checkpoint_path=/absolute/path/to/harmonizer_nontemporal.pt`.
[Renderer image configuration](../configs/wizard/renderer/harmonizer.yaml) ·
[Model revisions](../configs/model_versions/default.yaml)

Both policies default to AlpaSim's anonymized V5 recorded navigation, mounted at
`/mnt/route` by the built-in navigation preset. A policy that drives beyond the
region of recorded navigation receives the “Continue straight” command. Missing
navigation records make a scene invalid. To use geometry-based navigation
explicitly, add
`'alpasim.extra_overrides=["nav_instruction=geometry","runtime.simulation_config.route_generator_type=MAP"]'`
to both sides of the comparison. This derives instructions from a map-extended
route and changes the navigation protocol.

Add `dry_run=true` to validate the AlpaSim configuration and preview the
campaign launch, including the package sync command in host mode.

#### Run the scene pair

Run the nominal scene:

```bash
uv run --no-sync halos-closed-loop paths=local execution=host_python \
  suite=tutorial_nurec simulation=stress_test \
  'run_name=${policy.name}_tutorial_nurec_1gpu'
```

Then run its Halos Scenario Transfer counterpart:

```bash
uv run --no-sync halos-closed-loop paths=local execution=host_python \
  suite=tutorial_transfer simulation=stress_test \
  'run_name=${policy.name}_tutorial_transfer_1gpu'
```

A2E is the default. On Linux x86-64, append `policy=qwen_drive` to either command
to run the same scene with Qwen-Drive. Its output directory starts with
`qwen_drive_`. Allow time for GPU kernel compilation on first use.

The policy cameras use 30 ms exposures. Both runs use source clip
`5b5f9d86-b5c3-4612-bdc5-c1d877e0ae20`. The nominal scene uses artifact
`d4c6c9c2-dce9-4d58-b58e-aafb359ef98d`. The transferred cut-in uses artifact
`ea8beb4e-d7c2-524a-b5cb-c641aa128322`.
The nominal scene's first exposure opens 3.878009 seconds into its recording,
at the edit's first rig timestamp. The edited CSV sets `event_t0_us=30000`,
so its first exposure also opens at that timestamp and closes 30 ms later.
Both versions therefore have matching exposure times, policy handoff times,
and 8-second simulation windows. Explicit timestamps use AlpaSim's supported
render-start path; recorded camera timestamps do not shift the edited run.

#### Replay the recorded trajectory

Use `simulation=replay` with a fresh `run_name` to render the recorded ego
trajectory. Replay starts only the runtime and renderer and skips policy weight
loading. To replay the nominal scene, select `suite=tutorial_nurec`.

```bash
uv run --no-sync halos-closed-loop paths=local execution=host_python \
  simulation=replay suite=tutorial_transfer run_name=transfer_host_replay
```

To reuse an existing NuRec renderer with `execution=host_python`, pass
`'alpasim.extra_overrides=["+wizard.external_services.renderer=[\"127.0.0.1:7000\"]"]'`.
The renderer must be able to read the staged USDZ files at the same absolute
paths as the host runtime.

#### Run the extended scene set

The extended catalog contains 16 Halos Scenario Transfer scenes from 15 source
recordings and their 15 nominal counterparts. Two transferred scenes share a
nominal counterpart, so join the CSVs by `clip_id`.
[NVIDIA Physical AI NuRec Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)

Download the extended selection (approximately 56.09 GB before cache reuse).

```bash
uv run --script scripts/download_tutorial.py paths=local tables.enabled=false \
  tutorial_suites.nurec.csv_path=scenes/closed_loop/tutorial_nurec.csv \
  tutorial_suites.transfer.csv_path=scenes/closed_loop/tutorial_transfer.csv
```

The extended CSVs use the same alignment for all 16 transferred scenes and
their nominal counterparts.
Their recording lengths are 8.13 or 8.53 seconds, so the common 8-second window
fits after the first 30 ms exposure.

Run the 15 nominal scenes and all 16 transfer edits with the same timing.

```bash
uv run --no-sync halos-closed-loop paths=local execution=host_python \
  suite=tutorial_nurec suite.csv_path=scenes/closed_loop/tutorial_nurec.csv \
  simulation=stress_test run_name=nominal_all

uv run --no-sync halos-closed-loop paths=local execution=host_python \
  suite=tutorial_transfer suite.csv_path=scenes/closed_loop/tutorial_transfer.csv \
  simulation=stress_test run_name=transfer_all
```

AlpaSim accepts one artifact per source clip in a campaign, so the launcher
splits the transferred set into two campaigns. It puts the first edit of each of
the 15 source clips in `transfer_all/part-00/` and the shared clip's second edit
in `transfer_all/part-01/`. All selected time windows for an artifact stay
together. Clip exclusions and `scenes.limit_to_first_n` apply to the whole
selection. A selection that fits in one campaign uses the ordinary run
directory. Add `dry_run=true` to preview the split.

Local and current-allocation Slurm launches run the parts in order. Submitted
Slurm runs use one array per part, each with its own `launch.json`, job ID, and
AlpaSim recovery directory. Each part uses up to `launch.array_size` tasks,
capped at its selected suite row count. The parent `campaigns.json` lists the
parts. Once every part has finished, pass the parent directory in
`source_run_dirs` to evaluate all its rollouts with closed-loop metrics or Halos
Safety Reasoner. To compare both sets, pass the `nominal_all` and `transfer_all`
run directories together.

`alpasim.extra_overrides` forwards AlpaSim Hydra overrides after the experiment,
deployment, suite, and simulation presets.

#### Find the output files

The one-scene examples write to these directories under
`${paths.outputs_root}/closed_loop/`.

| Suite | Run directory |
| --- | --- |
| `tutorial_nurec` | `a2e_tutorial_nurec_1gpu` |
| `tutorial_transfer` | `a2e_tutorial_transfer_1gpu` |

Each campaign directory contains the configurations for this codebase and
AlpaSim, `launch.json`, and an `alpasim/` directory for logs and results.
Completion produces `alpasim/aggregate/results-summary.json` in that campaign.
Set `run_name=another_name` for a fresh run and use that name when evaluating
the logs.

### 3. Evaluate the logs

Process the completed AlpaSim logs to inspect safety decisions and explanations
for both runs. Finish the simulations before starting the server so GPU memory
is available for inference. [Halos Safety Reasoner guide](safety-reasoner.md)

## Slurm deployments

Pass `execution=slurm` for every closed-loop Slurm run. For submission, set
`alpasim.deploy`, `alpasim.topology`, `launch.slurm.account`, and
`launch.slurm.partition` for your site and give the run a `run_name`.

When running on a node already allocated by Slurm, set
`launch.use_current_allocation=true` with a `SLURM` or `SLURM_ENROOT` AlpaSim
deployment and `launch.array_size=1`. The runner then starts AlpaSim within that
allocation and records its job ID. Site-specific Enroot image caches, FUSE tools,
and registry credentials must also be configured in the AlpaSim deployment.

For Qwen on Slurm, publish or import the image built from the prepared AlpaSim
checkout before submitting. The Qwen preset uses `halos-qwen-drive:0fceec9-1`
with the deployment's registry prefix. Make the pinned Hugging Face snapshot
available at the configured checkpoint path inside the driver container.

## Troubleshooting an existing Wizard cache

After rerunning the downloader, an old
Wizard cache entry can still point to an extensionless Hub blob. Check
`readlink -f <alpasim_root>/data/nre-artifacts/all-usdzs/<uuid>.usdz` for an
affected scene. A valid entry resolves to a `.usdz` and refers to the same file
as the catalog path (`test <cache-entry> -ef <catalog-path>`). If either check
fails, while rollouts are stopped, move that UUID's cache entry and the
`.complete` marker of each `scenesets/` directory containing it to a backup
directory. The next rollout rebuilds those entries from the catalog.
