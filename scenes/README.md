# Evaluation scene selections

Run evaluation commands from the repository root. The scene lists live here;
datasets, reconstructed assets, model weights, and evaluation outputs live at the
locations in your paths profile.

## Open loop

`open_loop/pai_av_test.csv` is the default manifest for `configs/eval/open_loop.yaml`.
It defines a PAI-AV clip selection with split-membership flags and an observation
schedule starting 3 seconds into the recording and continuing at 1-second intervals:

- 29,451 distinct clips and 206,157 evaluation rows.
- Seven timestamps per clip: 3, 4, 5, 6, 7, 8, and 9 seconds.
- `clip_id`: bare clip UUID, without `clipgt-`.
- `eval_timestamp_us`: clip-relative evaluation time in integer microseconds.
- `in_public_2604`, `in_pai_clipgt_test`: dataset split-membership flags. The
  default runner evaluates every row; these flags do not filter the manifest.

The manifest excludes clip `8994ca21-19c4-4988-86b7-8650a82e6e92` because a gap
in the left cross-camera stream repeats a history frame at the 3-second
observation.

The checked-in CSV defines the complete selection and observation schedule.
Its payload is stored in Git LFS to satisfy the repository's file-size limit.
If your checkout contains an LFS pointer, fetch the CSV from the repository root:

```bash
git lfs pull --include='scenes/open_loop/pai_av_test.csv' --exclude=''
```

Download the recorded data for the selected clips before launching inference.
[Prepare recorded inputs](../docs/data-science.md#download-recorded-inputs) For
a different selection or observation schedule, save another CSV in `open_loop/`
with `clip_id,eval_timestamp_us` and override `manifest_path`.

See the [evaluation workflow](../docs/data-science.md#run-evaluations-at-scale)
for inference, metrics, distributed merges, pairing, and feature extraction.

The OL schedule is approximate relative to closed-loop handover: OL timestamps
are measured from recording start, while the configured CL warm-up is measured from
render start (the first camera shutter-close timestamp for `AUTO` scenes). In four
inspected nominal tutorial assets, render starts about 32–48 ms after recording
start. We retain the fixed 3–9 second OL schedule and accept this small offset.
Explicitly offset scene windows can have larger differences and should be
considered separately when choosing a population.

## Closed loop

The [closed-loop Slurm example](../docs/data-science.md#2-collect-closed-loop-ttc-targets)
selects `suite=native` to run AlpaSim's `public_2604` suite (1,606 nominal
scenes). The A2E preset uses the recorded navigation shipped with the pinned
AlpaSim checkout. To run another native suite, set `suite.id` and verify that
recorded route indices are available for its clips.

The default suites use `closed_loop/demo_nurec.csv` and
`closed_loop/demo_transfer.csv` for the nominal and transferred demo scenes.
The extended `closed_loop/tutorial_transfer.csv` contains 16 transferred scenes
from 15 source clips. `closed_loop/tutorial_nurec.csv` contains their 15 nominal
counterparts. Match by `clip_id`. Both downloads and runs select their CSVs
through `configs/suite/`.

All scene CSVs use AlpaSim's `clip_id,uuid,event_t0_us` schema. In the
tutorial suites, a numeric `event_t0_us` is the first shutter-close offset
from the asset's first rig pose. The suite adds the selected warm-up using
AlpaSim's `t0_offset_us` to derive the handoff time. Nominal offsets place
the first 30 ms exposure at each edit's absolute start, recorded in
`closed_loop/tutorial_windows.csv`.

Transfer edits explicitly use `event_t0_us=30000`, so their first 30 ms
exposure also opens at the edit's absolute start. Both sides of the comparison
use the same start, handoff and duration, independently of the first recorded
camera frame. `simulation=stress_test` and `simulation=replay` share 80 steps
(8 seconds at the default 100 ms interval). Stress tests include a 2.2-second
warm-up and 5.8 seconds under policy control. The population walkthrough
selects `simulation=policy` for 199 steps with a 3-second warm-up.

Add further closed-loop CSVs under `closed_loop/` and select them with
`suite.csv_path=scenes/closed_loop/YOUR_SELECTION.csv`, along with a matching
artifact catalog. See the [Halos Scenario Transfer guide](../docs/scenario-transfer.md).
