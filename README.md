# NVIDIA Halos SAFE

NVIDIA Halos SAFE (Safety Assurance Framework for Evaluation) is a safety
evaluation framework that accelerates autonomous vehicle validation with
simulation-based NCAP, DCAS, and SOTIF test suites. It evaluates driving
performance and simulation credibility separately, producing evidence to support
AV testing and certification.

[Technical Brief](https://docs.nvidia.com/halos-safe/technical-brief/introduction) ·
[Halos Overview](https://www.nvidia.com/en-us/ai-trust-center/halos/autonomous-vehicles/)

![NVIDIA Halos SAFE](images/halos_safe.png)

This repository provides a demonstration of the Halos SAFE open models and workflows:

| Resource | Role | Start here |
| :--- | :--- | :--- |
| Halos Scenario Transfer | Data Foundation / Scenario Augmentation. Use pregenerated hazardous scene variants to compare a driving policy’s behavior. The generation pipeline is separate from the dataset. | [Dataset](https://huggingface.co/datasets/nvidia/Halos-Scenario-Transfer) |
| Halos Safety Reasoner | Evaluation & Analysis / KPI Analyzers. Analyze driving videos and logs to explain potentially unsafe behavior and prioritize events for human review. | [Model](https://huggingface.co/nvidia/Halos-Safety-Reasoner) |
| Halos Data Science | Evaluation & Analysis. Combine limited target-policy tests with auxiliary simulation or prior validation data to estimate performance and uncertainty. | [GitHub](https://github.com/NVlabs/halos-data-science) |

This demonstration builds on the Alpamayo Open Platform for

- **Driving policies**:
  [NVIDIA Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) is the
  primary end-to-end driving policy under test.
- **Driving data**:
  [NVIDIA Physical AI Open Datasets](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
  for autonomous vehicles provide recorded driving data. The
  [NVIDIA Physical AI NuRec Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
  provides reconstructed scenes packaged as USDZ assets for closed-loop
  simulation.
- **Simulation**: [NVIDIA AlpaSim](https://github.com/NVlabs/alpasim) runs the
  driving policy in closed-loop: the policy receives observations, chooses
  actions, and influences the subsequent simulated timesteps.

## Getting Started

Run and evaluate driving policies with AlpaSim, Halos Scenario Transfer,
Halos Safety Reasoner, and Halos Data Science. The Python package is `halos_safe`.
Follow the setup below, then choose a workflow guide.

<sub>**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses
or interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for verifying
the security, integrity and suitability of any retrieved materials for your
specific use case. This software is provided "AS IS", without warranty of any
kind. The author makes no representations or warranties regarding any retrieved
materials, and assumes no liability for any losses, damages, liabilities or
legal consequences from your use or inability to use this software or any
retrieved materials. Use this software and the retrieved materials at your own
risk.</sub>

### Hardware requirements

Use a workstation with at least one NVIDIA GPU for local simulation and Halos
Safety Reasoner evaluation. A2E was tested on an H100 (80 GB). Its model card
recommends 16 GB for single-sample policy inference. Closed-loop runs also need
memory for rendering.
[A2E hardware measurements](https://huggingface.co/nvidia/Alpamayo2-Edge#inference)
· [Supported NuRec GPUs](https://docs.nvidia.com/nurec/basics/hardware.html)

For a CPU-only first run, use the prepared X4Val tables (16 MB) and the Halos
Data Science environment.
[CPU setup and example](docs/data-science.md#run-the-prepared-example-on-cpu)

### Software dependencies

The local simulation workflow requires the following software.

- Linux
- uv 0.11.2 or newer
- Git and Git LFS
- Docker with NVIDIA GPU access

Closed-loop simulation additionally requires NVIDIA driver R580 or newer for
the NuRec renderer. Check your driver version with `nvidia-smi`. If you use
`execution=host_python`, also install FFmpeg and C and Rust toolchains.

### 1. Configure local paths

Run the setup and guide commands from the repository root.

```bash
cp -n configs/paths/example.yaml configs/paths/local.yaml
```

The guides use `paths=local` to select this profile. Edit it to change data,
environment, or output locations. The default data root is
`${XDG_DATA_HOME:-$HOME/.local/share}/halos-safe`. Set `HF_HOME` or
`HF_HUB_CACHE` before setup if you want the Hugging Face cache on another disk.

### 2. Prepare environments and model weights

Use these disk space estimates for a fresh Linux x86-64 setup.

| Scene set | Scene downloads | Outputs for one pass | Free space to budget |
| --- | --- | --- | --- |
| Demo (1 nominal, 1 transferred) | ~3.7 GB | ~5 GB | **150 GB** |
| Extended (15 nominal, 16 transferred) | ~56 GB | ~20–30 GB | **250 GB** |

Both budgets include about **55 GB** for model weights and **35–80 GB** for
Python environments, AlpaSim assets, Docker images, and caches.

Sign in to Hugging Face or set `HF_TOKEN` with read access to
[Halos Scenario Transfer](https://huggingface.co/datasets/nvidia/Halos-Scenario-Transfer),
[PhysicalAI AV NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec),
[Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge),
[Harmonizer](https://huggingface.co/nvidia/Harmonizer), and
[Halos Safety Reasoner](https://huggingface.co/nvidia/Halos-Safety-Reasoner).
Accept any required access terms on those pages. Open-loop inference also needs
access to the separate recorded driving dataset.
[PhysicalAI AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)

```bash
./scripts/setup_env.py paths=local
```

Setup prepares environments for this codebase, Halos Safety Reasoner serving,
and AlpaSim. It downloads the pinned model weights to the Hugging Face cache,
including Qwen-Drive on x86-64, and reuses existing downloads. Add
`dry_run=true` to preview setup. Note `dry_run=true` will still install the
script's own minimal dependencies.

### 3. Download workflow inputs

Download the demo scene pair and the prepared Halos Data Science tables.

```bash
uv run --script scripts/download_tutorial.py paths=local
```

For scenes only, add `tables.enabled=false`. For tables only, add `scenes=false`.

**Optional.** Download the extended Halos Scenario Transfer set to compare all 16 edits.

```bash
uv run --script scripts/download_tutorial.py paths=local tables.enabled=false \
  tutorial_suites.nurec.csv_path=scenes/closed_loop/tutorial_nurec.csv \
  tutorial_suites.transfer.csv_path=scenes/closed_loop/tutorial_transfer.csv
```

For rollout instructions, see
[Run the extended scene set](docs/scenario-transfer.md#run-the-extended-scene-set).

### Workflow guides

| Guide | Workflow |
| --- | --- |
| [Halos Scenario Transfer](docs/scenario-transfer.md) | Compare a driving policy on a nominal scene and its transferred stress-test counterpart. |
| [Halos Safety Reasoner](docs/safety-reasoner.md) | Serve the model and process completed AlpaSim logs. |
| [Halos Data Science](docs/data-science.md) | Run evaluations on Slurm, extract features, and estimate time to collision with X4Val. |
| [Policy integration](docs/policy-integration.md) | Configure an AlpaSim driver for open-loop and closed-loop evaluation in this codebase. |

For the broader framework’s standards-based test suites and simulation
credibility methods, see the
[Halos SAFE technical brief](https://docs.nvidia.com/halos-safe/technical-brief/introduction).

## Developer Resources

- [Halos SAFE Open models and workflows Technical Blog](https://developer.nvidia.com/blog/how-to-evaluate-autonomous-vehicle-behavior-and-safety-performance-with-nvidia-halos-safe/)
  — How to Evaluate Autonomous Vehicle Behavior and Safety Performance with
  NVIDIA Halos SAFE.
- [Halos SAFE Technical Brief](https://docs.nvidia.com/halos-safe/technical-brief/introduction)
  — Framework, architecture and safety-evidence concepts.
- [Halos SAFE Architecture](https://docs.nvidia.com/halos-safe/technical-brief/our-architecture)
  — Process Governance, Data Foundation, Simulation Core and analysis.
- [Making Halos SAFE Credible and Auditable](https://docs.nvidia.com/halos-safe/technical-brief/making-halos-safe-credible-and-auditable)
  — Credibility and assessment context.
- [Accelerating AV Simulation with Neural Reconstruction and World Foundation Models](https://developer.nvidia.com/blog/accelerating-av-simulation-with-neural-reconstruction-and-world-foundation-models/)
  — NuRec and Cosmos background.
- [NuRec Documentation](https://docs.nvidia.com/nurec/) — Reconstruction,
  rendering, integration and release notes.
- [Halos Overview](https://www.nvidia.com/en-us/ai-trust-center/halos/autonomous-vehicles/)
  and [Intro Video](https://www.youtube.com/watch?v=ndtnt5kWT5A) — Introduction to
  the broader NVIDIA Halos initiative and Halos SAFE.

## Support

- **Bugs, documentation issues, and feature requests.** Specify whether your
  report concerns Halos Scenario Transfer, Halos Safety Reasoner, or this
  codebase. The Halos Safety Reasoner and Halos Scenario Transfer templates
  assign issues to `sushantveer`. The Open Workflows templates assign issues to
  `sushantveer`, `apoorva-sharma`, and `rsluo`.
  [GitHub issue chooser](https://github.com/NVIDIA/halos-safe/issues/new/choose)
- **Security vulnerabilities:** follow [SECURITY.md](SECURITY.md) to report them
  privately to NVIDIA. Do not report vulnerabilities in public issues,
  discussions, or pull requests.

## Contributions

This project is currently not accepting contributions.
