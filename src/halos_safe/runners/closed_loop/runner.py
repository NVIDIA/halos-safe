# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run public policy evaluation through AlpaSim locally or on Slurm."""

import hashlib
import json
import os
import re
import shlex
import subprocess
from copy import deepcopy
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from halos_safe.alpasim_config import alpasim_environment, compose_alpasim_config
from halos_safe.runners.closed_loop import local_runtime
from halos_safe.runners.closed_loop.campaigns import CAMPAIGN_MANIFEST, SuiteRows, partition_suites


def launch(config: DictConfig) -> Path:
    """Snapshot an experiment and run locally, in an allocation, or submit a Slurm array.

    Args:
        config: Composed Halos closed-loop settings.

    Returns:
        Run directory containing one campaign or a manifest of child campaigns.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(config.run_name)):
        raise ValueError("run_name must contain letters, digits, '.', '_' or '-'")
    resources = config.get("launch")
    if resources is not None and min(
        resources.array_size, resources.max_parallel, resources.gpus_per_node
    ) <= 0:
        raise ValueError("Array size, parallelism and GPU count must be positive")
    root = Path(config.paths.alpasim_root).expanduser().resolve()
    run_dir = Path(config.output_root).expanduser().resolve() / config.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    alpasim_config = compose_alpasim_config(config, run_dir / "alpasim", resolve=False)
    method = alpasim_config.wizard.run_method
    host = config.get("host_python", False)
    if host and method != "NONE":
        raise ValueError("execution=host_python requires wizard.run_method=NONE")
    if not host and method not in ("DOCKER_COMPOSE", "SLURM", "SLURM_ENROOT"):
        raise ValueError(f"Unsupported AlpaSim run method: {method}")
    if not host and method != "DOCKER_COMPOSE" and resources is None:
        raise ValueError("Select execution=slurm to configure Slurm launch resources")
    in_allocation = bool(resources and resources.use_current_allocation)
    if in_allocation and (
        method not in ("SLURM", "SLURM_ENROOT") or not os.environ.get("SLURM_JOB_ID")
    ):
        raise ValueError("use_current_allocation requires a Slurm deployment and SLURM_JOB_ID")
    if in_allocation and resources.array_size != 1:
        raise ValueError("use_current_allocation requires array_size=1")
    direct = host or method == "DOCKER_COMPOSE" or in_allocation

    parts = []
    if OmegaConf.select(alpasim_config, "scenes.suite_configs"):
        # Resolve paths and timing with the pinned Wizard's Hydra resolvers. Keep
        # the execution snapshot unresolved so Slurm tasks can rebind their LOGDIR.
        scenes = compose_alpasim_config(config, run_dir / "alpasim", package="scenes")
        parts = partition_suites(scenes, root)
    if len(parts) > 1:
        campaigns = {run_dir / f"part-{i:02d}": part for i, part in enumerate(parts)}
    else:
        campaigns = {run_dir: parts[0] if parts else []}

    if host:
        host_setup = local_runtime.setup_commands(root, config, alpasim_config)
        for command in host_setup:
            print(shlex.join(command))

    commands = {}
    for directory, suites in campaigns.items():
        job_name = config.run_name if directory == run_dir else f"{config.run_name}-{directory.name}"
        row_count = sum(len(suite.rows) for suite in suites)
        command, cwd = _launch_command(config, root, directory, job_name, direct, row_count)
        commands[directory] = command, cwd
        if suites:
            print(f"{directory}: {row_count} selected suite rows")
        print(shlex.join(command))
    if config.dry_run:
        return run_dir

    if host:
        local_runtime.prepare(root, host_setup)
    run_dir.mkdir(parents=True)
    if len(parts) > 1:
        manifest = {"parts": [directory.name for directory in campaigns]}
        (run_dir / CAMPAIGN_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    for directory, suites in campaigns.items():
        if directory != run_dir:
            directory.mkdir()
        _write_snapshot(config, alpasim_config, directory, suites)
    for directory, (command, cwd) in commands.items():
        _launch_one_campaign(config, directory, command, cwd, direct, in_allocation)
    return run_dir


def _launch_command(
    config: DictConfig, root: Path, run_dir: Path, job_name: str, direct: bool, row_count: int
) -> tuple[list[str], Path]:
    snapshot_args = [
        f"hydra.searchpath=[{json.dumps('file://' + str(run_dir))}]",
        "+exp@_global_=halos_snapshot",
    ]
    if direct:
        entrypoint = (
            [str(Path(local_runtime.__file__).resolve())]
            if config.get("host_python", False) else ["-m", "alpasim_wizard"]
        )
        command = [str(root / ".venv/bin/python"), *entrypoint, *snapshot_args]
        command_cwd = root
    else:
        submit = root / "src/tools/run-on-slurm/submit.sh"
        if not submit.is_file():
            raise FileNotFoundError(submit)
        resources = config.launch
        array_size = min(resources.array_size, row_count) if row_count else resources.array_size
        max_parallel = min(resources.max_parallel, array_size)
        command = [
            "sbatch",
            "--parsable",
            # AlpaSim resume.sh replays the submission line, so persist LOGDIR in that line.
            f"--export=ALL,LOGDIR={run_dir / 'alpasim'}",
            f"--account={resources.slurm.account}",
            f"--partition={resources.slurm.partition}",
            f"--qos={resources.slurm.qos}",
            f"--time={resources.time}",
            f"--gpus-per-node={resources.gpus_per_node}",
            f"--array=0-{array_size - 1}%{max_parallel}",
            f"--job-name={job_name}",
            f"--output={run_dir}/slurm-%A_%a.log",
            str(submit),
            # AlpaSim submit.sh prefixes overrides and appends them on requeue. Use
            # a preset so all its Wizard arguments remain positional Hydra overrides.
            *snapshot_args,
            "runtime.enable_autoresume=true",
        ]
        if resources.slurm.excluded_nodes:
            command.insert(2, f"--exclude={','.join(resources.slurm.excluded_nodes)}")
        command_cwd = submit.parent
    return command, command_cwd


def _write_snapshot(
    config: DictConfig, alpasim_config: DictConfig, run_dir: Path, suites: list[SuiteRows]
) -> None:
    if suites:
        alpasim_config = deepcopy(alpasim_config)
        alpasim_config.wizard.log_dir = str(run_dir / "alpasim")
        suite_dir = run_dir / "suites"
        suite_dir.mkdir()
        selections = []
        for suite in suites:
            suite.write(suite_dir)
            selection = alpasim_config.scenes.suite_configs[suite.index]
            selection.csv_path = str(suite_dir / suite.filename)
            selections.append(selection)
        alpasim_config.scenes.suite_configs = selections
        alpasim_config.scenes.exclude_clip_ids = []
        alpasim_config.scenes.limit_to_first_n = 0
    OmegaConf.save(alpasim_config, run_dir / "alpasim.yaml", resolve=False)
    preset_dir = run_dir / "exp"
    preset_dir.mkdir()
    # base_config supplies the AlpaSim schema when loading this preset.
    preset = OmegaConf.masked_copy(alpasim_config, [key for key in alpasim_config if key != "defaults"])
    OmegaConf.save(preset, preset_dir / "halos_snapshot.yaml", resolve=False)
    OmegaConf.save(config, run_dir / "halos.yaml", resolve=True)


def _launch_one_campaign(
    config: DictConfig,
    run_dir: Path,
    command: list[str],
    command_cwd: Path,
    direct: bool,
    in_allocation: bool,
) -> None:
    environment = alpasim_environment()
    if in_allocation:
        # The parent step can be the only source of physical GPU IDs. Preserve
        # those as job IDs before launching fresh service steps in this allocation.
        allocation_gpus = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
        if allocation_gpus:
            environment["SLURM_JOB_GPUS"] = allocation_gpus
    environment["LOGDIR"] = str(run_dir / "alpasim")
    environment["DESCRIPTION"] = str(config.description)
    metadata = {
        "alpasim_revision": config.alpasim.revision,
        "checkpoint_path": str(config.checkpoint_path) if config.checkpoint_path is not None else None,
        "command": command,
        "slurm_job_id": os.environ["SLURM_JOB_ID"] if in_allocation else None,
        "status": "running" if direct else "submitting",
    }
    checkpoint_config = (
        Path(config.checkpoint_path) / "config.json" if config.checkpoint_path is not None else None
    )
    if checkpoint_config is not None and checkpoint_config.is_file():
        metadata["checkpoint_config_sha256"] = hashlib.sha256(
            checkpoint_config.read_bytes()
        ).hexdigest()
    (run_dir / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        if config.get("host_python", False):
            result = local_runtime.run_process(command, cwd=command_cwd, environment=environment)
        else:
            result = subprocess.run(
                command, cwd=command_cwd, env=environment, capture_output=not direct,
                text=True, check=False
            )
    except OSError as error:
        metadata.update(status="launch_failed" if direct else "submission_failed", error=str(error))
        (run_dir / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise
    if direct:
        metadata.update(
            status="completed" if result.returncode == 0 else "failed",
            returncode=result.returncode,
        )
        (run_dir / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
        result.check_returncode()
        print(f"Run completed; results: {run_dir}")
        return
    job_id = result.stdout.strip().split(";", 1)[0]
    metadata.update(
        slurm_job_id=job_id,
        status=(
            "submission_failed"
            if result.returncode
            else "submitted"
            if job_id.isdigit()
            else "submission_unknown"
        ),
        stderr=result.stderr,
    )
    (run_dir / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
    result.check_returncode()
    if not metadata["slurm_job_id"].isdigit():
        raise ValueError(f"Unrecognized sbatch response: {result.stdout}")
    print(f"Submitted {job_id}; results: {run_dir}")
    print(f"AlpaSim recovery script: {run_dir / 'alpasim/resume.sh'}")


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).resolve().parents[4] / "configs"),
    config_name="closed_loop",
)
def main(config: DictConfig) -> None:
    """Launch one named evaluation experiment."""
    launch(config)
