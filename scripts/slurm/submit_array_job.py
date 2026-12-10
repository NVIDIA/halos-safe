#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Submit a Slurm array and optional merge job from one Hydra evaluation config."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(
    version_base=None, config_path="../../configs", config_name="eval/open_loop"
)
def main(config: DictConfig) -> None:
    """Snapshot source/settings and submit containerized workers and their dependent merge."""
    config = OmegaConf.create(
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    )
    launch = config.launch
    resources = launch.resources
    merge = launch.merge
    for name in [
        "array_size",
        "max_parallel",
        "ranks_per_array_element",
        "resources.cpus_per_rank",
        "merge.cpus_per_task",
    ]:
        value = OmegaConf.select(launch, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"launch.{name} must be a positive integer")
    for name in ["resources.gpus_per_task", "merge.gpus_per_task"]:
        value = OmegaConf.select(launch, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"launch.{name} must be a non-negative integer")
    if launch.ranks_per_array_element > 1 and resources.gpus_per_task > 1:
        raise ValueError(
            "Multiple ranks with multiple GPUs per element make rank-to-GPU assignment ambiguous"
        )
    if launch.container.setup_mode not in ("dev", "sync"):
        raise ValueError("launch.container.setup_mode must be dev or sync")
    setup_extras = OmegaConf.select(launch, "container.extras", default=["runtime"])
    if (
        not (isinstance(setup_extras, list) or OmegaConf.is_list(setup_extras))
        or not setup_extras
    ):
        raise ValueError(
            "launch.container.extras must be a nonempty list of optional extras"
        )
    if any(
        not isinstance(extra, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", extra) is None
        for extra in setup_extras
    ):
        raise ValueError(
            "launch.container.extras must contain valid optional extra names"
        )
    run_name = str(config.run_name)
    if (
        config.run_name is None
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name) is None
    ):
        raise ValueError(
            "run_name must contain only letters, digits, '.', '_', and '-'"
        )

    project_root = Path(__file__).resolve().parents[2]
    parallel_script = _resolve_python_script(project_root, launch.parallel_script)
    merge_script = (
        _resolve_python_script(project_root, launch.merge_script)
        if launch.merge_script is not None
        else None
    )
    cpus_per_task = resources.cpus_per_rank * launch.ranks_per_array_element
    mem = _scale_slurm_memory(resources.mem_per_rank, launch.ranks_per_array_element)
    world_size = launch.array_size * launch.ranks_per_array_element
    # Inputs supplied relative to the caller must keep their meaning in the source snapshot.
    for name in [
        "manifest_path",
        "source_output_dir",
        "output_dir",
        "usdz_dir",
        "checkpoint_path",
    ]:
        value = OmegaConf.select(config, name)
        if value is not None:
            OmegaConf.update(config, name, str(Path(value).expanduser().absolute()))
    if "source_run_dirs" in config:
        config.source_run_dirs = [
            str(Path(path).expanduser().absolute()) for path in config.source_run_dirs
        ]
    if "manifest_path" in config:
        with Path(config.manifest_path).open() as stream:
            if stream.readline().startswith(
                "version https://git-lfs.github.com/spec/v1"
            ):
                raise ValueError(
                    f"Fetch the Git LFS manifest payload before launching: {config.manifest_path}"
                )
    run_dir = Path(launch.root).expanduser().absolute() / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Launch already exists; choose a new run_name: {run_dir}"
        )
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True)
    source_root = run_dir / "source"
    source_root.mkdir()
    for name in ["src", "configs", "scripts", "plugins"]:
        shutil.copytree(
            project_root / name,
            source_root / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
        )
    shutil.copytree(project_root / "scenes", source_root / "scenes")
    if "manifest_path" in config:
        # Freeze external CSV selections too; /tmp and /home may be node-local.
        manifest = Path(config.manifest_path)
        manifest_snapshot = run_dir / "manifest.csv"
        shutil.copy2(manifest, manifest_snapshot)
        config.manifest_path = str(manifest_snapshot)
    for name in ["pyproject.toml", "uv.lock", "README.md", "LICENSE"]:
        shutil.copy2(project_root / name, source_root / name)
    project_root = source_root
    snapshot = run_dir / "resolved_config.yaml"
    OmegaConf.save(config, snapshot)
    # The snapshot is shared by every array task and the merge, including launches from /home.
    container_mounts = ",".join([*launch.container.mounts, f"{run_dir}:{run_dir}"])

    array_payload = run_dir / "array_payload.sh"
    array_sbatch = run_dir / "array_task.sbatch"
    _write_payload_script(
        path=array_payload,
        project_root=project_root,
        setup_mode=launch.container.setup_mode,
        setup_extras=list(setup_extras),
        command=_python_script_command(parallel_script, snapshot),
        run_name=run_name,
        run_dir=run_dir,
        ranks_per_array_element=launch.ranks_per_array_element,
        huggingface_home=launch.container.huggingface_home,
    )
    _write_array_script(
        path=array_sbatch,
        job_name=f"halos_{run_name}",
        log_dir=log_dir,
        account=launch.account,
        partition=resources.partition,
        qos=launch.qos,
        time_limit=resources.time,
        cpus_per_task=cpus_per_task,
        mem=mem,
        gpus_per_task=resources.gpus_per_task,
        array_size=launch.array_size,
        ranks_per_array_element=launch.ranks_per_array_element,
        max_parallel=launch.max_parallel,
        image=launch.container.image,
        container_mounts=container_mounts,
        container_workdir=project_root,
        payload_path=array_payload,
    )
    if merge_script is not None:
        merge_payload = run_dir / "merge_payload.sh"
        merge_sbatch = run_dir / "merge.sbatch"
        _write_payload_script(
            path=merge_payload,
            project_root=project_root,
            setup_mode=launch.container.setup_mode,
            setup_extras=list(setup_extras),
            command=_python_script_command(merge_script, snapshot),
            run_name=run_name,
            run_dir=run_dir,
            ranks_per_array_element=1,
            huggingface_home=launch.container.huggingface_home,
        )
        _write_merge_script(
            path=merge_sbatch,
            job_name=f"halos_merge_{run_name}",
            log_dir=log_dir,
            account=launch.account,
            partition=merge.partition,
            qos=merge.qos,
            time_limit=merge.time,
            cpus_per_task=merge.cpus_per_task,
            mem=merge.mem,
            gpus_per_task=merge.gpus_per_task,
            world_size=world_size,
            image=launch.container.image,
            container_mounts=container_mounts,
            container_workdir=project_root,
            payload_path=merge_payload,
        )

    state = {"status": "prepared", "array_job_id": None, "merge_job_id": None}
    metadata_path = run_dir / "launch.json"
    metadata_path.write_text(json.dumps(state, indent=2) + "\n")
    print(f"Resolved config: {snapshot}")
    if launch.dry_run:
        print(f"Dry run; inspect {array_sbatch}")
        return
    submit_command = ["sbatch", "--parsable"]
    if launch.exclude:
        submit_command.append(f"--exclude={','.join(launch.exclude)}")
    array_command = [*submit_command]
    if launch.dependency:
        array_command.append(f"--dependency={launch.dependency}")
    state["status"] = "submitting_array"
    try:
        state["array_job_id"] = _submit([*array_command, str(array_sbatch)])
        metadata_path.write_text(json.dumps(state, indent=2) + "\n")
        print(
            f"Submitted Halos array {state['array_job_id']}: ranks={world_size}, logs={log_dir}"
        )
        if merge_script is not None:
            state["status"] = "submitting_merge"
            state["merge_job_id"] = _submit(
                [
                    *submit_command,
                    f"--dependency=afterok:{state['array_job_id']}",
                    str(merge_sbatch),
                ]
            )
            print(f"Merge job: {state['merge_job_id']}")
        state["status"] = "submitted"
    except (RuntimeError, OSError) as error:
        state.update(status="submission_failed", error=str(error))
        raise
    finally:
        metadata_path.write_text(json.dumps(state, indent=2) + "\n")


def _scale_slurm_memory(mem_per_rank: str, ranks_per_array_element: int) -> str:
    """Return total Slurm ``--mem`` from one per-rank memory value."""
    match = re.fullmatch(
        r"([1-9][0-9]*)([KMGTP]?)", mem_per_rank.strip(), re.IGNORECASE
    )
    if match is None:
        raise ValueError(
            "launch.resources.mem_per_rank must be a positive integer "
            "with an optional K/M/G/T suffix."
        )
    amount, unit = match.groups()
    return f"{int(amount) * ranks_per_array_element}{unit.upper()}"


def _resolve_python_script(project_root: Path, script_path: str) -> str:
    """Validate one Python script path and return it relative to the project root."""
    path = Path(script_path)
    if path.is_absolute():
        raise ValueError(f"{script_path} must be relative to the Halos project root.")

    resolved_root = project_root.resolve()
    resolved_path = (resolved_root / path).resolve()
    try:
        relative_path = resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"{script_path} must stay within the Halos project root."
        ) from exc
    if not resolved_path.is_file():
        raise FileNotFoundError(resolved_path)
    if resolved_path.suffix != ".py":
        raise ValueError(f"{script_path} must point to a .py file.")
    return relative_path.as_posix()


def _python_script_command(script_path: str, snapshot: Path) -> str:
    """Run a Hydra script with the saved configuration and its own config search path."""
    return shlex.join(
        [
            "python",
            script_path,
            "--config-dir",
            str(snapshot.parent),
            "--config-name",
            snapshot.stem,
        ]
    )


def _write_payload_script(
    *,
    path: Path,
    project_root: Path,
    setup_mode: str,
    command: str,
    run_name: str,
    run_dir: Path,
    ranks_per_array_element: int,
    huggingface_home: str,
    setup_extras: list[str] | None = None,
) -> None:
    """Write the script that runs inside the container."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "unset PYTHONPATH PYTHONHOME",
        "export UV_PROJECT_ENVIRONMENT=/opt/venv",
        "export VIRTUAL_ENV=/opt/venv",
        'export PATH="/opt/venv/bin:$PATH"',
        f"export TMPDIR={shlex.quote(str(run_dir / 'tmp'))}/rank-${{RANK:?}}",
        'export MPLCONFIGDIR="$TMPDIR/matplotlib"',
        f"export HALOS_RUN_NAME={shlex.quote(run_name)}",
        f"export HALOS_SLURM_RUN_DIR={shlex.quote(str(run_dir))}",
        'export UV_CACHE_DIR="${UV_CACHE_DIR:-$HALOS_SLURM_RUN_DIR/uv-cache}"',
        f"export HF_HOME={shlex.quote(huggingface_home)}",
        'export HF_HUB_CACHE="$HF_HOME/hub"',
        "export HF_OFFLINE=1",
        "export HF_HUB_OFFLINE=1",
        "export HF_DATASETS_OFFLINE=1",
        "export TRANSFORMERS_OFFLINE=1",
        'mkdir -p "$MPLCONFIGDIR"',
        "",
    ]
    lines.extend(
        [
            (
                "bash scripts/slurm/setup_container_env.sh "
                f"{shlex.quote(str(project_root))} --{setup_mode} "
                + shlex.join(setup_extras or ["runtime"])
            ),
            "",
            f': "${{HALOS_RANKS_PER_ARRAY_ELEMENT:={ranks_per_array_element}}}"',
            ': "${HALOS_RANK_BASE:=${RANK:?}}"',
            "",
        ]
    )
    if ranks_per_array_element == 1:
        lines.extend(
            [
                'export RANK="${HALOS_RANK_BASE}"',
                "export LOCAL_RANK=0",
                f"exec bash -c {shlex.quote(command)}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                'mkdir -p "$HALOS_SLURM_RUN_DIR/logs"',
                "pids=()",
                "ranks=()",
                "terminate_rank_processes() {",
                "  trap - TERM INT",
                '  for pid in "${pids[@]}"; do',
                '    kill "$pid" 2>/dev/null || true',
                "  done",
                "  wait 2>/dev/null || true",
                "  exit 143",
                "}",
                "trap terminate_rank_processes TERM INT",
                "",
                (
                    "for ((local_rank_index = 0; local_rank_index < "
                    "HALOS_RANKS_PER_ARRAY_ELEMENT; local_rank_index++)); do"
                ),
                "  rank=$((HALOS_RANK_BASE + local_rank_index))",
                "  (",
                '    export RANK="$rank"',
                '    export WORLD_SIZE="${WORLD_SIZE:?}"',
                "    export LOCAL_RANK=0",
                '    export HALOS_ARRAY_ELEMENT_LOCAL_RANK="$local_rank_index"',
                f"    exec bash -c {shlex.quote(command)}",
                '  ) > "$HALOS_SLURM_RUN_DIR/logs/rank=${rank}.out" \\',
                '    2> "$HALOS_SLURM_RUN_DIR/logs/rank=${rank}.err" &',
                '  pids+=("$!")',
                '  ranks+=("$rank")',
                (
                    '  echo "rank ${rank} logs: '
                    "stdout=$HALOS_SLURM_RUN_DIR/logs/rank=${rank}.out "
                    'stderr=$HALOS_SLURM_RUN_DIR/logs/rank=${rank}.err"'
                ),
                "done",
                "",
                "status=0",
                'for index in "${!pids[@]}"; do',
                '  pid="${pids[$index]}"',
                '  rank="${ranks[$index]}"',
                '  if wait "$pid"; then',
                "    continue",
                "  else",
                "    exit_code=$?",
                "  fi",
                (
                    '  echo "rank ${rank} failed with exit code ${exit_code}; '
                    'see $HALOS_SLURM_RUN_DIR/logs/rank=${rank}.err" >&2'
                ),
                "  status=1",
                "done",
                'exit "$status"',
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)


def _write_array_script(
    *,
    path: Path,
    job_name: str,
    log_dir: Path,
    account: str,
    partition: str | None,
    qos: str | None,
    time_limit: str,
    cpus_per_task: int,
    mem: str,
    gpus_per_task: int,
    array_size: int,
    ranks_per_array_element: int,
    image: str,
    container_mounts: str,
    container_workdir: Path,
    payload_path: Path,
    max_parallel: int,
) -> None:
    """Write the host-side Slurm array script."""
    script = [
        *_sbatch_headers(
            job_name=job_name,
            log_dir=log_dir,
            account=account,
            partition=partition,
            qos=qos,
            time_limit=time_limit,
            cpus_per_task=cpus_per_task,
            mem=mem,
            gpus_per_task=gpus_per_task,
            output_pattern="%x_%A_%a",
        ),
        f"#SBATCH --array=0-{array_size - 1}%{max_parallel}",
        "",
        "set -euo pipefail",
        f"export HALOS_RANKS_PER_ARRAY_ELEMENT={ranks_per_array_element}",
        'export HALOS_ARRAY_ELEMENT_ID="${SLURM_ARRAY_TASK_ID:?}"',
        (
            "export HALOS_RANK_BASE=$((HALOS_ARRAY_ELEMENT_ID * HALOS_RANKS_PER_ARRAY_ELEMENT))"
        ),
        'export RANK="${HALOS_RANK_BASE}"',
        f"export WORLD_SIZE={array_size * ranks_per_array_element}",
        "export LOCAL_RANK=0",
        "export UV_PROJECT_ENVIRONMENT=/opt/venv",
        "export VIRTUAL_ENV=/opt/venv",
        "export HF_OFFLINE=1",
        "export HF_HUB_OFFLINE=1",
        "export HF_DATASETS_OFFLINE=1",
        "export TRANSFORMERS_OFFLINE=1",
        "",
        _srun_command(
            image=image,
            container_mounts=container_mounts,
            container_workdir=container_workdir,
            payload_path=payload_path,
            cpus_per_task=cpus_per_task,
            gpus_per_task=gpus_per_task,
        ),
        "",
    ]
    path.write_text("\n".join(script), encoding="utf-8")
    path.chmod(0o755)


def _write_merge_script(
    *,
    path: Path,
    job_name: str,
    log_dir: Path,
    account: str,
    partition: str | None,
    qos: str | None,
    time_limit: str,
    cpus_per_task: int,
    mem: str,
    gpus_per_task: int,
    world_size: int,
    image: str,
    container_mounts: str,
    container_workdir: Path,
    payload_path: Path,
) -> None:
    """Write the host-side Slurm merge script."""
    script = [
        *_sbatch_headers(
            job_name=job_name,
            log_dir=log_dir,
            account=account,
            partition=partition,
            qos=qos,
            time_limit=time_limit,
            cpus_per_task=cpus_per_task,
            mem=mem,
            gpus_per_task=gpus_per_task,
            output_pattern="%x_%j",
        ),
        "",
        "set -euo pipefail",
        "export RANK=0",
        f"export WORLD_SIZE={world_size}",
        "export LOCAL_RANK=0",
        "export HALOS_RANKS_PER_ARRAY_ELEMENT=1",
        "export HALOS_ARRAY_ELEMENT_ID=0",
        "export HALOS_RANK_BASE=0",
        "export UV_PROJECT_ENVIRONMENT=/opt/venv",
        "export VIRTUAL_ENV=/opt/venv",
        "export HF_OFFLINE=1",
        "export HF_HUB_OFFLINE=1",
        "export HF_DATASETS_OFFLINE=1",
        "export TRANSFORMERS_OFFLINE=1",
        "",
        _srun_command(
            image=image,
            container_mounts=container_mounts,
            container_workdir=container_workdir,
            payload_path=payload_path,
            cpus_per_task=cpus_per_task,
            gpus_per_task=gpus_per_task,
        ),
        "",
    ]
    path.write_text("\n".join(script), encoding="utf-8")
    path.chmod(0o755)


def _sbatch_headers(
    *,
    job_name: str,
    log_dir: Path,
    account: str,
    partition: str | None,
    qos: str | None,
    time_limit: str,
    cpus_per_task: int,
    mem: str,
    gpus_per_task: int,
    output_pattern: str,
) -> list[str]:
    """Return Slurm allocation headers for one task per array element."""
    headers = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --account={account}",
    ]
    if partition:
        headers.append(f"#SBATCH --partition={partition}")
    headers.extend(
        [
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            f"#SBATCH --cpus-per-task={cpus_per_task}",
            f"#SBATCH --mem={mem}",
            f"#SBATCH --time={time_limit}",
            f"#SBATCH --output={log_dir}/{output_pattern}.out",
            f"#SBATCH --error={log_dir}/{output_pattern}.err",
        ]
    )
    if qos:
        headers.append(f"#SBATCH --qos={qos}")
    if gpus_per_task > 0:
        headers.append(f"#SBATCH --gpus-per-task={gpus_per_task}")
    return headers


def _srun_command(
    image: str,
    container_mounts: str,
    container_workdir: Path,
    payload_path: Path,
    cpus_per_task: int,
    gpus_per_task: int,
) -> str:
    """Render a Pyxis step using the configured local image or registry reference."""
    if image.startswith(("/", ".")) or image.endswith(".sqsh"):
        image = os.path.abspath(image)
    args = [
        "srun",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cpus_per_task}",
    ]
    if gpus_per_task > 0:
        args.append(f"--gpus-per-task={gpus_per_task}")
    quoted = [shlex.quote(arg) for arg in args]
    quoted.extend(
        shlex.quote(arg)
        for arg in [
            f"--container-image={image}",
            f"--container-mounts={container_mounts}",
            f"--container-workdir={container_workdir}",
            (
                "--container-env=RANK,WORLD_SIZE,LOCAL_RANK,"
                "HALOS_RANKS_PER_ARRAY_ELEMENT,HALOS_ARRAY_ELEMENT_ID,"
                "HALOS_RANK_BASE,UV_PROJECT_ENVIRONMENT,VIRTUAL_ENV,"
                "HF_HOME,HF_OFFLINE,HF_HUB_OFFLINE,HF_DATASETS_OFFLINE,TRANSFORMERS_OFFLINE"
            ),
            (
                "--export=ALL,RANK,WORLD_SIZE,LOCAL_RANK,"
                "HALOS_RANKS_PER_ARRAY_ELEMENT,HALOS_ARRAY_ELEMENT_ID,"
                "HALOS_RANK_BASE,UV_PROJECT_ENVIRONMENT,VIRTUAL_ENV,"
                "HF_HOME,HF_OFFLINE,HF_HUB_OFFLINE,HF_DATASETS_OFFLINE,TRANSFORMERS_OFFLINE"
            ),
            "bash",
            str(payload_path),
        ]
    )
    return "exec " + " \\\n  ".join(quoted)


def _submit(command: list[str]) -> str:
    """Run ``sbatch`` and return the submitted job id."""
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"sbatch failed: {result.stderr.strip() or result.stdout.strip()}"
        )
    print(result.stdout.strip())
    match = re.fullmatch(r"([0-9]+)(?:;[^\s]+)?", result.stdout.strip())
    if match is None:
        raise RuntimeError(
            f"could not parse sbatch job id from stdout: {result.stdout!r}"
        )
    return match.group(1)


if __name__ == "__main__":
    main()
