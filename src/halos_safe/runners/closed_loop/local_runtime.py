# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one prepared AlpaSim campaign with host Python services and NuRec in Docker."""

from __future__ import annotations

import fcntl
import glob
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from alpasim_wizard.services import ContainerDefinition, VolumeMount


PYTHON_SERVICES = ("runtime", "driver", "physics", "controller")


def _local_services(cfg: DictConfig) -> list[str]:
    external = cfg.wizard.get("external_services") or {}
    endpoints = cfg.runtime.endpoints
    return [
        name for name in cfg.wizard.run_sim_services
        if not external.get(name) and not endpoints.get(name, {}).get("skip", False)
    ]


def setup_commands(root: Path, config: DictConfig, cfg: DictConfig) -> list[list[str]]:
    """Select the required extras from the effective Wizard service selection."""
    services = _local_services(cfg)
    unsupported = set(services) - {*PYTHON_SERVICES, "renderer"}
    if unsupported:
        raise ValueError(f"execution=host_python cannot launch these services: {sorted(unsupported)}")
    if "runtime" not in services or cfg.wizard.run_mode != "ONESHOT":
        raise ValueError("execution=host_python requires a local one-shot runtime")
    if cfg.wizard.prometheus.start_prometheus:
        raise ValueError("execution=host_python does not start a Prometheus server")

    extras = ["wizard", *(name for name in PYTHON_SERVICES if name in services)]
    if "driver" in services:
        extras.extend(config.policy.get("host_extras", []))
    command = ["uv", "sync", "--project", str(root), "--python", "3.12",
               "--locked", "--inexact", "--no-dev"]
    for extra in extras:
        command.extend(["--extra", extra])
    commands = [command]
    if "driver" in services:
        # Match the pinned AlpaSim service image's Transformers compatibility fixes.
        commands.append([
            str(root / ".venv/bin/python"),
            str(root / "third_party/alpamayo-transformers5/apply_patches.py"),
        ])
    return commands


def prepare(root: Path, commands: list[list[str]]) -> None:
    from halos_safe.alpasim_config import alpasim_environment

    environment = alpasim_environment()
    environment.pop("UV_NO_SYNC", None)
    environment["UV_PROJECT_ENVIRONMENT"] = str(root / ".venv")
    # Serialize sync and the SDK patch together when launches share a checkout.
    with (root / ".venv/.halos-host-sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for command in commands:
            subprocess.run(command, cwd=root, env=environment, check=True)


def run_process(
    command: list[str], *, cwd: Path, environment: dict[str, str]
) -> subprocess.CompletedProcess:
    """Relay launcher interrupts to the worker, which owns service cleanup."""
    environment = {
        key: value for key, value in environment.items() if not key.startswith("SLURM_ARRAY_")
    }
    with subprocess.Popen(command, cwd=cwd, env=environment, start_new_session=True) as worker:
        def forward(signum, _frame):
            with suppress(ProcessLookupError):
                worker.send_signal(signum)

        with ExitStack() as stack:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(signum, forward)
                stack.callback(signal.signal, signum, previous)
            return subprocess.CompletedProcess(command, worker.wait())


def _host_path(value: str, volumes: list[VolumeMount]) -> str:
    if value.startswith("/"):
        path = Path(value)
        for volume in sorted(volumes, key=lambda mount: len(mount.container), reverse=True):
            target = Path(volume.container)
            if path.is_relative_to(target):
                return str(Path(volume.host) / path.relative_to(target))
    return value


def _rewrite_paths(value, volumes: list[VolumeMount]):
    if isinstance(value, dict):
        return {key: _rewrite_paths(item, volumes) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(item, volumes) for item in value]
    if isinstance(value, str):
        return _host_path(value, volumes)
    return value


def _rewrite_config(path: Path, volumes: list[VolumeMount]) -> DictConfig:
    config = OmegaConf.to_container(OmegaConf.load(path))
    result = OmegaConf.create(_rewrite_paths(config, volumes))
    OmegaConf.save(result, path)
    return result


def _python_command(container: ContainerDefinition) -> list[str]:
    args = shlex.split(container.command)
    if args[:2] != ["uv", "run"]:
        raise ValueError(f"Expected an AlpaSim Python command for {container.name}: {container.command}")
    executable, *args = args[2:]
    bin_dir = Path(sys.executable).parent
    command = [str(bin_dir / executable)] if executable != "-m" else [sys.executable, "-m"]
    for arg in args:
        option, separator, value = arg.partition("=")
        if separator:
            value = "127.0.0.1" if option in ("--host", "host") else value
            command.append(option + separator + _host_path(value, container.volumes))
        else:
            command.append(_host_path(arg, container.volumes))
    if container.name == "controller":
        command.extend(["--host", "127.0.0.1"])
    return command


def _renderer_command(container: ContainerDefinition, name: str, sceneset: Path) -> list[str]:
    if not container.service_config.external_image:
        raise ValueError("execution=host_python requires a published renderer image")
    (address,) = container.get_all_addresses()
    command = [
        "docker", "run", "--rm", "--name", name, "--pull", container.service_config.pull_policy,
        "--publish", f"127.0.0.1:{address.port}:{address.port}",
    ]
    if container.gpu is not None:
        command.extend(["--gpus", f"device={container.gpu}"])
    if container.workdir:
        command.extend(["--workdir", container.workdir])
    for env in container.environments:
        command.extend(["--env", env])
    for volume in container.volumes:
        command.extend(["--volume", volume.to_str()])
    # The runtime sends paths from its host sceneset over gRPC. Bind each archive at
    # that same path, using the resolved file so external symlink targets work too.
    pattern = str(sceneset) if sceneset.is_file() else str(sceneset / "**/*.usdz")
    for path in sorted(glob.glob(pattern, recursive=True)):
        archive = Path(path)
        command.extend(["--volume", f"{archive.resolve(strict=True)}:{archive}:ro"])
    return [
        *command, "--entrypoint", "bash", container.service_config.image,
        "-c", "exec " + container.command,
    ]


def _remove_renderer(name: str) -> None:
    with suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(
            ["docker", "rm", "-f", name], check=False, timeout=15,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def _stop(process: subprocess.Popen) -> None:
    # A service can leave descendants even if its original process already exited.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _start(
    stack: ExitStack, command: list[str], log: Path, environment: dict[str, str]
) -> subprocess.Popen:
    with log.open("w") as output:
        print(shlex.join(command), file=output, flush=True)
        process = subprocess.Popen(
            command, env=environment, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    stack.callback(_stop, process)
    return process


def _check_services(children: dict[Path, subprocess.Popen]) -> None:
    for log, process in children.items():
        if process.poll() is not None:
            raise RuntimeError(f"{log.stem} exited with status {process.returncode}. See {log}")


def _execute(cfg: DictConfig, containers, log_dir: Path) -> None:
    import grpc

    runtime = containers.runtime
    runtime_config = _rewrite_config(log_dir / "generated-user-config-0.yaml", runtime.volumes)
    if runtime_config.data_source_provider.kind != "usdz":
        raise ValueError("execution=host_python requires a USDZ data source")
    sceneset = Path(runtime_config.data_source_provider.usdz.data_dir)
    eval_path = log_dir / "eval-config.yaml"
    if eval_path.is_file():
        _rewrite_config(eval_path, runtime.volumes)
    network = OmegaConf.load(log_dir / "generated-network-config.yaml")
    logs = log_dir / "txt-logs"
    children = {}
    with ExitStack() as stack:
        for container in containers.sim:
            if len(container.service_instances) != 1:
                raise ValueError("execution=host_python requires one replica per container")
            log = logs / f"{container.uuid}.log"
            env = dict(os.environ)
            if container.name == "renderer":
                name = f"halos-nurec-{uuid4().hex}"
                command = _renderer_command(container, name, sceneset)
                stack.callback(_remove_renderer, name)
            else:
                command = _python_command(container)
                if container.name in ("driver", "controller"):
                    _rewrite_config(log_dir / f"{container.name}-config.yaml", container.volumes)
                for entry in container.environments:
                    key, value = entry.split("=", 1)
                    env[key] = _host_path(value, container.volumes)
                if container.gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(container.gpu)
                if container.name == "physics" and env.get("WARP_CACHE_PATH") == "/mnt/warp":
                    env["WARP_CACHE_PATH"] = str(log_dir / "warp-cache")
            children[log] = _start(stack, command, log, env)

        pending = {}
        for name, service in network.items():
            if cfg.runtime.endpoints.get(name, {}).get("skip", False):
                continue
            for endpoint in service.endpoints:
                channel = stack.enter_context(grpc.insecure_channel(endpoint.address))
                pending[endpoint.address] = grpc.channel_ready_future(channel)

        deadline = time.monotonic() + cfg.wizard.timeout
        print(f"Waiting for AlpaSim services. Logs are in {logs}", flush=True)
        while pending:
            _check_services(children)
            pending = {address: future for address, future in pending.items() if not future.done()}
            if pending and time.monotonic() >= deadline:
                raise TimeoutError(f"Services did not become ready: {', '.join(pending)}. See {logs}")
            if pending:
                time.sleep(0.25)

        log = logs / "runtime-0.log"
        environment = {**os.environ, "PYTHONUNBUFFERED": "1"}
        process = _start(stack, _python_command(runtime), log, environment)
        print(f"Running AlpaSim. Runtime log is at {log}", flush=True)
        with log.open(encoding="utf-8", errors="replace") as output:
            while process.poll() is None:
                print(output.read(), end="", flush=True)
                _check_services(children)
                time.sleep(0.25)
            print(output.read(), end="", flush=True)
        if process.returncode:
            raise RuntimeError(f"AlpaSim runtime exited with status {process.returncode}. See {log}")


def _run_campaign(cfg: DictConfig) -> None:
    from alpasim_wizard.configuration import ConfigurationManager
    from alpasim_wizard.context import TelemetryPorts, WizardContext, create_port_assigner
    from alpasim_wizard.services import build_container_set
    from alpasim_wizard.setup_omegaconf import update_scene_config, validate_config
    from alpasim_wizard.wizard import AlpasimWizard

    log_dir = Path(cfg.wizard.log_dir)
    cfg.wizard.run_sim_services = _local_services(cfg)
    cfg.wizard.slurm_job_id = 0
    cfg.wizard.description = os.environ.get("DESCRIPTION", cfg.wizard.description)
    validate_config(cfg)
    update_scene_config(cfg)
    with ExitStack() as stack:
        context = WizardContext.create(cfg, stack)
        # Hold the same abstract TCP port claims used by Slurm deployments so
        # simultaneous host campaigns cannot allocate the same loopback ports.
        ports = create_port_assigner(cfg.wizard.baseport, claims=stack)
        context.telemetry_ports = TelemetryPorts(
            workers=tuple(next(ports) for _ in range(cfg.runtime.nr_workers)),
            prometheus=next(ports), node_exporter=next(ports),
            process_exporter=next(ports), dcgm_exporter=next(ports),
        )
        context.port_assigner = ports
        AlpasimWizard(context).maybe_clone_driver_code()
        containers = build_container_set(context, use_address_string="localhost")
        manager = ConfigurationManager(str(log_dir))
        try:
            manager.generate_all(containers, context)
            _execute(cfg, containers, log_dir)
        finally:
            manager.cleanup_central_file_sd()


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    from alpasim_wizard.setup_omegaconf import main_wrapper

    signal.signal(signal.SIGTERM, _interrupt)
    main_wrapper(_run_campaign)
