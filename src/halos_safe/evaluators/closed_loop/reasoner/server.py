# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use an existing vLLM endpoint or own a local subprocess for evaluation."""

import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import hydra
from omegaconf import DictConfig, OmegaConf

from halos_safe.evaluators.closed_loop.reasoner.types import JsonObject, ServingRuntime

logger = logging.getLogger(__name__)


def inspect_serving_runtime(config: JsonObject) -> ServingRuntime:
    """Identify serving package versions without importing Torch or initializing CUDA."""
    command = [
        os.path.expanduser(config["python"]),
        "-I",
        "-c",
        "import importlib.metadata as m, json; "
        "print(json.dumps({name: m.version(name) "
        "for name in ['vllm', 'transformers', 'torch']}))",
    ]
    runtime: ServingRuntime = json.loads(subprocess.check_output(command, text=True, timeout=30))
    return runtime


def _terminate(signum, frame):
    """Unwind the evaluator so context managers flush artifacts and terminate the server."""
    raise SystemExit(128 + signum)


def serving_environment() -> dict[str, str]:
    """Preserve GPU visibility while removing parent Python and distributed-worker state."""
    environment = dict(os.environ)
    for name in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
    ):
        environment.pop(name, None)
    for name in list(environment):
        if name.startswith("TORCHELASTIC_"):
            del environment[name]
    return environment


def build_server_command(config: JsonObject, *, port: int, model_name: str) -> list[str]:
    """Build the shared vLLM command for managed and standalone loopback serving.

    Args:
        config: Resolved model, interpreter, precision and resource settings.
        port: Loopback HTTP port; managed servers reserve an ephemeral port.
        model_name: Name accepted by the endpoint's OpenAI-compatible requests.

    Returns:
        Argument vector that launches vLLM in the serving Python environment.
    """
    return [
        os.path.expanduser(config["python"]),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        config["model_id"],
        "--revision",
        config["revision"],
        "--served-model-name",
        model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        config["dtype"],
        "--max-model-len",
        str(config["max_model_len"]),
        "--tensor-parallel-size",
        str(config["tensor_parallel_size"]),
        "--gpu-memory-utilization",
        str(config["gpu_memory_utilization"]),
        "--limit-mm-per-prompt",
        json.dumps({"image": 56}),
        # The bundled Triton kernel avoids FlashInfer GDN's nvcc build requirement.
        "--gdn-prefill-backend",
        "triton",
    ]


@contextmanager
def local_server(
    config: JsonObject,
    output_dir: Path,
    rank: int,
) -> Iterator[tuple[str, str]]:
    """Reuse an existing endpoint or manage a loopback vLLM subprocess.

    Args:
        config: Resolved server settings, including Python path and resource limits.
        output_dir: Existing artifact directory receiving rank-specific execution logs.
        rank: Evaluation rank, independent of internal vLLM worker ranks.

    Yields:
        Tuple of base URL and the validated or newly created served model name.
    """
    if config.get("base_url") is not None:
        url = config["base_url"].rstrip("/")
        model = config["served_model_name"]
        opener = build_opener(ProxyHandler({}))
        with opener.open(url + "/v1/models", timeout=10) as response:
            models = json.load(response)["data"]
        if model not in {item["id"] for item in models}:
            raise ValueError(f"Server at {url} does not serve {model}")
        yield url, model
        return
    environment = serving_environment()
    runtime = inspect_serving_runtime(config)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    model = "safety-reasoner-" + uuid.uuid4().hex
    command = build_server_command(config, port=port, model_name=model)
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"server-rank={rank:05}.log"
    (log_dir / f"server-rank={rank:05}.json").write_text(
        json.dumps({"command": command, "runtime": runtime, "url": url}, indent=2) + "\n"
    )
    opener = build_opener(ProxyHandler({}))
    process = None
    previous = {sig: signal.signal(sig, _terminate) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with log_path.open("a") as log:
            logger.info(
                "Starting vLLM with Halos Safety Reasoner (this may take a few minutes). "
                "Server log at %s",
                log_path,
            )
            process = subprocess.Popen(
                command, env=environment, stdout=log, stderr=log, start_new_session=True
            )
            deadline = time.monotonic() + config["startup_timeout_s"]
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"vLLM exited during startup. See the server log at {log_path}"
                    )
                try:
                    with opener.open(url + "/v1/models", timeout=2) as response:
                        models = json.load(response)["data"]
                    if model not in {item["id"] for item in models}:
                        raise RuntimeError("Loopback endpoint belongs to a different server")
                    break
                except (URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"vLLM startup timed out. See the server log at {log_path}"
                        ) from None
                    time.sleep(0.5)
            logger.info("vLLM is ready. Evaluating rollouts with Halos Safety Reasoner.")
            yield url, model
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).resolve().parents[5] / "configs"),
    config_name="serve_reasoner",
)
def main(config: DictConfig) -> None:
    """Execute a foreground vLLM server with the same Hydra settings as evaluation."""
    settings: JsonObject = OmegaConf.to_container(
        config.server, resolve=True, throw_on_missing=True
    )
    command = build_server_command(
        settings, port=settings["port"], model_name=settings["served_model_name"]
    )
    print(shlex.join(command), flush=True)
    os.execve(command[0], command, serving_environment())


if __name__ == "__main__":
    main()
