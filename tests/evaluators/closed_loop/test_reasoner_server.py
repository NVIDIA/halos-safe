# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Server subprocess cleanup without GPU or network dependencies."""

import io
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from urllib.error import URLError

import pytest

from halos_safe.evaluators.closed_loop.reasoner import server


def test_module_entrypoint_uses_serving_interpreter_and_forwards_exit(tmp_path):
    """Standalone serving resolves Hydra settings and replaces itself with the chosen interpreter."""
    executable = tmp_path / "serving python"
    executable.write_text("""#!/usr/bin/python3
import json, os, sys
from pathlib import Path
Path(__file__).with_name('standalone.json').write_text(json.dumps({
    'args': sys.argv[1:], 'rank': os.environ.get('RANK'),
    'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
    'venv': os.environ.get('VIRTUAL_ENV')}))
raise SystemExit(23)
""")
    executable.chmod(0o755)
    environment = {**os.environ, "RANK": "17", "CUDA_VISIBLE_DEVICES": "2"}
    result = subprocess.run(
        [
            sys.executable, "-m", "halos_safe.evaluators.closed_loop.reasoner.server",
            f"server.python={json.dumps(str(executable))}",
            'server.model_id="/checkpoints/test model"',
            "server.port=8011", "server.served_model_name=test-reasoner",
        ],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )
    assert result.returncode == 23, result.stderr
    child = json.loads((tmp_path / "standalone.json").read_text())
    arguments = child["args"]
    assert arguments[:2] == ["-m", "vllm.entrypoints.openai.api_server"]
    assert arguments[arguments.index("--model") + 1] == "/checkpoints/test model"
    assert arguments[arguments.index("--port") + 1] == "8011"
    assert arguments[arguments.index("--served-model-name") + 1] == "test-reasoner"
    assert child["rank"] is None and child["venv"] is None
    assert child["gpu"] == "2"


@pytest.mark.parametrize("served_name", ["halos-safety-reasoner", "another-model"])
def test_existing_server_checks_model_without_starting_a_child(tmp_path, monkeypatch, served_name):
    """Existing endpoints require the requested model and remain externally managed."""
    class Endpoint:
        """Return the endpoint's published model identity."""

        def open(self, url, timeout):
            """Provide a models response without a network dependency."""
            assert url == "http://127.0.0.1:8000/v1/models"
            return io.BytesIO(json.dumps({"data": [{"id": served_name}]}).encode())

    monkeypatch.setattr(server, "build_opener", lambda *args: Endpoint())
    config = {"base_url": "http://127.0.0.1:8000/", "served_model_name": "halos-safety-reasoner"}
    if served_name == "another-model":
        with pytest.raises(ValueError, match="does not serve"):
            with server.local_server(config, tmp_path, 0):
                pytest.fail("Wrong model must not be used for evaluation")
    else:
        with server.local_server(config, tmp_path, 0) as endpoint:
            assert endpoint == ("http://127.0.0.1:8000", "halos-safety-reasoner")
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("ready", [True, False])
def test_local_server_cleans_up_child_on_failure(tmp_path, monkeypatch, ready, caplog):
    """An exception or readiness timeout terminates an actual child and restores signal handlers."""
    executable = tmp_path / "fake-serving-python"
    executable.write_text("""#!/usr/bin/python3
import json, os, sys, time
from pathlib import Path
if "-c" in sys.argv:
    print(json.dumps({"vllm": "test-version", "torch": "test", "transformers": "test"}))
    sys.exit(0)
root = Path(__file__).parent
(root / "child.json").write_text(json.dumps({
    "repo": sys.argv[sys.argv.index("--model") + 1],
    "revision": sys.argv[sys.argv.index("--revision") + 1],
    "pid": os.getpid(), "model": sys.argv[sys.argv.index("--served-model-name") + 1],
    "rank": os.environ.get("RANK"), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}))
while True:
    time.sleep(1)
""")
    executable.chmod(0o755)

    class Reservation:
        """Substitute only the unavailable sandbox TCP reservation boundary."""

        def __enter__(self):
            """Return a local reservation stand-in."""
            return self

        def __exit__(self, *args):
            """Release the reservation stand-in."""

        def bind(self, address):
            """Accept the loopback address without opening a real socket."""

        def getsockname(self):
            """Return the stand-in ephemeral endpoint."""
            return ("127.0.0.1", 12345)

    class Readiness:
        """Substitute HTTP readiness while exercising actual process management."""

        def open(self, url, timeout):
            """Report readiness only after the child has published its identity."""
            path = tmp_path / "child.json"
            if not path.exists() or not ready:
                raise URLError("not ready")
            child = json.loads(path.read_text())
            return io.BytesIO(json.dumps({"data": [{"id": child["model"]}]}).encode())

    monkeypatch.setattr(server.socket, "socket", Reservation)
    monkeypatch.setattr(server, "build_opener", lambda *args: Readiness())
    monkeypatch.setenv("RANK", "19")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    config = {
        "python": "~/" + os.path.relpath(executable, Path.home().resolve()),
        "model_id": "nvidia/Halos-Safety-Reasoner",
        "revision": "a" * 40,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.8,
        "startup_timeout_s": 0.6,
    }
    previous = signal.getsignal(signal.SIGTERM)
    caplog.set_level("INFO", logger=server.__name__)
    with pytest.raises(ValueError if ready else TimeoutError):
        with server.local_server(config, tmp_path, 0):
            child = json.loads((tmp_path / "child.json").read_text())
            assert child["rank"] is None and child["gpu"] == "2"
            raise ValueError("evaluation failed")
    assert "Starting vLLM with Halos Safety Reasoner" in caplog.text
    assert str(tmp_path / "logs/server-rank=00000.log") in caplog.text
    assert ("vLLM is ready" in caplog.text) is ready
    child = json.loads((tmp_path / "child.json").read_text())
    assert (child["repo"], child["revision"]) == (config["model_id"], config["revision"])
    with pytest.raises(ProcessLookupError):
        os.kill(child["pid"], 0)
    assert signal.getsignal(signal.SIGTERM) == previous
