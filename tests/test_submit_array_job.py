# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise generated Slurm scripts without a scheduler or container runtime."""

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "submit_array_job", PROJECT / "scripts/slurm/submit_array_job.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def executable(path, content):
    """Write an executable stand-in for one external command."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o755)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    """Create a project and command boundary that run the generated payloads."""
    root = tmp_path / "project"
    shutil.copytree(PROJECT / "configs", root / "configs")
    (root / "scenes/open_loop").mkdir(parents=True)
    (root / "scenes/open_loop/test.csv").write_text(
        "clip_id,eval_timestamp_us\nclip-a,3000000\n"
    )
    (root / "src").mkdir()
    shutil.copytree(PROJECT / "plugins/qwen_drive", root / "plugins/qwen_drive")
    for name in ["pyproject.toml", "uv.lock", "README.md", "LICENSE"]:
        (root / name).write_text("test source\n")
    for phase in ["worker", "merge"]:
        executable(
            root / f"scripts/{phase}.py",
            """import json, os
from pathlib import Path
import hydra
@hydra.main(version_base=None, config_path="../configs")
def main(cfg):
    phase = Path(__file__).stem
    row = [int(os.environ[k]) for k in ["RANK", "WORLD_SIZE", "LOCAL_RANK"]]
    row += [cfg.output_dir, os.environ["HF_HOME"], os.environ["HF_HUB_CACHE"]]
    if "manifest_path" in cfg:
        row += [Path(cfg.manifest_path).read_text()]
    (Path(os.environ["HALOS_SLURM_RUN_DIR"]) / (phase + "-" + str(row[0]) + ".json")).write_text(json.dumps(row))
if __name__ == "__main__":
    main()
""",
        )
    executable(root / "scripts/slurm/setup_container_env.sh", "#!/bin/bash\nexit 0\n")
    executable(
        tmp_path / "bin/sbatch",
        f"""#!{sys.executable}
import json, os, pathlib, sys
path = pathlib.Path(os.environ["SUBMIT_LOG"])
rows = json.loads(path.read_text()) if path.exists() else []
rows.append(sys.argv[1:])
path.write_text(json.dumps(rows))
if os.environ.get("FAIL_MERGE") and len(rows) == 2:
    print("merge allocation denied", file=sys.stderr)
    sys.exit(1)
print(str(100 + len(rows)) + ";example")
""",
    )
    executable(
        tmp_path / "bin/srun",
        """#!/bin/bash
set -euo pipefail
for arg in "$@"; do
  case "$arg" in --container-workdir=*) cd "${arg#*=}" ;; esac
done
exec bash "${@: -1}"
""",
    )
    executable(
        tmp_path / "bin/python",
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n',
    )
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SUBMIT_LOG", str(tmp_path / "submissions.json"))
    monkeypatch.setattr(
        launcher, "__file__", str(root / "scripts/slurm/submit_array_job.py")
    )
    return root


def config_for(root, kind="open_loop", overrides=()):
    """Compose real evaluation settings with the stand-in worker scripts."""
    with initialize_config_dir(config_dir=str(PROJECT / "configs"), version_base=None):
        config = compose(
            config_name=f"eval/{kind}",
            overrides=[
                "run_name=test",
                f"output_dir={root.parent / 'results'}",
                "launch.account=example",
                "launch.resources.partition=worker",
                "launch.merge.partition=merge",
                "launch.container.image=/shared/example.sqsh",
                f"launch.root={root.parent / 'launches'}",
                "launch.parallel_script=scripts/worker.py",
                "launch.merge_script=scripts/merge.py",
                "launch.array_size=3",
                "launch.ranks_per_array_element=2",
                *(
                    [f"manifest_path={root / 'scenes/open_loop/test.csv'}"]
                    if kind == "open_loop"
                    else []
                ),
                *(["source_output_dir=/shared/source"] if kind == "open_loop_metrics" else []),
                *(["source_run_dirs=[/shared/source]"] if kind == "closed_loop_metrics" else []),
                *overrides,
            ],
        )
    return config


@pytest.mark.parametrize(
    "kind", ["open_loop", "open_loop_metrics", "closed_loop_metrics"]
)
def test_generated_jobs_keep_snapshots_and_writer_ranks(campaign, monkeypatch, kind):
    """Workers and merge consume frozen source/config with globally unique ranks."""
    config = config_for(campaign, kind, ["launch.dependency=afterok:99"])
    expected_output = config.output_dir
    launcher.main.__wrapped__(config)
    run_dir = campaign.parent / "launches/test"
    assert (run_dir / "source/plugins/qwen_drive/pyproject.toml").is_file()
    calls = json.loads(Path(os.environ["SUBMIT_LOG"]).read_text())
    assert "--dependency=afterok:99" in calls[0]
    assert "--dependency=afterok:101" in calls[1]
    for script in ["array_task.sbatch", "merge.sbatch"]:
        assert f"--container-image={config.launch.container.image}" in (run_dir / script).read_text()
    # Subsequent edits cannot change queued jobs.
    config.output_dir = "/changed"
    (campaign / "scripts/worker.py").write_text("raise RuntimeError('changed')")
    (campaign / "scenes/open_loop/test.csv").write_text("changed manifest\n")
    for index in range(3):
        env = dict(os.environ, SLURM_ARRAY_TASK_ID=str(index), SLURM_JOB_ID="101")
        subprocess.run(
            ["bash", str(run_dir / "array_task.sbatch")],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    subprocess.run(
        ["bash", str(run_dir / "merge.sbatch")],
        check=True,
        env=dict(os.environ, SLURM_JOB_ID="102"),
        capture_output=True,
        text=True,
    )
    rows = [
        json.loads((run_dir / f"worker-{rank}.json").read_text()) for rank in range(6)
    ]
    assert [row[:4] for row in rows] == [
        [rank, 6, 0, expected_output] for rank in range(6)
    ]
    assert all(row[5] == row[4] + "/hub" for row in rows)
    if kind == "open_loop":
        assert all(
            row[6] == "clip_id,eval_timestamp_us\nclip-a,3000000\n" for row in rows
        )
    assert json.loads((run_dir / "merge-0.json").read_text())[:4] == [
        0,
        6,
        0,
        expected_output,
    ]
    with pytest.raises(FileExistsError):
        launcher.main.__wrapped__(OmegaConf.load(run_dir / "resolved_config.yaml"))


def test_failed_rank_fails_payload_and_preserves_error(campaign, monkeypatch):
    """One failed colocated rank must prevent a successful array completion."""
    (campaign / "scripts/worker.py").write_text(
        "import os\nif os.environ['RANK'] == '3':\n    raise RuntimeError('rank failed')\n"
    )
    launcher.main.__wrapped__(config_for(campaign, overrides=["launch.dry_run=true"]))
    run_dir = campaign.parent / "launches/test"
    result = subprocess.run(
        ["bash", str(run_dir / "array_task.sbatch")],
        env=dict(os.environ, SLURM_ARRAY_TASK_ID="1", SLURM_JOB_ID="101"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "rank 3 failed" in result.stderr
    assert "rank failed" in (run_dir / "logs/rank=3.err").read_text()
    assert not Path(os.environ["SUBMIT_LOG"]).exists()


def test_merge_submission_failure_retains_array_id(campaign, monkeypatch):
    """A merge rejection leaves enough state to recover the already submitted array."""
    monkeypatch.setenv("FAIL_MERGE", "1")
    with pytest.raises(RuntimeError, match="merge allocation denied"):
        launcher.main.__wrapped__(config_for(campaign))
    state = json.loads((campaign.parent / "launches/test/launch.json").read_text())
    assert state["status"] == "submission_failed"
    assert state["array_job_id"] == "101"
    assert state["merge_job_id"] is None


def test_disabled_merge_allows_registry_image(campaign):
    """A worker-only launch accepts a registry image reference."""
    config = config_for(
        campaign,
        overrides=[
            "launch.merge_script=null",
            "launch.container.image=registry.example/runtime:tag",
        ],
    )
    launcher.main.__wrapped__(config)
    calls = json.loads(Path(os.environ["SUBMIT_LOG"]).read_text())
    assert len(calls) == 1
    state = json.loads((campaign.parent / "launches/test/launch.json").read_text())
    assert state["status"] == "submitted"
    assert state["merge_job_id"] is None


def test_lfs_pointer_is_rejected_before_submission(campaign):
    """An unmaterialized scene list must fail before any jobs or launch files exist."""
    (campaign / "scenes/open_loop/test.csv").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 100\n"
    )
    with pytest.raises(ValueError, match="Git LFS manifest payload"):
        launcher.main.__wrapped__(config_for(campaign))
    assert not (campaign.parent / "launches").exists()
    assert not Path(os.environ["SUBMIT_LOG"]).exists()


@pytest.mark.parametrize(
    "override",
    [
        "launch.array_size=0",
        "run_name=..",
        "launch.resources.mem_per_rank=0G",
        "launch.max_parallel=0",
        "launch.resources.gpus_per_task=2",
        "launch.resources.gpus_per_task=true",
    ],
)
def test_invalid_request_creates_no_launch(campaign, override):
    """Invalid layouts and names fail before creating a snapshot or submitting jobs."""
    with pytest.raises(ValueError):
        launcher.main.__wrapped__(config_for(campaign, overrides=[override]))
    assert not (campaign.parent / "launches").exists()
