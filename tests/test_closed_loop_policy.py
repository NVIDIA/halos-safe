# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Campaign submission persists AlpaSim inputs and survives scheduler failures."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from halos_safe.runners.closed_loop import local_runtime
from halos_safe.runners.closed_loop.campaigns import partition_suites
from halos_safe.runners.closed_loop.runner import launch


def _executable(path, code):
    """Create a stand-in for an external interpreter or scheduler command."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + code)
    path.chmod(0o755)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    """Provide AlpaSim config output and a scheduler at the subprocess boundary."""
    root = tmp_path / "AlpaSim checkout"
    _executable(
        root / ".venv/bin/python",
        """
import json, sys
if '--cfg' not in sys.argv:
    raise SystemExit('Unexpected model or simulator startup')
assert 'PYTHONPATH' not in __import__('os').environ
assert '+halos=closed_loop' in sys.argv
log_dir = next(x.split('=', 1)[1] for x in sys.argv if x.startswith('wizard.log_dir='))
print(json.dumps({'wizard': {'log_dir': json.loads(log_dir), 'run_method': 'SLURM'},
                  'ego_hoods': {'banks': '${wizard.log_dir}/ego-hood-banks'},
                  'driver': {'output_dir': '${wizard.log_dir}/driver'}}))
""",
    )
    submit = root / "src/tools/run-on-slurm/submit.sh"
    _executable(submit, "raise SystemExit('scheduler should receive this path')\n")
    bin_dir = tmp_path / "bin"
    _executable(bin_dir / "git", "print('test-revision')\n")
    _executable(
        bin_dir / "sbatch",
        """
import json, os, pathlib, sys
pathlib.Path(os.environ['SUBMISSION_CAPTURE']).write_text(json.dumps({
    'args': sys.argv[1:], 'logdir': os.environ['LOGDIR']}))
mode = os.environ.get('SCHEDULER_MODE', 'ok')
if mode == 'fail':
    print('allocation denied', file=sys.stderr)
    raise SystemExit(1)
print('12345' if mode == 'ok' else 'unexpected scheduler response')
""",
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", "invalid-parent-environment")
    monkeypatch.setenv("SUBMISSION_CAPTURE", str(tmp_path / "submission.json"))
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        config = compose(
            config_name="closed_loop",
            overrides=[
                "execution=slurm",
                "run_name=demo",
                f"output_root={tmp_path / 'runs'}",
                f"paths.alpasim_root={root}",
                "alpasim.revision=test-revision",
                "alpasim.deploy=test",
                "alpasim.topology=test",
                "launch.slurm.account=test",
                "launch.slurm.partition=test",
            ],
        )
    return config, tmp_path


def test_submission_keeps_alpasim_interpolation_and_rejects_duplicate_run(campaign):
    """Array tasks must rebind AlpaSim output paths; resubmission cannot overwrite their inputs."""
    config, directory = campaign
    run_dir = launch(config)
    alpasim_config = OmegaConf.load(run_dir / "alpasim.yaml")
    alpasim_config.wizard.log_dir = "/task-1"
    assert alpasim_config.driver.output_dir == "/task-1/driver"
    assert alpasim_config.ego_hoods.banks == "/task-1/ego-hood-banks"
    preset = OmegaConf.load(run_dir / "exp/halos_snapshot.yaml")
    preset.wizard.log_dir = "/task-2"
    assert preset.ego_hoods.banks == "/task-2/ego-hood-banks"
    state = json.loads((run_dir / "launch.json").read_text())
    assert state["status"] == "submitted"
    assert state["slurm_job_id"] == "12345"
    captured = json.loads((directory / "submission.json").read_text())
    assert captured["logdir"] == str(run_dir / "alpasim")
    assert f"--export=ALL,LOGDIR={run_dir / 'alpasim'}" in captured["args"]
    assert "+exp@_global_=halos_snapshot" in captured["args"]
    assert (run_dir / "exp/halos_snapshot.yaml").is_file()
    assert "--config-dir" not in captured["args"]
    original = (run_dir / "alpasim.yaml").read_bytes()
    with pytest.raises(FileExistsError):
        launch(config)
    assert (run_dir / "alpasim.yaml").read_bytes() == original


@pytest.mark.parametrize(
    "mode,status", [("fail", "submission_failed"), ("unknown", "submission_unknown")]
)
def test_scheduler_failure_preserves_launch_record(campaign, monkeypatch, mode, status):
    """Failed or ambiguous scheduler responses retain enough state for reconciliation."""
    config, directory = campaign
    monkeypatch.setenv("SCHEDULER_MODE", mode)
    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        launch(config)
    state = json.loads((directory / "runs/demo/launch.json").read_text())
    assert state["status"] == status
    assert (directory / "runs/demo/alpasim.yaml").is_file()


def test_dry_run_does_not_create_output_or_submit(campaign):
    """A dry run composes the experiment without publishing a campaign or requesting GPUs."""
    config, directory = campaign
    config.dry_run = True
    path = launch(config)
    assert not path.exists()
    assert not (directory / "submission.json").exists()


def test_default_execution_uses_docker_and_runs_directly(campaign):
    slurm, directory = campaign
    root = Path(slurm.paths.alpasim_root)
    overrides = [
        "run_name=local",
        f"output_root={slurm.output_root}",
        f"paths.alpasim_root={root}",
        f"alpasim.revision={slurm.alpasim.revision}",
    ]
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        docker = compose(config_name="closed_loop", overrides=overrides)
        explicit = compose(config_name="closed_loop", overrides=["execution=docker", *overrides])
    assert docker == explicit
    _executable(root / ".venv/bin/python", """
import json, sys
if '--cfg' in sys.argv:
    assert {'deploy=local', 'topology=1gpu', '+halos/run=local'}.issubset(sys.argv)
    assert 'runtime.simulation_config.n_sim_steps=80' in sys.argv
    assert 'runtime.simulation_config.force_gt_duration_us=2200000' in sys.argv
    print(json.dumps({'wizard': {'run_method': 'DOCKER_COMPOSE'}}))
else:
    assert '+exp@_global_=halos_snapshot' in sys.argv
""")
    run = launch(docker)
    assert json.loads((run / "launch.json").read_text())["status"] == "completed"
    assert not (directory / "submission.json").exists()


def test_native_suite_preserves_the_selected_simulation():
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        default = compose(config_name="closed_loop")
        native = compose(config_name="closed_loop", overrides=["suite=native"])
        population = compose(config_name="closed_loop", overrides=["suite=native", "simulation=policy"])
    assert native.simulation == default.simulation
    assert population.simulation.n_sim_steps == 199
    assert population.simulation.force_gt_duration_us == 3_000_000


def test_wrong_alpasim_revision_fails_before_submission(campaign):
    """The requested public baseline cannot silently use a different simulator version."""
    config, directory = campaign
    config.alpasim.revision = "other"
    with pytest.raises(ValueError, match="Expected AlpaSim"):
        launch(config)
    assert not (directory / "submission.json").exists()


@pytest.mark.parametrize("method", ["DOCKER_COMPOSE", "SLURM"])
def test_replay_uses_wizard_without_a_checkpoint(campaign, method):
    """Replay uses normal deployment and snapshots without requiring policy weights."""
    config, directory = campaign
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        replay = compose(config_name="closed_loop", overrides=["simulation=replay"])
    config.simulation = replay.simulation
    assert config.checkpoint_path is None
    _executable(
        Path(config.paths.alpasim_root) / ".venv/bin/python",
        f"""
import json, sys
if '--cfg' in sys.argv:
    assert '+halos/simulation=replay' in sys.argv
    assert 'runtime.simulation_config.n_sim_steps=80' in sys.argv
    assert 'runtime.simulation_config.force_gt_duration_us=60000000' in sys.argv
    assert not any(arg.startswith('driver.model.checkpoint_path=') for arg in sys.argv)
    print(json.dumps({{'wizard': {{'run_method': '{method}'}}}}))
else:
    assert '+exp@_global_=halos_snapshot' in sys.argv
""",
    )
    root = launch(config)
    state = json.loads((root / "launch.json").read_text())
    assert state["checkpoint_path"] is None
    assert "checkpoint_config_sha256" not in state
    assert OmegaConf.load(root / "halos.yaml").checkpoint_path is None
    assert (root / "exp/halos_snapshot.yaml").is_file()
    assert state["status"] == ("completed" if method == "DOCKER_COMPOSE" else "submitted")


def test_stress_test_protocol_applies_before_user_overrides(campaign):
    """The transfer comparison uses the selected policy and accepts explicit overrides."""
    config, _ = campaign
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        comparison = compose(config_name="closed_loop", overrides=["simulation=stress_test"])
    config.simulation = comparison.simulation
    assert config.checkpoint_path == config.policy.checkpoint_path
    assert config.simulation.n_sim_steps == 80
    config.simulation.n_sim_steps = 75
    config.alpasim.extra_overrides = ["runtime.simulation_config.n_sim_steps=72"]
    config.dry_run = True
    _executable(
        Path(config.paths.alpasim_root) / ".venv/bin/python",
        """
import json, sys
assert 'runtime.simulation_config.force_gt_duration_us=2200000' in sys.argv
assert sys.argv.index('runtime.simulation_config.n_sim_steps=75') < sys.argv.index('runtime.simulation_config.n_sim_steps=72')
assert sys.argv.index('+halos/warmup=skip_driver') < sys.argv.index('runtime.simulation_config.n_sim_steps=72')
print(json.dumps({'wizard': {'run_method': 'DOCKER_COMPOSE'}}))
""",
    )
    launch(config)


def test_unsupported_run_method_fails_before_launch(campaign):
    """An unsupported deployment must not be submitted to Slurm implicitly."""
    config, directory = campaign
    _executable(
        Path(config.paths.alpasim_root) / ".venv/bin/python",
        "print('{\"wizard\": {\"run_method\": \"NONE\"}}')\n",
    )
    with pytest.raises(ValueError, match="Unsupported AlpaSim run method"):
        launch(config)
    assert not (directory / "runs").exists()
    assert not (directory / "submission.json").exists()


@pytest.mark.parametrize("returncode", [0, 7])
@pytest.mark.parametrize("method", ["DOCKER_COMPOSE", "SLURM_ENROOT"])
def test_direct_run_records_outcome_without_scheduler(campaign, monkeypatch, returncode, method):
    """Direct execution preserves snapshots and records outcomes in Docker and Slurm."""
    config, directory = campaign
    if method == "SLURM_ENROOT":
        config.launch.use_current_allocation = True
        monkeypatch.setenv("SLURM_JOB_ID", "98765")
        monkeypatch.setenv("SLURM_STEP_GPUS", "5")
        monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    _executable(
        Path(config.paths.alpasim_root) / ".venv/bin/python",
        f"""
import json, os, pathlib, sys
if '--cfg' in sys.argv:
    log_dir = next(x.split('=', 1)[1] for x in sys.argv if x.startswith('wizard.log_dir='))
    print(json.dumps({{'wizard': {{'log_dir': json.loads(log_dir), 'run_method': '{method}'}}}}))
else:
    assert '+exp@_global_=halos_snapshot' in sys.argv
    assert 'PYTHONPATH' not in os.environ
    if '{method}' == 'SLURM_ENROOT':
        assert os.environ['SLURM_JOB_GPUS'] == '5'
        assert 'SLURM_STEP_GPUS' not in os.environ
    assert pathlib.Path(os.environ['LOGDIR']).parent.joinpath('alpasim.yaml').is_file()
    raise SystemExit({returncode})
""",
    )
    if returncode:
        with pytest.raises(subprocess.CalledProcessError):
            launch(config)
    else:
        launch(config)
    state = json.loads((directory / "runs/demo/launch.json").read_text())
    assert state["status"] == ("completed" if returncode == 0 else "failed")
    assert state["returncode"] == returncode
    assert state["slurm_job_id"] == ("98765" if method == "SLURM_ENROOT" else None)
    assert not (directory / "submission.json").exists()


def test_current_allocation_requires_a_slurm_job(campaign, monkeypatch):
    """An allocation-only launch fails before creating outputs when run off-cluster."""
    config, directory = campaign
    config.launch.use_current_allocation = True
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="SLURM_JOB_ID"):
        launch(config)
    assert not (directory / "runs").exists()
    assert not (directory / "submission.json").exists()


@pytest.fixture
def conflicting_suite(campaign, monkeypatch):
    """Expose a composed CSV selection to the launcher through the Wizard CLI."""
    config, directory = campaign
    source = directory / "edits.csv"
    source.write_text(
        "clip_id,uuid,event_t0_us,note\n"
        "clipgt-a,one,AUTO,first\n"
        "clipgt-b,three,100,before\n"
        "clipgt-a,two,AUTO,sibling\n"
        'clipgt-a,one,200,"later, same asset"\n'
        "clipgt-b,four,300,after\n"
        "clipgt-a,five,400,third edit\n"
    )
    monkeypatch.setenv("TEST_SUITE", str(source))
    _executable(
        Path(config.paths.alpasim_root) / ".venv/bin/python",
        """
import json, os, pathlib, sys
if '--cfg' in sys.argv:
    scenes = {'suite_configs': [{'csv_path': os.environ['TEST_SUITE'], 't0_offset_us': 42}],
              'exclude_clip_ids': json.loads(os.environ.get('EXCLUDED', '[]')),
              'limit_to_first_n': int(os.environ.get('LIMIT', 0))}
    if '--package' in sys.argv:
        assert '--resolve' in sys.argv and sys.argv[sys.argv.index('--package') + 1] == 'scenes'
        print(json.dumps(scenes))
    else:
        scenes['suite_configs'][0]['t0_offset_us'] = '${defines.offset}'
        method = os.environ.get('METHOD', 'SLURM')
        print(json.dumps({'wizard': {'run_method': method, 'run_mode': 'ONESHOT',
                                     'run_sim_services': ['renderer', 'runtime'],
                                     'prometheus': {'start_prometheus': False}},
                          'runtime': {'endpoints': {}}, 'defines': {'offset': 42},
                          'scenes': scenes}))
else:
    assert '+exp@_global_=halos_snapshot' in sys.argv
    with (pathlib.Path(os.environ['TEST_SUITE']).parent / 'direct.log').open('a') as stream:
        print(os.environ['LOGDIR'], file=stream)
""",
    )
    return config, directory, source


@pytest.mark.parametrize("method", ["DOCKER_COMPOSE", "SLURM_ENROOT", "SLURM"])
def test_conflicting_edits_launch_once_per_part(conflicting_suite, monkeypatch, method):
    config, directory, source = conflicting_suite
    monkeypatch.setenv("METHOD", method)
    if method == "SLURM_ENROOT":
        config.launch.use_current_allocation = True
        monkeypatch.setenv("SLURM_JOB_ID", "98765")
    if method == "SLURM":
        config.launch.array_size = 4
        config.launch.max_parallel = 2
        _executable(
            directory / "bin/sbatch",
            """
import os, pathlib
part = pathlib.Path(os.environ['LOGDIR']).parent.name
print(100 + int(part.removeprefix('part-')))
""",
        )
    run = launch(config)
    parts = json.loads((run / "campaigns.json").read_text())["parts"]
    assert parts == ["part-00", "part-01", "part-02"]
    if method != "SLURM":
        assert (directory / "direct.log").read_text().splitlines() == [
            str(run / part / "alpasim") for part in parts
        ]
    with source.open(newline="") as stream:
        original = list(csv.DictReader(stream))
    for i, (part, indices) in enumerate(zip(parts, [[0, 1, 3], [2, 4], [5]], strict=True)):
        leaf = run / part
        snapshot = OmegaConf.load(leaf / "alpasim.yaml")
        preset = OmegaConf.load(leaf / "exp/halos_snapshot.yaml")
        assert preset.scenes == snapshot.scenes
        assert snapshot.wizard.log_dir == str(leaf / "alpasim")
        selection, = snapshot.scenes.suite_configs
        assert Path(selection.csv_path) == leaf / "suites/edits.csv"
        assert OmegaConf.is_interpolation(selection, "t0_offset_us")
        assert selection.t0_offset_us == 42
        with Path(selection.csv_path).open(newline="") as stream:
            assert list(csv.DictReader(stream)) == [original[index] for index in indices]
        state = json.loads((leaf / "launch.json").read_text())
        if method == "SLURM":
            assert state["status"] == "submitted"
            assert state["slurm_job_id"] == str(100 + i)
            assert f"--array=0-{len(indices) - 1}%{min(2, len(indices))}" in state["command"]
            assert f"--export=ALL,LOGDIR={leaf / 'alpasim'}" in state["command"]
        else:
            assert state["status"] == "completed"
            assert state["slurm_job_id"] == ("98765" if method == "SLURM_ENROOT" else None)


@pytest.mark.parametrize("limit,expected", [(1, ["one"]), (3, ["one", "one", "two"])])
def test_global_exclusions_and_limit(conflicting_suite, monkeypatch, limit, expected):
    config, _, _ = conflicting_suite
    monkeypatch.setenv("LIMIT", str(limit))
    monkeypatch.setenv("EXCLUDED", '["clipgt-b"]')
    run = launch(config)
    assert (run / "campaigns.json").exists() == (limit > 1)
    uuids = []
    for path in sorted(run.rglob("alpasim.yaml")):
        scenes = OmegaConf.load(path).scenes
        assert scenes.limit_to_first_n == 0 and not scenes.exclude_clip_ids
        with Path(scenes.suite_configs[0].csv_path).open(newline="") as stream:
            uuids.extend(row["uuid"] for row in csv.DictReader(stream))
    assert uuids == expected


def test_split_dry_run_previews_every_campaign(conflicting_suite, capsys):
    config, directory, _ = conflicting_suite
    config.dry_run = True
    run = launch(config)
    preview = capsys.readouterr().out
    for i, count in enumerate([3, 2, 1]):
        assert f"part-{i:02d}: {count} selected suite rows" in preview
    assert not run.exists()
    assert not (directory / "submission.json").exists()


@pytest.mark.parametrize("preview", [True, False])
def test_host_replay_syncs_once_before_launching_split_campaigns(
    conflicting_suite, monkeypatch, capsys, preview
):
    slurm, directory, _ = conflicting_suite
    root = Path(slurm.paths.alpasim_root)
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        config = compose(config_name="closed_loop", overrides=[
            "execution=host_python",
            "simulation=replay",
            "policy=qwen_drive",
            "run_name=host-replay",
            f"output_root={slurm.output_root}",
            f"paths.alpasim_root={root}",
            f"alpasim.revision={slurm.alpasim.revision}",
            f"dry_run={str(preview).lower()}",
        ])
    monkeypatch.setenv("METHOD", "NONE")
    _executable(directory / "bin/uv", """
import os, pathlib, sys
assert sys.argv[1:8] == ['sync', '--project', str(pathlib.Path.cwd()),
                        '--python', '3.12', '--locked', '--inexact']
assert sys.argv[-4:] == ['--extra', 'wizard', '--extra', 'runtime']
assert 'VIRTUAL_ENV' not in os.environ
assert os.environ['UV_PROJECT_ENVIRONMENT'] == str(pathlib.Path.cwd() / '.venv')
assert not (pathlib.Path.cwd().parent / 'runs').exists()
with (pathlib.Path.cwd().parent / 'sync.log').open('a') as log:
    print('sync', file=log)
""")
    run = launch(config)
    output = capsys.readouterr().out
    assert output.count("uv sync ") == 1
    assert output.count("local_runtime.py") == 3
    if preview:
        assert not run.exists()
        assert not (directory / "sync.log").exists()
        assert not (directory / "direct.log").exists()
    else:
        parts = ["part-00", "part-01", "part-02"]
        assert (directory / "sync.log").read_text() == "sync\n"
        assert (directory / "direct.log").read_text().splitlines() == [
            str(run / part / "alpasim") for part in parts
        ]
        for part in parts:
            launch_state = json.loads((run / part / "launch.json").read_text())
            assert launch_state["status"] == "completed"
            assert launch_state["command"][1] == local_runtime.__file__


def test_host_renderer_sees_the_runtime_path_for_a_staged_usdz(tmp_path):
    archive = tmp_path / "downloads" / "edit.usdz"
    archive.parent.mkdir()
    archive.touch()
    sceneset = tmp_path / "staged scenes"
    sceneset.mkdir()
    staged = sceneset / "edit.usdz"
    staged.symlink_to(archive)
    renderer = SimpleNamespace(
        service_config=SimpleNamespace(external_image=True, pull_policy="missing", image="pinned"),
        get_all_addresses=lambda: [SimpleNamespace(port=6005)],
        gpu=0,
        workdir=None,
        environments=[],
        volumes=[],
        command="/app/run serve-grpc --port=6005",
    )
    command = local_runtime._renderer_command(renderer, "test-renderer", sceneset)
    assert f"{archive}:{staged}:ro" in command
    assert "127.0.0.1:6005:6005" in command
    assert command[-3:] == ["pinned", "-c", "exec /app/run serve-grpc --port=6005"]


def test_multiple_suites_count_equivalent_windows_once(tmp_path):
    header = "clip_id,uuid,event_t0_us\n"
    (tmp_path / "first.csv").write_text(header + "clipgt-a,one,150\n")
    (tmp_path / "other.csv").write_text(
        header + "clipgt-a,one,100\nclipgt-a,two,100\nclipgt-b,three,AUTO\n"
    )
    scenes = OmegaConf.create({
        "suite_configs": [
            {"csv_path": "first.csv"},
            {"csv_path": "other.csv", "t0_offset_us": 50},
        ],
        "limit_to_first_n": 2,
        "exclude_clip_ids": [],
    })
    first, second = partition_suites(scenes, tmp_path)
    assert [sheet.filename for sheet in first] == ["first.csv", "other.csv"]
    assert [sheet.rows[0]["event_t0_us"] for sheet in first] == ["150", "100"]
    assert len(second) == 1
    assert second[0].index == 1
    assert second[0].rows == [{"clip_id": "clipgt-a", "uuid": "two", "event_t0_us": "100"}]


def test_conflict_free_windows_keep_original_selection(conflicting_suite):
    config, _, source = conflicting_suite
    source.write_text("clip_id,uuid,event_t0_us\nclipgt-a,one,AUTO\nclipgt-a,one,200\n")
    run = launch(config)
    assert not (run / "campaigns.json").exists()
    assert not (run / "suites").exists()
    assert OmegaConf.load(run / "alpasim.yaml").scenes.suite_configs[0].csv_path == str(source)


def test_partial_submission_keeps_plan_and_first_job(conflicting_suite):
    config, directory, _ = conflicting_suite
    _executable(
        directory / "bin/sbatch",
        "import os\nif 'part-01' in os.environ['LOGDIR']: raise SystemExit(1)\nprint(100)\n",
    )
    with pytest.raises(subprocess.CalledProcessError):
        launch(config)
    run = directory / "runs/demo"
    assert json.loads((run / "part-00/launch.json").read_text())["slurm_job_id"] == "100"
    assert json.loads((run / "part-01/launch.json").read_text())["status"] == "submission_failed"
    assert (run / "part-02/suites/edits.csv").is_file()
    assert not (run / "part-02/launch.json").exists()
    with pytest.raises(FileExistsError):
        launch(config)


@pytest.mark.parametrize("config_name", ["closed_loop", "eval/open_loop"])
@pytest.mark.parametrize("name,preset", [("a2e", "alpamayo2_edge_public_2601"), ("qwen_drive", "qwen_drive")])
def test_policy_selects_matching_driver_preset_and_checkpoint(config_name, name, preset):
    """Both tutorial entry points switch the model and its weights together."""
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None
    ):
        config = compose(config_name=config_name, overrides=[f"policy={name}"])
    assert config.alpasim.overrides[0] == f"+exp/presets={preset}"
    assert config.checkpoint_path == config.models[name].checkpoint_path
    assert config.checkpoint_path.endswith(config.models[name].revision)
