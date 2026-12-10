# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check verified table downloads without Hugging Face or GitHub access."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_tutorial", PROJECT / "scripts/download_tutorial.py")
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    source = tmp_path / "source"
    source.mkdir()
    payload = b"PAR1-example-payload-PAR1"
    (source / "pairs.parquet").write_bytes(payload)
    manifest = [{"filename": "pairs.parquet", "bytes": len(payload),
                 "sha256": hashlib.sha256(payload).hexdigest()}]
    (project / "configs/tutorial_data.json").write_text(json.dumps({"revision": "test", "files": manifest}))
    monkeypatch.setattr(downloader, "__file__", str(project / "scripts/download_tutorial.py"))
    cfg = OmegaConf.create({"paths": {"tutorial_data_root": str(tmp_path / "destination")},
                           "tables": {"repository": source.as_uri()},
                           "dry_run": False})
    run = downloader.subprocess.run

    def local_transfer(args, **kwargs):
        if args[:3] != ["git", "lfs", "smudge"]:
            return run(args, **kwargs)
        assert args[3:] == ["--", "data/tutorial/pairs.parquet"]
        assert kwargs["input"].decode().splitlines() == [
            "version https://git-lfs.github.com/spec/v1",
            f"oid sha256:{manifest[0]['sha256']}",
            f"size {len(payload)}",
        ]
        kwargs["stdout"].write((source / "pairs.parquet").read_bytes())

    monkeypatch.setattr(downloader.subprocess, "run", local_transfer)
    return cfg, source, Path(cfg.paths.tutorial_data_root), payload


def test_verified_download_and_offline_reuse(tables, monkeypatch):
    cfg, source, root, payload = tables
    downloader.download_tables(cfg)
    assert (root / "pairs.parquet").read_bytes() == payload
    assert json.loads((root / "tutorial-data-download.json").read_text())["revision"] == "test"
    (source / "pairs.parquet").unlink()
    monkeypatch.setattr(downloader.subprocess, "run", lambda *a, **kw: pytest.fail("Git called"))
    downloader.download_tables(cfg)
    assert not list(root.glob("*.part"))


def test_bad_payload_never_published(tables):
    cfg, source, root, _ = tables
    (source / "pairs.parquet").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="mismatch"):
        downloader.download_tables(cfg)
    assert not (root / "pairs.parquet").exists()
    assert not (root / "tutorial-data-download.json").exists()
    assert not list(root.glob("*.part"))


def test_existing_conflict_is_preserved(tables):
    cfg, _, root, _ = tables
    root.mkdir()
    path = root / "pairs.parquet"
    path.write_bytes(b"user data")
    with pytest.raises(ValueError, match="mismatch"):
        downloader.download_tables(cfg)
    assert path.read_bytes() == b"user data"


def test_dry_run_needs_no_network_or_destination(tables):
    cfg, source, root, _ = tables
    cfg.dry_run = True
    (source / "pairs.parquet").unlink()
    downloader.download_tables(cfg)
    assert not root.exists()


def test_tables_only_does_not_call_scene_downloader(monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(PROJECT / "configs")):
        cfg = compose(config_name="download_tutorial", overrides=["scenes=false"])
    calls = []
    monkeypatch.setattr(downloader, "download_tables", lambda config: calls.append("tables"))
    monkeypatch.setattr(downloader, "download_scenes", lambda config: pytest.fail("scene download called"))
    downloader.main.__wrapped__(cfg)
    assert calls == ["tables"]
    assert cfg.tables.repository == "https://github.com/NVlabs/x4val.git"


def test_same_size_corruption_rejected(tables):
    cfg, source, root, payload = tables
    (source / "pairs.parquet").write_bytes(b"X" * len(payload))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        downloader.download_tables(cfg)
    assert not (root / "pairs.parquet").exists()
    assert not list(root.glob("*.part"))


def test_scenes_only_does_not_call_table_downloader(monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(PROJECT / "configs")):
        cfg = compose(config_name="download_tutorial", overrides=["tables.enabled=false"])
    calls = []
    monkeypatch.setattr(downloader, "download_tables", lambda config: pytest.fail("table download called"))
    monkeypatch.setattr(downloader, "download_scenes", lambda config: calls.append("scenes"))
    downloader.main.__wrapped__(cfg)
    assert calls == ["scenes"]
