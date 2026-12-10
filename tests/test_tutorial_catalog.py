# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tutorial downloads preserve variants, mixed archive revisions, and prior catalogs."""

import csv
import errno
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import yaml
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_tutorial", ROOT / "scripts/download_tutorial.py")
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("dataset", ["transfer", "nurec"])
def test_tutorial_suite_reuses_selection_in_downloader_and_launcher(dataset):
    csv_path = f"scenes/closed_loop/tutorial_{dataset}.csv"
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        download = compose(
            config_name="download_tutorial",
            overrides=[f"tutorial_suites.{dataset}.csv_path={csv_path}"],
        )
        launch = compose(
            config_name="closed_loop",
            overrides=[f"suite=tutorial_{dataset}", f"suite.csv_path={csv_path}"],
        )
    suite = download.tutorial_suites[dataset]
    assert suite.download == launch.suite.download
    assert list(suite.alpasim_overrides) == list(launch.suite.alpasim_overrides)
    assert f'+defines.halos_suite_csv="{csv_path}"' in suite.alpasim_overrides
    assert f'+defines.halos_tutorial_artifacts="{launch.suite.artifact_dir}"' in suite.alpasim_overrides


@pytest.mark.parametrize("dry_run", [True, False])
def test_download_variants_and_archived_original_preserves_catalog(tmp_path, monkeypatch, dry_run):
    """Two edits share one archived original; switching selections retains staged assets."""
    clip = "5b5f9d86-b5c3-4612-bdc5-c1d877e0ae20"
    nominal = "d4c6c9c2-dce9-4d58-b58e-aafb359ef98d"
    edits = ["ea8beb4e-d7c2-524a-b5cb-c641aa128322", "1255afab-19ab-5ec6-b81d-bb048153ed97"]
    transfer_csv, nurec_csv = tmp_path / "transfer.csv", tmp_path / "nurec.csv"
    write_csv(transfer_csv, [dict(clip_id=f"clipgt-{clip}", uuid=uuid, event_t0_us="AUTO") for uuid in edits])
    write_csv(nurec_csv, [dict(clip_id=f"clipgt-{clip}", uuid=nominal, event_t0_us="AUTO")])
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        config = compose(config_name="download_tutorial", overrides=[
            f"paths.data_root={tmp_path / 'data'}", "tables.enabled=false",
        ])
    config.dry_run = dry_run
    transfer, nurec = config.tutorial_suites.transfer, config.tutorial_suites.nurec
    transfer.csv_path, nurec.csv_path = str(transfer_csv), str(nurec_csv)
    archived_revision = "a" * 40
    nurec.download.archive_overrides = {nominal: {"revision": archived_revision, "scene_dir": "older"}}
    artifacts = {}
    manifest_rows = []
    for uuid in [*edits, nominal]:
        archive = tmp_path / f"{uuid}.usdz"
        with ZipFile(archive, "w") as package:
            package.writestr("metadata.yaml", yaml.safe_dump({
                "uuid": uuid, "scene_id": f"clipgt-{clip}", "version_string": "26.04",
            }))
        is_edit = uuid in edits
        repo = transfer.download.repo_id if is_edit else nurec.download.repo_id
        revision = transfer.download.revision if is_edit else archived_revision
        filename = f"scenes/{uuid}.usdz" if is_edit else f"older/{clip}/{clip}.usdz"
        blob = tmp_path / "blobs" / hashlib.sha256(archive.read_bytes()).hexdigest()
        blob.parent.mkdir(exist_ok=True)
        archive.rename(blob)
        archive.symlink_to(blob)
        artifacts[repo, revision, filename] = archive
        if is_edit:
            manifest_rows.append(dict(
                artifact_uuid=uuid, source_clip_id=clip, path=filename,
                bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                scenario_tags="cut_in",
            ))
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, manifest_rows)
    downloaded = []

    def download(repo_id, filename, *, revision, repo_type, local_dir=None):
        assert repo_type == "dataset"
        if filename == transfer.download.manifest:
            return str(manifest)
        downloaded.append((repo_id, revision, filename))
        expected_root = transfer.artifact_dir if repo_id == transfer.download.repo_id else nurec.artifact_dir
        assert local_dir == Path(expected_root)
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifacts[repo_id, revision, filename], path)
        return str(path)

    class API:
        def get_paths_info(self, repo, filenames, *, repo_type, revision):
            assert repo_type == "dataset"
            return [SimpleNamespace(
                path=name, size=artifacts[repo, revision, name].stat().st_size,
                lfs=SimpleNamespace(sha256=hashlib.sha256(artifacts[repo, revision, name].read_bytes()).hexdigest()),
            ) for name in filenames]

    monkeypatch.setattr(downloader, "hf_hub_download", download)
    monkeypatch.setattr(downloader, "HfApi", API)
    for suite in [transfer, nurec]:
        directory = Path(suite.artifact_dir)
        directory.mkdir(parents=True)
        write_csv(directory / "clip_catalog.csv", [{"uuid": "previous", "clip_id": "clipgt-previous"}])
    old_manifest = tmp_path / "old-manifest.csv"
    old_manifest.write_text("old release\n")
    manifest_link = Path(transfer.artifact_dir) / transfer.download.manifest
    manifest_link.parent.mkdir(parents=True, exist_ok=True)
    manifest_link.symlink_to(old_manifest)
    # The data setup must work before a simulator checkout even exists.
    simulator = Path(config.paths.alpasim_root)
    assert not simulator.exists()
    nominal_file = f"older/{clip}/{clip}.usdz"
    old_blob = artifacts[nurec.download.repo_id, archived_revision, nominal_file].resolve()
    dataset_file = Path(nurec.artifact_dir) / nominal_file
    dataset_file.parent.mkdir(parents=True)
    dataset_file.symlink_to(old_blob)
    downloader.main.__wrapped__(config)
    if dry_run:
        assert manifest_link.resolve() == old_manifest
    else:
        assert not manifest_link.is_symlink() and manifest_link.read_bytes() == manifest.read_bytes()
    assert len(downloaded) == (0 if dry_run else 2)
    assert not simulator.exists()
    if dry_run:
        assert dataset_file.resolve() == old_blob
    for suite in [transfer, nurec]:
        rows = read_csv(Path(suite.artifact_dir) / "clip_catalog.csv")
        assert rows[0]["uuid"] == "previous"
        assert len(rows) == (1 if dry_run else 1 + (2 if suite is transfer else 1))
    if not dry_run:
        receipt = json.loads((Path(transfer.artifact_dir) / "tutorial-download.json").read_text())
        assert {row["uuid"] for row in receipt["files"]} == {*edits, nominal}
        original, = [row for row in receipt["files"] if row["uuid"] == nominal]
        assert original["revision"] == archived_revision
        for asset in receipt["files"]:
            path = Path(asset["destination"])
            assert path.is_file() and not path.is_symlink() and path.suffix == ".usdz"
            suite = transfer if asset["uuid"] in edits else nurec
            catalog = read_csv(Path(suite.artifact_dir) / "clip_catalog.csv")
            row, = [row for row in catalog if row["uuid"] == asset["uuid"]]
            assert row["path"] == str(path) and row["artifact_repository"] == "local"
        downloader.main.__wrapped__(config)
        assert len(downloaded) == 2
        assert not simulator.exists()
        assert len(read_csv(Path(transfer.artifact_dir) / "clip_catalog.csv")) == 3


@pytest.mark.parametrize("cross_device", [False, True])
def test_materialize_legacy_dataset_link(tmp_path, monkeypatch, cross_device):
    """Adopt a verified old dataset link without changing its target."""
    old_archive = tmp_path / "previous-cache" / "uuid.usdz"
    old_archive.parent.mkdir()
    old_archive.write_bytes(b"scene archive")
    dataset = tmp_path / "nominal.usdz"
    dataset.symlink_to(old_archive)
    asset = dict(filename=dataset.name, bytes=old_archive.stat().st_size,
                 sha256=hashlib.sha256(old_archive.read_bytes()).hexdigest())

    def reject_link(*args):
        raise OSError(errno.EXDEV, "cross-device link")

    if cross_device:
        monkeypatch.setattr(Path, "hardlink_to", reject_link)
    assert downloader.download_scene(asset, tmp_path) == dataset
    assert not dataset.is_symlink() and dataset.read_bytes() == old_archive.read_bytes()
    assert dataset.samefile(old_archive) == (not cross_device)


@pytest.mark.parametrize("symlink", [False, True])
def test_existing_conflicting_scene_is_preserved(tmp_path, symlink):
    path = tmp_path / "scene.usdz"
    target = tmp_path / "existing"
    target.write_bytes(b"old")
    if symlink:
        path.symlink_to(target)
    else:
        path.write_bytes(b"old")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        downloader.download_scene(dict(filename=path.name, bytes=3, sha256="0" * 64), tmp_path)
    assert path.is_symlink() == symlink and path.read_bytes() == b"old"


def test_redownload_dangling_dataset_link(tmp_path, monkeypatch):
    missing = tmp_path / "missing-cache-blob"
    path = tmp_path / "nominal.usdz"
    path.symlink_to(missing)
    data = b"verified scene"
    asset = dict(repo_id="demo/scenes", revision="a" * 40, filename=path.name,
                 bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def download(*, local_dir, filename, **kwargs):
        staged = local_dir / filename
        assert staged != path
        staged.write_bytes(data)
        return str(staged)

    monkeypatch.setattr(downloader, "hf_hub_download", download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        downloader.download_scene({**asset, "sha256": "0" * 64}, tmp_path)
    assert path.is_symlink() and not missing.exists()
    assert downloader.download_scene(asset, tmp_path) == path
    assert not path.is_symlink() and path.read_bytes() == data and not missing.exists()


def test_conflicting_regular_manifest_is_preserved(tmp_path):
    source, destination = tmp_path / "release.csv", tmp_path / "user.csv"
    receipt = tmp_path / "receipt.json"
    source.write_text("release")
    destination.write_text("user")
    with pytest.raises(FileExistsError):
        downloader.save_manifest(source, destination, receipt)
    assert destination.read_text() == "user"
    receipt.write_text(json.dumps({"manifest_sha256": hashlib.sha256(b"user").hexdigest()}))
    digest = downloader.save_manifest(source, destination, receipt)
    assert destination.read_text() == "release" and digest == hashlib.sha256(b"release").hexdigest()


def test_revised_catalog_and_default_pair():
    """All 16 edits have nominal identities and pinned windows, including the shared source."""
    directory = ROOT / "scenes/closed_loop"
    edits = read_csv(directory / "tutorial_transfer.csv")
    originals = read_csv(directory / "tutorial_nurec.csv")
    windows = read_csv(directory / "tutorial_windows.csv")
    assert len(edits) == 16
    assert len(originals) == 15
    assert len({row["clip_id"] for row in edits}) == 15
    assert {(row["clip_id"], row["uuid"]) for row in edits} == {
        (row["clip_id"], row["transfer_uuid"]) for row in windows
    }
    assert {(row["clip_id"], row["uuid"]) for row in originals} == {
        (row["clip_id"], row["nominal_uuid"]) for row in windows
    }
    nominal, = read_csv(directory / "demo_nurec.csv")
    transfer, = read_csv(directory / "demo_transfer.csv")
    assert nominal == originals[0] and transfer == edits[0]
    assert all(int(row["event_t0_us"]) >= 30000 for row in originals)
    # Explicit shutter-close offsets give both assets the same 30 ms exposure
    # starting at the edit's first rig pose, independently of recorded cameras.
    assert all(int(row["event_t0_us"]) == 30000 for row in edits)
    edited_offsets = {row["uuid"]: int(row["event_t0_us"]) for row in edits}
    for window in windows:
        available_us = int(window["end_us"]) - int(window["start_us"])
        assert edited_offsets[window["transfer_uuid"]] + 80 * 100000 <= available_us
    # The nominal first exposure opens at the first rig pose of the cut-in edit.
    assert 9913900000 + int(nominal["event_t0_us"]) - 30000 == int(windows[0]["start_us"])
