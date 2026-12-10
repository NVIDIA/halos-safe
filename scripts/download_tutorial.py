# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = "==3.12.*"
# dependencies = ["hydra-core==1.3.2", "huggingface-hub>=1.0,<2"]
# ///
"""Download tutorial scene assets and verified X4Val evaluation tables."""

from __future__ import annotations

import csv
import errno
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import UUID

import hydra
import yaml
from huggingface_hub import HfApi, hf_hub_download
from omegaconf import DictConfig


def select_scenes(manifest: Path, artifact_uuids: list[str]) -> list[dict[str, str]]:
    """Return requested manifest rows in order, requiring unique edited assets."""
    if not artifact_uuids or len(set(artifact_uuids)) != len(artifact_uuids):
        raise ValueError("Require a nonempty list of unique artifact UUIDs")
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_uuid = {row["artifact_uuid"]: row for row in rows}
    if len(by_uuid) != len(rows):
        raise ValueError("Manifest contains duplicate artifact UUIDs")
    selected = [by_uuid[artifact_uuid] for artifact_uuid in artifact_uuids]
    for row in selected:
        UUID(row["artifact_uuid"])
        UUID(row["source_clip_id"])
        path = PurePosixPath(row["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe manifest path: {path}")
        if path.name != f"{row['artifact_uuid']}.usdz":
            raise ValueError(f"Scene filename disagrees with artifact UUID: {path}")
    return selected


def verify_file(path: Path, size: int, sha256: str) -> None:
    """Require the downloaded file's size and SHA-256 to match release metadata."""
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"SHA-256 mismatch: {path}")


def save_manifest(source: Path, destination: Path, receipt: Path) -> str:
    """Publish the small release manifest, preserving files outside the download receipt."""
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if destination.exists() and not destination.is_symlink():
        existing = hashlib.sha256(destination.read_bytes()).hexdigest()
        if existing == digest:
            return digest
        if not receipt.is_file() or json.loads(receipt.read_text()).get("manifest_sha256") != existing:
            raise FileExistsError(f"Conflicting release manifest: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / destination.name
        staged.write_bytes(data)
        staged.replace(destination)
    return digest


def download_tables(config: DictConfig) -> None:
    """Fetch the seven release tables, verifying bytes before publishing each file."""
    manifest_path = Path(__file__).resolve().parents[1] / "configs/tutorial_data.json"
    manifest = json.loads(manifest_path.read_text())
    assets = manifest["files"]
    root = Path(config.paths.tutorial_data_root).expanduser().absolute()
    repository = str(config.tables.repository)
    missing = []
    print(f"Tutorial tables: {len(assets)} files, "
          f"{sum(asset['bytes'] for asset in assets) / 1e6:.2f} MB -> {root}")
    for asset in assets:
        relative = PurePosixPath(asset["filename"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe table path: {relative}")
        destination = root / relative
        if destination.exists() or destination.is_symlink():
            verify_file(destination, asset["bytes"], asset["sha256"])
        else:
            missing.append(asset)
    if config.dry_run:
        print(f"Preview only; no tables downloaded. Source: {repository}")
        return

    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "tutorial-data-download.json"
    with TemporaryDirectory(dir=root) as scratch:
        staging = Path(scratch)
        if missing:
            # Git LFS uses the remote for authentication and endpoint discovery.
            # The manifest supplies the pointers, so no Git history or checkout is needed.
            subprocess.run(["git", "init", "--quiet"], cwd=staging, check=True)
            subprocess.run(["git", "remote", "add", "origin", repository], cwd=staging, check=True)
        for asset in missing:
            filename = asset["filename"]
            pointer = (
                "version https://git-lfs.github.com/spec/v1\n"
                f"oid sha256:{asset['sha256']}\nsize {asset['bytes']}\n"
            )
            temporary = staging / "table.part"
            with temporary.open("wb") as stream:
                subprocess.run(
                    ["git", "lfs", "smudge", "--", f"data/tutorial/{filename}"],
                    cwd=staging, input=pointer.encode("ascii"), stdout=stream, check=True,
                    env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"},
                )
            verify_file(temporary, asset["bytes"], asset["sha256"])
            destination = root / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                destination.hardlink_to(temporary)
            except FileExistsError:
                verify_file(destination, asset["bytes"], asset["sha256"])
            temporary.unlink()
        staged_receipt = staging / receipt.name
        staged_receipt.write_text(json.dumps({
            "source": repository, "revision": manifest["revision"], "files": assets,
        }, indent=2) + "\n")
        staged_receipt.replace(receipt)
    print(f"Verified {len(assets)} tutorial tables. Receipt: {receipt}")


def download_scene(asset: dict, directory: Path) -> Path:
    """Download a verified regular USDZ, adopting valid links from earlier downloads."""
    path = directory / asset["filename"]
    if not path.exists():
        # A dangling legacy link must never become an HF download destination.
        # Download beside it so the old link survives an interrupted transfer.
        location = TemporaryDirectory(dir=path.parent) if path.is_symlink() else nullcontext(directory)
        with location as local_dir:
            downloaded = Path(hf_hub_download(
                repo_id=asset["repo_id"], repo_type="dataset", revision=asset["revision"],
                filename=asset["filename"], local_dir=Path(local_dir),
            ))
            verify_file(downloaded, asset["bytes"], asset["sha256"])
            if downloaded != path:
                downloaded.replace(path)
        return path
    verify_file(path, asset["bytes"], asset["sha256"])
    if path.is_symlink():
        # HF local_dir may reuse a matching symlink. Materialize it before giving
        # NuRec the path, retaining the existing inode when both directories allow it.
        source = path.resolve(strict=True)
        with TemporaryDirectory(dir=path.parent) as scratch:
            staged = Path(scratch) / path.name
            try:
                staged.hardlink_to(source)
            except OSError as exc:
                if exc.errno not in {
                    errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.EMLINK,
                }:
                    raise
                shutil.copyfile(source, staged)
            staged.replace(path)
    return path


def update_catalog(path: Path, rows: list[dict]) -> None:
    """Index downloaded assets by UUID, retaining previously staged suites."""
    indexed = {}
    if path.exists():
        with path.open(newline="") as stream:
            indexed = {row["uuid"]: row for row in csv.DictReader(stream)}
    for row in rows:
        indexed.setdefault(row["uuid"], {}).update(row)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        fields = dict.fromkeys(key for row in indexed.values() for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(indexed.values())
    temporary.replace(path)


def download_scenes(config: DictConfig) -> None:
    """Preflight both repositories, preview sizes, then download and verify selected USDZs.

    Hugging Face handles authentication and interrupted downloads.
    Each dataset directory preserves its repository paths and local artifact catalog.
    A completion receipt records each scene/source pairing and immutable revision.
    """
    transfer_suite = config.tutorial_suites.transfer
    nurec_suite = config.tutorial_suites.nurec
    transfer = transfer_suite.download
    nurec = nurec_suite.download
    project_root = Path(__file__).resolve().parents[1]
    suite_rows = []
    for suite in (transfer_suite, nurec_suite):
        with (project_root / suite.csv_path).open(newline="") as stream:
            suite_rows.append(list(csv.DictReader(stream)))
    edited_rows, original_rows = suite_rows
    # A recorded source may have several edits, or no published reconstruction.
    sources = list(dict.fromkeys(row["clip_id"] for row in edited_rows))
    originals = [row["clip_id"] for row in original_rows]
    selected_originals = set(originals)
    if not originals or originals != [clip for clip in sources if clip in selected_originals]:
        raise ValueError("Nominal suite must list distinct transfer sources in matching order")
    revisions = [transfer.revision, nurec.revision]
    revisions.extend(pin.revision for pin in nurec.get("archive_overrides", {}).values())
    for revision in revisions:
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Dataset revisions must be full commit hashes")
    manifest = Path(hf_hub_download(
        repo_id=transfer.repo_id, repo_type="dataset", revision=transfer.revision,
        filename=transfer.manifest,
    ))
    selected = select_scenes(manifest, [row["uuid"] for row in edited_rows])
    for scene, suite_row in zip(selected, edited_rows, strict=True):
        if suite_row["clip_id"] != f"clipgt-{scene['source_clip_id']}":
            raise ValueError(f"Suite clip disagrees with release manifest: {suite_row}")
    api = HfApi()
    assets = []
    directories = {
        suite.download.repo_id: Path(suite.artifact_dir).expanduser().absolute()
        for suite in (transfer_suite, nurec_suite)
    }
    manifest_by_uuid = {row["artifact_uuid"]: row for row in selected}
    for suite, rows in ((transfer_suite, edited_rows), (nurec_suite, original_rows)):
        dataset = suite.download
        batches = {}
        for row in rows:
            pin = dataset.get("archive_overrides", {}).get(row["uuid"], dataset)
            revision = pin.revision
            if suite is transfer_suite:
                filename = manifest_by_uuid[row["uuid"]]["path"]
            else:
                clip = str(UUID(row["clip_id"].removeprefix("clipgt-")))
                filename = f"{pin.scene_dir}/{clip}/{clip}.usdz"
            batches.setdefault(revision, []).append((row, filename))

        for revision, entries in batches.items():
            filenames = [filename for _, filename in entries]
            remote_files = {file.path: file for file in api.get_paths_info(
                dataset.repo_id, filenames, repo_type="dataset", revision=revision,
            )}
            for row, filename in entries:
                remote = remote_files.get(filename)
                if remote is None or remote.lfs is None:
                    raise ValueError(f"Missing scene or LFS checksum in {dataset.repo_id}: {filename}")
                if suite is transfer_suite:
                    scene = manifest_by_uuid[row["uuid"]]
                    if remote.size != int(scene["bytes"]) or remote.lfs.sha256 != scene["sha256"]:
                        raise ValueError(f"Manifest disagrees with repository metadata: {filename}")
                destination = directories[dataset.repo_id] / filename
                assets.append({
                    "clip_id": row["clip_id"], "uuid": row["uuid"],
                    "repo_id": dataset.repo_id, "revision": revision, "filename": filename,
                    "bytes": remote.size, "sha256": remote.lfs.sha256, "destination": str(destination),
                })

    total = sum(asset["bytes"] for asset in assets)
    print(f"{len(selected)} transferred scenes + {len(originals)} nominal scenes: "
          f"{total / 1e9:.2f} GB total (cached files are reused).")
    for row in selected:
        print(f"  {row['artifact_uuid']} -> {row['source_clip_id']} "
              f"{row['scenario_tags']}")
    print(f"Transferred scenes: {transfer_suite.artifact_dir}")
    print(f"Nominal scenes: {nurec_suite.artifact_dir}")
    if config.dry_run:
        print("Preview only; no scene archives downloaded.")
        return

    transfer_root = directories[transfer.repo_id]
    # Serialize writers to the same dataset so conflicting pins cannot replace a
    # file between checksum verification and catalog publication.
    with ExitStack() as locks:
        for directory in sorted({root.resolve() for root in directories.values()}):
            directory.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((directory / "clip_catalog.csv.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)

        catalogs = {}
        for asset in assets:
            path = download_scene(asset, directories[asset["repo_id"]])
            with zipfile.ZipFile(path) as archive:
                metadata = yaml.safe_load(archive.read("metadata.yaml"))
            if metadata["uuid"] != asset["uuid"] or metadata["scene_id"] != asset["clip_id"]:
                raise ValueError(f"USDZ identity disagrees with suite: {asset['filename']}")
            catalogs.setdefault(asset["repo_id"], []).append({
                "uuid": asset["uuid"],
                "clip_id": asset["clip_id"],
                "nre_version_string": metadata["version_string"],
                "path": asset["destination"],
                "last_modified": datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "artifact_repository": "local",
                "hf_revision": "",
            })
        for suite in (transfer_suite, nurec_suite):
            catalog = directories[suite.download.repo_id] / "clip_catalog.csv"
            update_catalog(catalog, catalogs[suite.download.repo_id])
        receipt = transfer_root / "tutorial-download.json"
        manifest_digest = save_manifest(manifest, transfer_root / transfer.manifest, receipt)
        with TemporaryDirectory(dir=transfer_root) as scratch:
            staged = Path(scratch) / receipt.name
            staged.write_text(json.dumps({
                "manifest_sha256": manifest_digest, "scenes": selected, "files": assets,
            }, indent=2) + "\n")
            staged.replace(receipt)
    print(f"Verified {len(assets)} scene archives. Receipt: {receipt}")


@hydra.main(version_base=None, config_path="../configs", config_name="download_tutorial")
def main(config: DictConfig) -> None:
    """Download scene assets and prepared statistical evaluation tables."""
    if config.tables.enabled:
        download_tables(config)
    if config.scenes:
        download_scenes(config)


if __name__ == "__main__":
    main()
