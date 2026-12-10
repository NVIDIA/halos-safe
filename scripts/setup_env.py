#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = "==3.12.*"
# dependencies = ["hydra-core==1.3.2", "huggingface-hub>=1.0,<2"]
# ///
"""Prepare Halos runtime, Halos Data Science, pinned AlpaSim, and tutorial models."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import hydra
from huggingface_hub import snapshot_download
from omegaconf import DictConfig


def run(
    command: list[str], *, cwd: Path, environment: dict[str, str], dry_run: bool
) -> None:
    """Print a setup command and execute it unless previewing."""
    print(f"[{cwd}] {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=cwd, env=environment, check=True)


def prepare_qwen_plugin(project: Path, alpasim: Path, *, dry_run: bool) -> None:
    """Add the tutorial plugin to the pinned Wizard and Docker build context."""
    source = project / "plugins/qwen_drive"
    destination = alpasim / "plugins/qwen_drive"
    patch = project / "scripts/alpasim-qwen.patch"
    print(f"Prepare Qwen plugin: {source} -> {destination}", flush=True)
    if dry_run and not alpasim.exists():
        return

    # Accept a clean checkout or exactly the build changes from an earlier setup.
    changes = subprocess.check_output(
        ["git", "diff", "HEAD", "--no-ext-diff", "--no-color", "--abbrev=7"], cwd=alpasim
    )
    if changes and changes != patch.read_bytes():
        raise ValueError(f"AlpaSim checkout has other tracked edits; preserve them first: {alpasim}")

    # Copy only package inputs. Refuse to overwrite a locally edited or foreign plugin.
    files = [Path("pyproject.toml")]
    files.extend(
        path.relative_to(source)
        for path in (source / "src/halos_qwen_drive").rglob("*")
        if path.suffix in {".py", ".yaml"}
    )
    for relative in files:
        target = destination / relative
        if target.exists() and target.read_bytes() != (source / relative).read_bytes():
            raise FileExistsError(f"Conflicting AlpaSim plugin file: {target}")
    if dry_run:
        return
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    if not changes:
        subprocess.run(["git", "apply", str(patch)], cwd=alpasim, check=True)


@hydra.main(version_base=None, config_path="../configs", config_name="setup_env")
def main(config: DictConfig) -> None:
    """Install the tutorial environments and cache their pinned model weights.

    Existing simulator checkouts must match the pinned commit and have only the
    expected tutorial build changes. Model snapshots remain in the Hugging Face cache.
    """
    if sys.platform != "linux":
        raise RuntimeError("The tutorial environments require Linux")
    for executable in ("uv", "git", "git-lfs"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Install {executable} before running setup_env.py")
    revision = str(config.alpasim.revision)
    models = [config.models.a2e, config.models.reasoner, config.models.harmonizer]
    prepare_qwen = platform.machine() == "x86_64"
    if prepare_qwen:
        models.append(config.models.qwen_drive)
    for pin in [revision, *(model.revision for model in models)]:
        if len(pin) != 40 or any(character not in "0123456789abcdef" for character in pin):
            raise ValueError("Simulator and model revisions must be full commit hashes")

    project = Path(__file__).resolve().parents[1]
    alpasim = Path(config.paths.alpasim_root).expanduser().absolute()
    serving = Path(config.paths.envs_root).expanduser().absolute() / "reasoner-serving"
    environment = dict(os.environ)
    for name in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)

    if alpasim.exists():
        if not (alpasim / ".git").exists():
            raise FileExistsError(f"AlpaSim destination is not a Git checkout: {alpasim}")
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=alpasim, env=environment, text=True
        ).strip()
        if actual != revision:
            raise ValueError(f"Expected AlpaSim {revision}; found {actual} at {alpasim}")
        if not prepare_qwen and subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=alpasim, env=environment, text=True,
        ).strip():
            raise ValueError(f"AlpaSim checkout has tracked edits; preserve them first: {alpasim}")
    else:
        if not config.dry_run:
            alpasim.parent.mkdir(parents=True, exist_ok=True)
        clone_environment = {**environment, "GIT_LFS_SKIP_SMUDGE": "1"}
        run([
            "git", "clone", "--no-checkout", "--filter=blob:none", "--depth=1",
            config.alpasim.repository, str(alpasim),
        ], cwd=project, environment=clone_environment, dry_run=config.dry_run)
        run([
            "git", "fetch", "--depth=1", "origin", revision,
        ], cwd=alpasim, environment=clone_environment, dry_run=config.dry_run)
        run([
            "git", "checkout", "--detach", revision,
        ], cwd=alpasim, environment=clone_environment, dry_run=config.dry_run)

    if prepare_qwen:
        prepare_qwen_plugin(project, alpasim, dry_run=config.dry_run)

    # Only the selected commit's LFS data, including navigation and ego textures.
    run([
        "git", "lfs", "pull", "--include=*", "--exclude=",
    ], cwd=alpasim, environment=environment, dry_run=config.dry_run)

    for root, target, extras in (
        (project, project / ".venv", ["runtime", "reasoner", "data-science"]),
        (project, serving, ["reasoner-serving"]),
        (alpasim, alpasim / ".venv", ["wizard", "qwen-config"] if prepare_qwen else ["wizard"]),
    ):
        command = ["uv", "sync", "--project", str(root), "--python", "3.12", "--no-dev"]
        # The Qwen plugin changes the AlpaSim workspace on x86-64.
        if (root / "uv.lock").is_file() and (root != alpasim or not prepare_qwen):
            command.append("--frozen")
        for extra in extras:
            command.extend(["--extra", extra])
        print(f"Environment: {target}", flush=True)
        run(
            command, cwd=project,
            environment={**environment, "UV_PROJECT_ENVIRONMENT": str(target)},
            dry_run=config.dry_run,
        )

    for model in models:
        print(f"Model: {model.repo_id}@{model.revision} -> Hugging Face cache", flush=True)
        if config.dry_run:
            continue
        cached = snapshot_download(
            repo_id=model.repo_id, revision=model.revision,
            cache_dir=config.models.hub_cache,
            allow_patterns=model.get("allow_patterns"),
        )
        print(f"Cached snapshot: {cached}", flush=True)

    if config.dry_run:
        print("Preview only; environments and models were not downloaded or installed.")
    else:
        print(f"Halos runtime, Halos Safety Reasoner evidence and Halos Data Science: {project / '.venv/bin/python'}")
        print(f"Halos Safety Reasoner serving: {serving / 'bin/python'}")
        print(f"AlpaSim Wizard: {alpasim / '.venv/bin/python'}")
        print("Setup complete. Tutorial scenes are downloaded separately with download_tutorial.py.")


if __name__ == "__main__":
    main()
