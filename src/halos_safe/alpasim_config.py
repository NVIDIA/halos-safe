# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose AlpaSim presets in the prepared simulator environment."""

import json
import os
import subprocess
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def compose_alpasim_config(
    config: DictConfig, output_dir: Path, resolve: bool = True, *, package: str | None = None
) -> DictConfig:
    """Resolve the AlpaSim experiment without starting services or loading weights.

    Args:
        config: Halos configuration with paths.alpasim_root and AlpaSim overrides.
        output_dir: Absolute directory used for AlpaSim simulation artifacts.
        resolve: Resolve interpolation for open-loop inference; preserve it in run snapshots.
        package: Optionally read just one AlpaSim config section.

    Returns:
        AlpaSim configuration, including its shared driver configuration.
    """
    root = Path(config.paths.alpasim_root).expanduser().resolve()
    python = root / ".venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Prepare the AlpaSim environment first: {python}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    if revision != config.alpasim.revision:
        raise ValueError(f"Expected AlpaSim {config.alpasim.revision}; found {revision} at {root}")
    command = [
        str(python),
        "-m",
        "alpasim_wizard",
        "--cfg",
        "job",
        *(["--package", package] if package else []),
        *(["--resolve"] if resolve else []),
        f"deploy={config.alpasim.deploy}",
        f"topology={config.alpasim.topology}",
        *list(config.alpasim.overrides),
        *list(OmegaConf.select(config, "alpasim.deployment_overrides", default=[])),
        *list(OmegaConf.select(config, "suite.alpasim_overrides", default=[])),
        *list(OmegaConf.select(config, "simulation.alpasim_overrides", default=[])),
        *list(config.alpasim.extra_overrides),
        *(
            [f"driver.model.checkpoint_path={json.dumps(str(config.checkpoint_path))}"]
            if config.checkpoint_path is not None else []
        ),
        f"wizard.log_dir={json.dumps(str(output_dir))}",
    ]
    project_root = Path(__file__).resolve().parents[2]
    config_dir = project_root / "configs/wizard"
    command.append(f"+defines.halos_root={json.dumps(str(project_root))}")
    command.append(f"hydra.searchpath=[{json.dumps('file://' + str(config_dir))}]")
    result = subprocess.run(
        command, cwd=root, env=alpasim_environment(), capture_output=True, text=True, check=True
    )
    alpasim_config: DictConfig = OmegaConf.create(result.stdout)
    if not resolve and package is None:
        # AlpaSim enum fields need their schema restored when the snapshot is reloaded.
        alpasim_config = OmegaConf.merge({"defaults": ["config_schema", "_self_"]}, alpasim_config)
    return alpasim_config


def alpasim_environment() -> dict[str, str]:
    """Keep AlpaSim launches independent of the caller's Python and Slurm step state."""
    dropped = {
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "PYTHONPATH",
        "PYTHONHOME",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
    }
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in dropped and not key.startswith(("PMIX_", "SLURM_STEP_"))
    }
    environment["UV_NO_SYNC"] = "1"
    return environment
