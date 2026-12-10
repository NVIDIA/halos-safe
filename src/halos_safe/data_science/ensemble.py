# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Average independently initialized X4Val pretrain/finetune backbones."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from x4val.base import LearningAlgorithm, MetricPredictor
from x4val.learning.neural import PretrainFinetune


class EnsemblePredictor:
    def __init__(self, members: Sequence[MetricPredictor]):
        self.members = tuple(members)

    def predict(
        self, features: pd.DataFrame, control_variates: pd.DataFrame
    ) -> pd.Series:
        """Give every backbone equal weight on each scene."""
        predictions = [
            member.predict(features, control_variates) for member in self.members
        ]
        average = np.mean(predictions, axis=0, dtype=np.float64)
        if not np.isfinite(average).all():
            raise ValueError("Ensemble produced nonfinite predictions")
        return pd.Series(average, index=features.index)


class EnsemblePretrainFinetune(LearningAlgorithm):
    """Train independent MLPs on the same inner splits and average their predictions."""

    def __init__(
        self,
        initialization_seeds: Sequence[int],
        cache_dir: str | None = None,
        **learner_settings,
    ):
        self.seeds = tuple(initialization_seeds)
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Specify one or more distinct initialization seeds")
        if any(type(seed) is not int or not 0 <= seed < 2**63 for seed in self.seeds):
            raise ValueError("Initialization seeds must be integers in [0, 2**63)")
        self.learners = [
            PretrainFinetune(
                **learner_settings,
                cache_dir=str(Path(cache_dir) / f"init_{seed}") if cache_dir else None,
            )
            for seed in self.seeds
        ]

    def fit(
        self,
        dataset,
        auxiliary_datasets,
        metric_key,
        control_variate_keys,
        feature_keys,
        paired_unpaired_ratio,
        random_seed=0,
    ) -> EnsemblePredictor:
        # A target-only X4Val run supplies one schema-only auxiliary table.
        auxiliary_datasets = [frame for frame in auxiliary_datasets if not frame.empty]
        stages = [dataset[metric_key]]
        if auxiliary_datasets:
            stages.append(pd.concat([frame[metric_key] for frame in auxiliary_datasets]))
        if stages[-1].nunique() < 2:
            raise ValueError("Training targets must have positive variance for x4val normalization")
        fraction = self.learners[0].validation_fraction
        if not 0 <= fraction < 1:
            raise ValueError("Validation fraction must be in [0, 1)")
        if fraction:
            for stage in stages:
                validation_size = max(1, int(len(stage) * fraction))
                if min(validation_size, len(stage) - validation_size) < 2:
                    raise ValueError("Require at least two inner training and validation rows per stage")
        members = []
        # The library uses Torch for initialization and minibatch order, and a
        # separate NumPy generator keyed by random_seed for its validation split.
        with torch.random.fork_rng():
            for seed, learner in zip(self.seeds, self.learners, strict=True):
                torch.manual_seed(seed)
                predictor = learner.fit(
                    dataset,
                    auxiliary_datasets,
                    metric_key,
                    control_variate_keys,
                    feature_keys,
                    paired_unpaired_ratio,
                    random_seed,
                )
                members.append(predictor)
        return EnsemblePredictor(members)
