# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for open-loop test item loading."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from types import SimpleNamespace

import pytest

from halos_safe.runners.open_loop import loader


class _FakeDataset:
    """Minimal dataset handle used by sync loader tests."""

    closed_count = 0

    def __init__(self, dataset_dir: str, *, clip_feature_cache_size: int) -> None:
        """Record constructor arguments passed by the loader."""
        self.dataset_dir = dataset_dir
        self.clip_feature_cache_size = clip_feature_cache_size

    def close(self) -> None:
        """Record that the loader closed the dataset handle."""
        type(self).closed_count += 1


def _load_test_prediction_input(dataset, **kwargs):
    """Return a picklable prediction input payload for loader tests."""
    return {
        "dataset_dir": dataset.dataset_dir,
        "clip_feature_cache_size": dataset.clip_feature_cache_size,
        "clip_id": kwargs["clip_id"],
        "eval_timestamp_us": kwargs["eval_timestamp_us"],
        "inference_seed": kwargs["inference_seed"],
    }


def _load_or_raise_test_prediction_input(dataset, **kwargs):
    """Raise for one row and leave the other worker alive for teardown."""
    if kwargs["clip_id"] == "fail":
        raise RuntimeError("synthetic loader failure")
    time.sleep(10)
    return _load_test_prediction_input(dataset, **kwargs)


def _load_or_kill_test_prediction_input(dataset, **kwargs):
    """Kill one worker before it can publish an item or sentinel."""
    if kwargs["clip_id"] == "dead":
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(10)
    return _load_test_prediction_input(dataset, **kwargs)


def _flatten_batches(batches):
    """Return test items from a sequence of batches."""
    return [item for batch in batches for item in batch]


def test_iter_open_loop_test_batches_sync(monkeypatch) -> None:
    """The common batch iterator works without worker processes."""
    _FakeDataset.closed_count = 0

    monkeypatch.setattr(loader, "LocalPhysicalAIDataset", _FakeDataset)
    monkeypatch.setattr(loader, "load_prediction_input", _load_test_prediction_input)

    batches = list(
        loader.iter_open_loop_test_batches(
            rows=[("clip_a", 10), ("clip_a", 20), ("clip_b", 30)],
            dataset_dir="/tmp/pai",
            clip_feature_cache_size=3,
            camera_names=["camera_front"],
            history_steps=4,
            dt_s=0.1,
            context_length=2,
            base_seed=123,
            batch_size=2,
            loader_workers=0,
            prefetch_batches=2,
        )
    )

    assert [[item.clip_id for item in batch] for batch in batches] == [
        ["clip_a", "clip_a"],
        ["clip_b"],
    ]
    assert batches[0][0].prediction_input["dataset_dir"] == "/tmp/pai"
    assert batches[0][0].prediction_input["clip_feature_cache_size"] == 3
    assert (
        batches[0][0].prediction_input["inference_seed"]
        != batches[0][1].prediction_input["inference_seed"]
    )
    assert _FakeDataset.closed_count == 1


def test_split_rows_by_clip_keeps_each_clip_on_one_worker() -> None:
    """Worker assignment keeps all timestamps for a clip together."""
    rows = [
        ("big", 1),
        ("small_a", 4),
        ("big", 2),
        ("small_b", 5),
        ("big", 3),
        ("small_c", 6),
    ]

    assignments = loader._split_rows_by_clip(rows, loader_workers=2)

    clip_to_worker = {}
    for worker_id, worker_rows in enumerate(assignments):
        for clip_id, _timestamp_us in worker_rows:
            clip_to_worker.setdefault(clip_id, worker_id)
            assert clip_to_worker[clip_id] == worker_id
    assert sorted(clip_to_worker) == ["big", "small_a", "small_b", "small_c"]
    assert sum(len(worker_rows) for worker_rows in assignments) == len(rows)


def test_prefetch_queue_depth_uses_requested_prefetch_batches(monkeypatch) -> None:
    """Prefetch queue depth is controlled by batch size and prefetch batches."""
    queue_maxsizes = []
    messages = [
        loader.OpenLoopTestItem(
            clip_id="clip_a",
            eval_timestamp_us=10,
            prediction_input=object(),
        ),
        None,
    ]

    def queue_factory(maxsize):
        queue_maxsizes.append(maxsize)
        return SimpleNamespace(get=lambda timeout: messages.pop(0))

    fake_process = SimpleNamespace(
        exitcode=0,
        start=lambda: None,
        is_alive=lambda: False,
        terminate=lambda: None,
        join=lambda: None,
    )
    fake_context = SimpleNamespace(
        Queue=queue_factory,
        Process=lambda target, args, kwargs, daemon: fake_process,
    )
    monkeypatch.setattr(loader.mp, "get_context", lambda _method: fake_context)

    test_items = list(
        loader._iter_prefetched_test_items(
            rows=[("clip_a", 10)],
            dataset_dir="/tmp/pai",
            clip_feature_cache_size=3,
            camera_names=["camera_front"],
            history_steps=4,
            dt_s=0.1,
            context_length=2,
            base_seed=123,
            loader_workers=4,
            prefetch_batches=1,
            batch_size=1,
        )
    )

    assert queue_maxsizes == [1]
    assert [(item.clip_id, item.eval_timestamp_us) for item in test_items] == [("clip_a", 10)]


def test_prefetched_batches_match_sync_batches(monkeypatch) -> None:
    """Worker prefetching preserves observation identities and seeds."""
    rows = [
        ("clip_a", 10),
        ("clip_a", 20),
        ("clip_b", 30),
        ("clip_c", 40),
    ]
    fork_context = mp.get_context("fork")

    monkeypatch.setattr(loader, "LocalPhysicalAIDataset", _FakeDataset)
    monkeypatch.setattr(loader, "load_prediction_input", _load_test_prediction_input)

    sync_items = _flatten_batches(
        loader.iter_open_loop_test_batches(
            rows=rows,
            dataset_dir="/tmp/pai",
            clip_feature_cache_size=3,
            camera_names=["camera_front"],
            history_steps=4,
            dt_s=0.1,
            context_length=2,
            base_seed=123,
            batch_size=2,
            loader_workers=0,
            prefetch_batches=2,
        )
    )

    monkeypatch.setattr(loader.mp, "get_context", lambda _method: fork_context)
    prefetched_items = _flatten_batches(
        loader.iter_open_loop_test_batches(
            rows=rows,
            dataset_dir="/tmp/pai",
            clip_feature_cache_size=3,
            camera_names=["camera_front"],
            history_steps=4,
            dt_s=0.1,
            context_length=2,
            base_seed=123,
            batch_size=2,
            loader_workers=2,
            prefetch_batches=1,
        )
    )

    sync_keys = {
        (item.clip_id, item.eval_timestamp_us, item.prediction_input["inference_seed"])
        for item in sync_items
    }
    prefetched_keys = {
        (item.clip_id, item.eval_timestamp_us, item.prediction_input["inference_seed"])
        for item in prefetched_items
    }
    assert prefetched_keys == sync_keys


def test_prefetched_loader_surfaces_worker_traceback(monkeypatch) -> None:
    """Worker exceptions propagate to the parent with traceback text."""
    fork_context = mp.get_context("fork")
    monkeypatch.setattr(loader.mp, "get_context", lambda _method: fork_context)
    monkeypatch.setattr(loader, "LocalPhysicalAIDataset", _FakeDataset)
    monkeypatch.setattr(loader, "load_prediction_input", _load_or_raise_test_prediction_input)

    with pytest.raises(RuntimeError) as exc_info:
        list(
            loader.iter_open_loop_test_batches(
                rows=[("fail", 10), ("slow", 20)],
                dataset_dir="/tmp/pai",
                clip_feature_cache_size=3,
                camera_names=["camera_front"],
                history_steps=4,
                dt_s=0.1,
                context_length=2,
                base_seed=123,
                batch_size=1,
                loader_workers=2,
                prefetch_batches=1,
            )
        )

    error_text = str(exc_info.value)
    assert "Loader worker" in error_text
    assert "RuntimeError: synthetic loader failure" in error_text


def test_prefetched_loader_reports_abrupt_worker_exit(monkeypatch) -> None:
    """Workers that exit without a sentinel fail the parent run."""
    fork_context = mp.get_context("fork")
    monkeypatch.setattr(loader.mp, "get_context", lambda _method: fork_context)
    monkeypatch.setattr(loader, "LocalPhysicalAIDataset", _FakeDataset)
    monkeypatch.setattr(loader, "load_prediction_input", _load_or_kill_test_prediction_input)

    with pytest.raises(RuntimeError, match="Loader worker exited with code -9"):
        list(
            loader.iter_open_loop_test_batches(
                rows=[("dead", 10), ("slow", 20)],
                dataset_dir="/tmp/pai",
                clip_feature_cache_size=3,
                camera_names=["camera_front"],
                history_steps=4,
                dt_s=0.1,
                context_length=2,
                base_seed=123,
                batch_size=1,
                loader_workers=2,
                prefetch_batches=1,
            )
        )
