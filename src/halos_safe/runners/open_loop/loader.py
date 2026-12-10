# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load open-loop test items synchronously or with CPU worker prefetching."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import queue
import traceback
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path

from alpasim_driver.models.base import PredictionInput

from halos_safe.data_utils.physical_ai_av import LocalPhysicalAIDataset
from halos_safe.runners.open_loop.pai_dataset import load_prediction_input


@dataclass(frozen=True)
class OpenLoopTestItem:
    """One manifest row paired with its AlpaSim driver prediction input."""

    clip_id: str
    eval_timestamp_us: int
    prediction_input: PredictionInput


@dataclass(frozen=True)
class _WorkerError:
    """Message sent when one loader worker fails."""

    worker_id: int
    traceback_text: str


def iter_open_loop_test_batches(
    *,
    rows: list[tuple[str, int]],
    dataset_dir: str | Path,
    clip_feature_cache_size: int,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    base_seed: int,
    batch_size: int,
    loader_workers: int,
    prefetch_batches: int,
) -> Generator[list[OpenLoopTestItem]]:
    """Yield batches of PAI-backed open-loop test items.

    Args:
        rows: Manifest rows as ``(clip_id, eval_timestamp_us)`` pairs.
        dataset_dir: Materialized local PAI-AV dataset directory.
        clip_feature_cache_size: Number of clip-feature objects each loader keeps open.
        camera_names: PAI-AV camera feature names expected by the model.
        history_steps: Number of ego poses ending at each eval timestamp.
        dt_s: Fixed interval between history and image samples.
        context_length: Number of frames to load for each camera.
        base_seed: Seed mixed with clip and timestamp for each row.
        batch_size: Number of test items yielded per batch.
        loader_workers: Number of CPU loader processes. Zero loads in this process.
        prefetch_batches: Number of batches worth of test items allowed in the
            multiprocessing queue. Queue capacity is ``batch_size * prefetch_batches``.

    Yields:
        Lists of open-loop test items, with length up to ``batch_size``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if loader_workers < 0:
        raise ValueError(f"loader_workers must be non-negative, got {loader_workers}.")
    if prefetch_batches <= 0:
        raise ValueError(f"prefetch_batches must be positive, got {prefetch_batches}.")

    if loader_workers > 0:
        test_items = _iter_prefetched_test_items(
            rows=rows,
            dataset_dir=dataset_dir,
            clip_feature_cache_size=clip_feature_cache_size,
            camera_names=camera_names,
            history_steps=history_steps,
            dt_s=dt_s,
            context_length=context_length,
            base_seed=base_seed,
            loader_workers=loader_workers,
            prefetch_batches=prefetch_batches,
            batch_size=batch_size,
        )
    else:
        test_items = _iter_sync_test_items(
            rows=rows,
            dataset_dir=dataset_dir,
            clip_feature_cache_size=clip_feature_cache_size,
            camera_names=camera_names,
            history_steps=history_steps,
            dt_s=dt_s,
            context_length=context_length,
            base_seed=base_seed,
        )
    try:
        yield from _batch_test_items(test_items, batch_size)
    finally:
        test_items.close()


def _iter_test_items(
    *,
    rows: list[tuple[str, int]],
    dataset: LocalPhysicalAIDataset,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    base_seed: int,
) -> Generator[OpenLoopTestItem]:
    """Load rows from an existing dataset handle."""
    for clip_id, eval_timestamp_us in rows:
        yield OpenLoopTestItem(
            clip_id=clip_id,
            eval_timestamp_us=eval_timestamp_us,
            prediction_input=load_prediction_input(
                dataset,
                clip_id=clip_id,
                eval_timestamp_us=eval_timestamp_us,
                camera_names=camera_names,
                history_steps=history_steps,
                dt_s=dt_s,
                context_length=context_length,
                inference_seed=_session_seed(base_seed, clip_id, eval_timestamp_us),
            ),
        )


def _iter_sync_test_items(
    *,
    rows: list[tuple[str, int]],
    dataset_dir: str | Path,
    clip_feature_cache_size: int,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    base_seed: int,
) -> Generator[OpenLoopTestItem]:
    """Load rows in this process."""
    dataset = LocalPhysicalAIDataset(
        dataset_dir,
        clip_feature_cache_size=clip_feature_cache_size,
    )
    try:
        yield from _iter_test_items(
            rows=rows,
            dataset=dataset,
            camera_names=camera_names,
            history_steps=history_steps,
            dt_s=dt_s,
            context_length=context_length,
            base_seed=base_seed,
        )
    finally:
        dataset.close()


def _batch_test_items(
    test_items: Iterator[OpenLoopTestItem],
    batch_size: int,
) -> Generator[list[OpenLoopTestItem]]:
    """Group test items into fixed-size batches."""
    batch: list[OpenLoopTestItem] = []
    for test_item in test_items:
        batch.append(test_item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _iter_prefetched_test_items(
    *,
    rows: list[tuple[str, int]],
    dataset_dir: str | Path,
    clip_feature_cache_size: int,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    base_seed: int,
    loader_workers: int,
    prefetch_batches: int,
    batch_size: int,
) -> Generator[OpenLoopTestItem]:
    """Load rows in CPU worker processes and yield items in completion order."""
    worker_rows = _split_rows_by_clip(rows, loader_workers)
    if not worker_rows:
        return

    context = mp.get_context("spawn")
    output_queue = context.Queue(maxsize=batch_size * prefetch_batches)
    processes = [
        context.Process(
            target=_load_worker,
            args=(
                worker_id,
                output_queue,
                worker_row_list,
                str(dataset_dir),
                clip_feature_cache_size,
            ),
            kwargs={
                "camera_names": camera_names,
                "history_steps": history_steps,
                "dt_s": dt_s,
                "context_length": context_length,
                "base_seed": base_seed,
            },
            daemon=True,
        )
        for worker_id, worker_row_list in enumerate(worker_rows)
    ]

    finished_workers = 0
    yielded_items = 0
    try:
        for process in processes:
            process.start()

        while finished_workers < len(processes):
            try:
                message = output_queue.get(timeout=1.0)
            except queue.Empty:
                failed = [process for process in processes if process.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"Loader worker exited with code {failed[0].exitcode}.")
                if all(process.exitcode is not None for process in processes):
                    raise RuntimeError("Loader workers exited before reporting completion.")
                continue

            if message is None:
                finished_workers += 1
            elif isinstance(message, _WorkerError):
                raise RuntimeError(
                    f"Loader worker {message.worker_id} failed:\n{message.traceback_text}"
                )
            elif isinstance(message, OpenLoopTestItem):
                yielded_items += 1
                yield message
            else:
                raise TypeError(f"Unexpected loader worker message: {type(message).__name__}.")

        if yielded_items != len(rows):
            raise RuntimeError(
                f"Loader workers produced {yielded_items} items for {len(rows)} manifest rows."
            )
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()


def _load_worker(
    worker_id: int,
    output_queue: mp.Queue,
    rows: list[tuple[str, int]],
    dataset_dir: str,
    clip_feature_cache_size: int,
    *,
    camera_names: list[str],
    history_steps: int,
    dt_s: float,
    context_length: int,
    base_seed: int,
) -> None:
    """Load assigned rows and send test items to the main process."""
    try:
        dataset = LocalPhysicalAIDataset(
            dataset_dir,
            clip_feature_cache_size=clip_feature_cache_size,
        )
        try:
            for test_item in _iter_test_items(
                rows=rows,
                dataset=dataset,
                camera_names=camera_names,
                history_steps=history_steps,
                dt_s=dt_s,
                context_length=context_length,
                base_seed=base_seed,
            ):
                output_queue.put(test_item)
        finally:
            dataset.close()
        output_queue.put(None)
    except BaseException:
        output_queue.put(_WorkerError(worker_id=worker_id, traceback_text=traceback.format_exc()))


def _split_rows_by_clip(
    rows: list[tuple[str, int]],
    loader_workers: int,
) -> list[list[tuple[str, int]]]:
    """Split rows across workers without splitting one clip across workers."""
    if not rows:
        return []

    clip_groups_by_id: dict[str, list[tuple[str, int]]] = {}
    for row in rows:
        clip_groups_by_id.setdefault(row[0], []).append(row)
    clip_groups = list(clip_groups_by_id.values())
    clip_groups.sort(key=lambda group: (-len(group), group[0][0]))

    worker_rows: list[list[tuple[str, int]]] = [[] for _ in range(loader_workers)]
    worker_loads = [0 for _ in range(loader_workers)]
    for clip_group in clip_groups:
        worker_id = min(range(loader_workers), key=lambda idx: (worker_loads[idx], idx))
        worker_rows[worker_id].extend(clip_group)
        worker_loads[worker_id] += len(clip_group)

    return [row_list for row_list in worker_rows if row_list]


def _session_seed(base_seed: int, clip_id: str, eval_timestamp_us: int) -> int:
    """Build a stable per-row seed independent of rank and worker assignment."""
    identity = f"{clip_id}:{eval_timestamp_us}".encode()
    hash_int = int(hashlib.sha256(identity).hexdigest()[:8], 16)
    return (base_seed + hash_int) % (2**31 - 1)
