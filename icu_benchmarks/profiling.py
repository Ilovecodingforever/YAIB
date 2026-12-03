"""Opt-in runtime and resource measurements for one YAIB fold."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import torch
from pytorch_lightning.callbacks import Callback

try:
    import psutil
except ImportError:  # pragma: no cover - supported environments install psutil transitively.
    psutil = None


class RuntimeProfiler:
    """Collect lightweight process-memory and Lightning phase measurements."""

    def __init__(self, sample_interval_seconds: float = 0.1):
        if sample_interval_seconds <= 0:
            raise ValueError("The profiling sample interval must be positive.")
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.phases: list[dict] = []
        self._phase_starts: dict[str, tuple[float, Optional[int]]] = {}
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._memory = {
            "unit": "bytes",
            "available": psutil is not None,
            "peak_main_rss": None,
            "peak_worker_rss": None,
            "peak_aggregate_rss": None,
            "peak_aggregate_uss": None,
            "peak_worker_count": 0,
            "uss_samples_with_data": 0,
        }
        self._gpu_peak = self._empty_gpu_snapshot()

    @staticmethod
    def _empty_gpu_snapshot() -> dict:
        return {
            "available": bool(torch.cuda.is_available()),
            "unit": "bytes",
            "peak_allocated": None,
            "peak_reserved": None,
        }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._sample_memory()
        if psutil is not None:
            self._thread = threading.Thread(target=self._sample_loop, name="yaib-profile", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(1.0, self.sample_interval_seconds * 4))
            self._thread = None
        self._sample_memory()

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.sample_interval_seconds):
            self._sample_memory()

    def _sample_memory(self) -> None:
        if psutil is None:
            return
        try:
            root = psutil.Process(os.getpid())
            children = root.children(recursive=True)
            processes = [root, *children]
            rss_values = [process.memory_info().rss for process in processes]
            main_rss = rss_values[0]
            worker_rss = sum(rss_values[1:])
            aggregate_rss = sum(rss_values)
            uss_values = []
            for process in processes:
                try:
                    uss_values.append(process.memory_full_info().uss)
                except (AttributeError, OSError, psutil.Error):
                    pass
            aggregate_uss = sum(uss_values) if uss_values else None
            with self._lock:
                self._memory["peak_main_rss"] = max(self._memory["peak_main_rss"] or 0, main_rss)
                self._memory["peak_worker_rss"] = max(self._memory["peak_worker_rss"] or 0, worker_rss)
                self._memory["peak_aggregate_rss"] = max(self._memory["peak_aggregate_rss"] or 0, aggregate_rss)
                if aggregate_uss is not None:
                    self._memory["peak_aggregate_uss"] = max(
                        self._memory["peak_aggregate_uss"] or 0, aggregate_uss
                    )
                    self._memory["uss_samples_with_data"] += 1
                self._memory["peak_worker_count"] = max(self._memory["peak_worker_count"], len(children))
        except (OSError, psutil.Error):
            return

    @staticmethod
    def _gpu_snapshot() -> dict:
        snapshot = RuntimeProfiler._empty_gpu_snapshot()
        if not snapshot["available"]:
            return snapshot
        allocated = []
        reserved = []
        for device in range(torch.cuda.device_count()):
            with torch.cuda.device(device):
                allocated.append(torch.cuda.max_memory_allocated())
                reserved.append(torch.cuda.max_memory_reserved())
        snapshot["peak_allocated"] = max(allocated, default=0)
        snapshot["peak_reserved"] = max(reserved, default=0)
        return snapshot

    @staticmethod
    def _reset_gpu_peaks() -> None:
        if not torch.cuda.is_available():
            return
        for device in range(torch.cuda.device_count()):
            with torch.cuda.device(device):
                torch.cuda.reset_peak_memory_stats()

    def begin_phase(self, name: str, epoch: Optional[int] = None) -> None:
        self._phase_starts[name] = (time.perf_counter(), epoch)
        self._reset_gpu_peaks()

    def end_phase(self, name: str) -> None:
        started = self._phase_starts.pop(name, None)
        if started is None:
            return
        start, epoch = started
        gpu = self._gpu_snapshot()
        self.phases.append(
            {
                "phase": name,
                "epoch": epoch,
                "wall_time_seconds": time.perf_counter() - start,
                "gpu": gpu,
            }
        )
        if gpu["available"]:
            self._gpu_peak["peak_allocated"] = max(
                self._gpu_peak["peak_allocated"] or 0, gpu["peak_allocated"] or 0
            )
            self._gpu_peak["peak_reserved"] = max(
                self._gpu_peak["peak_reserved"] or 0, gpu["peak_reserved"] or 0
            )

    def callback(self) -> Callback:
        return _RuntimeProfilingCallback(self)

    def result(self, existing_fold_timings: Optional[dict] = None) -> dict:
        with self._lock:
            memory = dict(self._memory)
        return {
            "version": 1,
            "configuration": {
                "enabled": True,
                "sample_interval_seconds": self.sample_interval_seconds,
                "process_scope": "main_process_and_recursive_children",
                "cuda_statistics": bool(torch.cuda.is_available()),
            },
            "existing_fold_timings": existing_fold_timings or {},
            "phase_timings": list(self.phases),
            "memory": memory,
            "gpu": self._gpu_peak,
        }

    def write(self, path: Path, existing_fold_timings: Optional[dict] = None) -> None:
        path.write_text(json.dumps(self.result(existing_fold_timings), indent=2))


class _RuntimeProfilingCallback(Callback):
    def __init__(self, profiler: RuntimeProfiler):
        super().__init__()
        self.profiler = profiler

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.profiler.begin_phase("train", trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self.profiler.end_phase("train")

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self.profiler.begin_phase("validation", trainer.current_epoch)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self.profiler.end_phase("validation")

    def on_test_start(self, trainer, pl_module) -> None:
        self.profiler.begin_phase("test")

    def on_test_end(self, trainer, pl_module) -> None:
        self.profiler.end_phase("test")
