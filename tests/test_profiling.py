from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import icu_benchmarks.cross_validation as cross_validation
import icu_benchmarks.profiling as profiling
from icu_benchmarks.constants import RunMode


class _Clock:
    def __init__(self):
        self.value = 0.0

    def now(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def test_callback_pauses_training_for_mid_epoch_validation(monkeypatch):
    monkeypatch.setattr(profiling, "psutil", None)
    clock = _Clock()
    monkeypatch.setattr(profiling.time, "perf_counter", clock.now)
    profiler = profiling.RuntimeProfiler(cuda_enabled=False)
    profiler.start()
    callback = profiler.callback()
    trainer = SimpleNamespace(current_epoch=2, sanity_checking=False)

    callback.on_train_epoch_start(trainer, None)
    clock.advance(2.0)
    callback.on_validation_epoch_start(trainer, None)
    clock.advance(3.0)
    callback.on_validation_epoch_end(trainer, None)
    clock.advance(4.0)
    callback.on_train_epoch_end(trainer, None)

    phases = {phase["phase"]: phase for phase in profiler.phases}
    assert phases["train"]["epoch"] == phases["validation"]["epoch"] == 2
    assert phases["train"]["wall_time_seconds"] == pytest.approx(6.0)
    assert phases["validation"]["wall_time_seconds"] == pytest.approx(3.0)
    assert phases["train"]["segments"] == [
        {"start_time_seconds": 0.0, "end_time_seconds": 2.0, "wall_time_seconds": 2.0},
        {"start_time_seconds": 5.0, "end_time_seconds": 9.0, "wall_time_seconds": 4.0},
    ]
    assert phases["validation"]["segments"] == [
        {"start_time_seconds": 2.0, "end_time_seconds": 5.0, "wall_time_seconds": 3.0}
    ]
    segments = [segment for phase in profiler.phases for segment in phase["segments"]]
    assert all(left["end_time_seconds"] <= right["start_time_seconds"] for left, right in zip(sorted(segments, key=lambda x: x["start_time_seconds"]), sorted(segments, key=lambda x: x["start_time_seconds"])[1:]))


class _FakeCuda:
    def __init__(self):
        self.allocated = [10, 20]
        self.reserved = [30, 40]
        self.reset_count = 0
        self.synchronize_count = 0
        self.current_device = 0

    def is_available(self):
        return True

    def device_count(self):
        return 2

    @contextmanager
    def device(self, device):
        previous = self.current_device
        self.current_device = device
        try:
            yield
        finally:
            self.current_device = previous

    def synchronize(self):
        self.synchronize_count += 1

    def reset_peak_memory_stats(self):
        self.reset_count += 1

    def max_memory_allocated(self):
        return self.allocated[self.current_device]

    def max_memory_reserved(self):
        return self.reserved[self.current_device]


def test_gpu_peaks_are_captured_before_phase_resets(monkeypatch):
    monkeypatch.setattr(profiling, "psutil", None)
    cuda = _FakeCuda()
    monkeypatch.setattr(profiling.torch, "cuda", cuda)
    profiler = profiling.RuntimeProfiler(cuda_enabled=True)

    profiler.start()
    profiler.begin_phase("train", 0)
    cuda.allocated = [10, 20]
    cuda.reserved = [30, 40]
    profiler.end_phase("train")
    profiler.begin_phase("validation", 0)
    cuda.allocated = [50, 60]
    cuda.reserved = [70, 80]
    profiler.end_phase("validation")

    phases = {phase["phase"]: phase for phase in profiler.phases}
    assert phases["train"]["gpu"]["peak_allocated"] == 20
    assert phases["train"]["gpu"]["peak_reserved"] == 40
    assert phases["validation"]["gpu"]["peak_allocated"] == 60
    assert phases["validation"]["gpu"]["peak_reserved"] == 80
    assert profiler.result()["gpu"]["peak_allocated"] == 60
    assert cuda.reset_count == 4
    assert cuda.synchronize_count >= cuda.reset_count


def test_cpu_profiling_does_not_call_cuda_memory_apis(monkeypatch):
    monkeypatch.setattr(profiling, "psutil", None)

    class _CudaBomb:
        def __getattr__(self, name):
            raise AssertionError(f"CUDA API unexpectedly called: {name}")

    monkeypatch.setattr(profiling.torch, "cuda", _CudaBomb())
    profiler = profiling.RuntimeProfiler(cuda_enabled=False)
    profiler.start()
    profiler.begin_phase("train", 0)
    profiler.end_phase("train")
    result = profiler.result()
    assert result["configuration"]["cuda_statistics"] is False
    assert result["gpu"]["available"] is False
    assert result["gpu"]["peak_allocated"] is None
    assert result["gpu"]["peak_reserved"] is None


def test_sampling_thread_stops_after_success():
    if profiling.psutil is None:
        pytest.skip("psutil is unavailable")
    profiler = profiling.RuntimeProfiler(0.001, cuda_enabled=False)
    profiler.start()
    thread = profiler._thread
    assert thread is not None and thread.is_alive()
    profiler.stop()
    assert profiler._thread is None and not thread.is_alive()


def test_fold_exception_is_preserved_when_profiling_cleanup_fails(monkeypatch, tmp_path):
    instances = []

    class _FakeProfiler:
        def __init__(self, *args, **kwargs):
            self.started = False
            self.stopped = False
            instances.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True
            raise RuntimeError("profiling cleanup failed")

        def write(self, *args, **kwargs):
            raise RuntimeError("profiling write failed")

    def fail_preprocess(*args, **kwargs):
        raise ValueError("original fold failure")

    monkeypatch.setattr(cross_validation, "RuntimeProfiler", _FakeProfiler)
    monkeypatch.setattr(cross_validation, "preprocess_data", fail_preprocess)
    with pytest.raises(ValueError, match="original fold failure"):
        cross_validation.execute_repeated_cv(
            tmp_path / "data",
            tmp_path / "logs",
            seed=1,
            cv_repetitions=1,
            cv_folds=1,
            cv_repetitions_to_train=1,
            cv_folds_to_train=1,
            mode=RunMode.classification,
            cpu=True,
            profile=True,
        )
    assert instances and instances[0].started and instances[0].stopped
