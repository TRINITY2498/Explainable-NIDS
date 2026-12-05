"""Process and host memory monitoring utilities using psutil."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import psutil

BYTES_PER_MB = 1024.0 * 1024.0


@dataclass(frozen=True)
class HostMemorySnapshot:
    """Point-in-time host physical memory snapshot."""

    total_mb: float
    available_mb: float
    percent_used: float


@dataclass(frozen=True)
class MemoryUsageReport:
    """Measured process RSS statistics over a monitored operation."""

    method: str
    sampling_interval_sec: float
    initial_rss_mb: float
    peak_rss_mb: float
    final_rss_mb: float
    sample_count: int
    host_total_mb: float
    host_available_at_start_mb: float
    host_available_at_end_mb: float


def get_host_memory() -> HostMemorySnapshot:
    """Return current host physical memory statistics."""
    vm = psutil.virtual_memory()
    return HostMemorySnapshot(
        total_mb=round(vm.total / BYTES_PER_MB, 2),
        available_mb=round(vm.available / BYTES_PER_MB, 2),
        percent_used=round(float(vm.percent), 2),
    )


def get_process_rss_mb(pid: int | None = None) -> float:
    """Return current process Resident Set Size (RSS) in MiB."""
    proc = psutil.Process(pid or os.getpid())
    return proc.memory_info().rss / BYTES_PER_MB


def ensure_sufficient_available_memory(min_available_mb: float) -> HostMemorySnapshot:
    """Check host available RAM before launching dataset processing.

    Raises:
        MemoryError: If host available RAM is strictly below ``min_available_mb``.
    """
    snapshot = get_host_memory()
    if min_available_mb > 0 and snapshot.available_mb < min_available_mb:
        raise MemoryError(
            f"Insufficient available host RAM ({snapshot.available_mb:.2f} MiB available; "
            f"minimum required is {min_available_mb:.2f} MiB of {snapshot.total_mb:.2f} MiB total)."
        )
    return snapshot


class MemoryMonitor:
    """Context manager measuring process RSS at fixed intervals and explicit checkpoints."""

    def __init__(self, sampling_interval_sec: float = 0.25) -> None:
        if sampling_interval_sec <= 0:
            raise ValueError("sampling_interval_sec must be positive.")
        self.sampling_interval_sec = float(sampling_interval_sec)
        self._process = psutil.Process(os.getpid())
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._initial_rss_mb = 0.0
        self._peak_rss_mb = 0.0
        self._final_rss_mb = 0.0
        self._sample_count = 0
        self._host_start: HostMemorySnapshot | None = None
        self._host_end: HostMemorySnapshot | None = None

    def sample_now(self) -> float:
        """Record an immediate RSS sample and update peak RSS."""
        rss_mb = self._process.memory_info().rss / BYTES_PER_MB
        with self._lock:
            self._sample_count += 1
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb
        return rss_mb

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self.sampling_interval_sec):
            self.sample_now()

    def __enter__(self) -> MemoryMonitor:
        self._host_start = get_host_memory()
        self._initial_rss_mb = self._process.memory_info().rss / BYTES_PER_MB
        self._peak_rss_mb = self._initial_rss_mb
        self._sample_count = 1
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._sampler_loop,
            name="rss-memory-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sampling_interval_sec * 2))
        self._final_rss_mb = self.sample_now()
        self._host_end = get_host_memory()

    def report(self) -> MemoryUsageReport:
        """Return a structured summary of measured RSS usage."""
        start = self._host_start or get_host_memory()
        end = self._host_end or get_host_memory()
        with self._lock:
            return MemoryUsageReport(
                method=(
                    "psutil.Process.memory_info().rss sampled via background timer "
                    "and explicit per-chunk checkpoints"
                ),
                sampling_interval_sec=self.sampling_interval_sec,
                initial_rss_mb=round(self._initial_rss_mb, 2),
                peak_rss_mb=round(self._peak_rss_mb, 2),
                final_rss_mb=round(self._final_rss_mb, 2),
                sample_count=self._sample_count,
                host_total_mb=start.total_mb,
                host_available_at_start_mb=start.available_mb,
                host_available_at_end_mb=end.available_mb,
            )
