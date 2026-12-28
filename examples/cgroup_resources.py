# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read CPU, memory, and optional GPU usage from a Linux cgroup v2 directory."""

import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CPU_FIELDS = {"usage_usec": "cpu_core_sec", "user_usec": "user_sec", "system_usec": "system_sec"}
_USEC_PER_SEC = 1_000_000
_BYTES_PER_MIB = 2**20


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _counters(path: Path) -> dict[str, int]:
    counters = {}
    for line in _read(path).splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdecimal():
            counters[fields[0]] = int(fields[1])
    return counters


def _pids(path: Path) -> set[int]:
    pids = set()
    for token in _read(path).split():
        if not token.isdecimal():
            return set()
        pid = int(token)
        if pid == 0:
            return set()
        pids.add(pid)
    return pids


@dataclass(frozen=True)
class GpuSample:
    """One reading sums GPU utilization and frame buffer use across devices."""

    matched_pids: tuple[int, ...] = ()
    gpu_util_pct: int | None = None
    vram_mb: int | None = None


_NO_GPU = GpuSample()


def _parse_pmon(text: str, before: set[int], after: set[int]) -> GpuSample:
    have_header = False
    fb_column = None
    rows: dict[tuple[int, int], tuple[str, str]] = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "#":
            if fields[1:6] == ["gpu", "pid", "type", "sm", "mem"]:
                have_header = True
                # The header starts with "#", but data rows start with the GPU number.
                fb_column = fields.index("fb") - 1 if "fb" in fields else None
            continue
        if not have_header or len(fields) < 5 or not fields[0].isdecimal():
            return _NO_GPU
        if fields[1] == "-":
            continue
        if not fields[1].isdecimal():
            return _NO_GPU

        pid = int(fields[1])
        # A PID that moved during the probe may have used the GPU outside this cgroup.
        if (pid in before) != (pid in after):
            return _NO_GPU
        if pid not in before:
            continue

        key = (int(fields[0]), pid)
        fb = fields[fb_column] if fb_column is not None and fb_column < len(fields) else "-"
        reading = (fields[3], fb)
        if key in rows and rows[key] != reading:
            return _NO_GPU
        rows[key] = reading

    if not rows:
        return _NO_GPU

    active_devices = set()
    utilization: int | None = 0
    vram: int | None = 0
    for (device, _), (sm, fb) in rows.items():
        percent = int(sm) if sm.isdecimal() else None
        if percent is None or percent > 100:
            utilization = None
        elif percent and utilization is not None:
            # Two processes on one GPU can report overlapping work.
            if device in active_devices:
                utilization = None
            else:
                active_devices.add(device)
                utilization += percent

        if not fb.isdecimal():
            vram = None
        elif vram is not None:
            vram += int(fb)

    pids = tuple(sorted({pid for _, pid in rows}))
    return GpuSample(pids, utilization, vram)


class CgroupResources:
    """Measure CPU, memory, and GPU usage across start/stop periods."""

    def __init__(self, cgroup: str | Path, interval_sec: float = 1.0):
        if not math.isfinite(interval_sec) or interval_sec <= 0:
            raise ValueError("interval_sec must be finite and positive")
        self._cgroup = Path(cgroup)
        self._interval_sec = interval_sec
        # Allow one missed tick, but don't apply one reading to a longer gap.
        self._max_gap_sec = 2 * interval_sec
        self._baseline: dict[str, int] | None = None
        self._cpu_usec: dict[str, int | None] = {}
        self._cpu_samples = 0
        self._peak_memory: float | None = None
        self._peak_rss: float | None = None

        self._gpu_requested = False
        self._gpu_samples = 0
        self._missing_intervals = 0
        self._gpu_sec = 0.0
        self._covered_sec = 0.0
        self._peak_util: int | None = None
        self._peak_vram: int | None = None
        self._last_util: int | None = None
        self._last_ts = 0.0

    def read_gpu(self) -> GpuSample:
        """Probe NVIDIA GPUs once for PIDs currently in this cgroup."""
        self._gpu_requested = True
        procs = self._cgroup / "cgroup.procs"
        before = _pids(procs)
        if not before:
            return _NO_GPU
        try:
            # The probe blocks the caller. Keep the five-second cap even for slow sampling.
            result = subprocess.run(
                ["nvidia-smi", "pmon", "-c", "1", "-s", "um"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
                check=True,
                timeout=min(self._max_gap_sec, 5),
            )
        except (OSError, subprocess.SubprocessError):
            return _NO_GPU
        return _parse_pmon(result.stdout, before, _pids(procs))

    def _read_cpu_memory(self) -> tuple[dict[str, int], float | None, float | None]:
        cpu = _counters(self._cgroup / "cpu.stat")
        if "usage_usec" in cpu:
            self._cpu_samples += 1

        memory = None
        raw = _read(self._cgroup / "memory.current").strip()
        if raw.isdecimal():
            memory = int(raw) / _BYTES_PER_MIB
            self._peak_memory = max(self._peak_memory or 0.0, memory)

        rss = None
        stats = _counters(self._cgroup / "memory.stat")
        if "anon" in stats and "file_mapped" in stats:
            rss = (stats["anon"] + stats["file_mapped"]) / _BYTES_PER_MIB
            self._peak_rss = max(self._peak_rss or 0.0, rss)
        return cpu, memory, rss

    def start(self) -> None:
        """Start a measurement period with a fresh CPU baseline."""
        if self._baseline is not None:
            raise RuntimeError("Stop the current measurement before starting another")
        self._baseline, _, _ = self._read_cpu_memory()
        self._last_ts = time.monotonic()
        self._last_util = None

    def _integrate_cpu(self, readings: dict[str, int]) -> None:
        if self._baseline is None:
            return
        for field in _CPU_FIELDS:
            start = self._baseline.get(field)
            finish = readings.get(field)
            total = self._cpu_usec.get(field, 0)
            # A reset between samples invalidates the total even if the counter recovers.
            if start is None or finish is None or finish < start:
                self._cpu_usec[field] = None
            elif total is not None:
                self._cpu_usec[field] = total + (finish - start)
        self._baseline = readings

    def _integrate_gpu(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_ts
        self._last_ts = now
        if elapsed == 0:
            return
        if self._last_util is None or elapsed > self._max_gap_sec:
            self._missing_intervals += 1
            return
        self._gpu_sec += elapsed * self._last_util / 100
        self._covered_sec += elapsed

    def sample(self, gpu: GpuSample | None = None) -> dict[str, Any]:
        """Record one point. Pass read_gpu() to include GPU activity."""
        if self._baseline is None:
            raise RuntimeError("Call start() before taking samples")
        if gpu is None:
            gpu = _NO_GPU
        else:
            self._gpu_requested = True

        self._last_util = gpu.gpu_util_pct
        self._integrate_gpu()
        if self._last_util is not None:
            self._gpu_samples += 1
            self._peak_util = max(self._peak_util or 0, self._last_util)
        if gpu.vram_mb is not None:
            self._peak_vram = max(self._peak_vram or 0, gpu.vram_mb)

        cpu, memory, rss = self._read_cpu_memory()
        self._integrate_cpu(cpu)
        usage = cpu.get("usage_usec")
        return {
            "cgroup_cpu_core_sec": usage / _USEC_PER_SEC if usage is not None else None,
            "memory_mb": memory,
            "rss_mb": rss,
            "gpu_util_pct": self._last_util,
            "vram_mb": gpu.vram_mb,
            "matched_pids": list(gpu.matched_pids),
        }

    def stop(self) -> dict[str, Any]:
        """End the active period and return totals across all periods."""
        if self._baseline is not None:
            self._integrate_gpu()
            end, _, _ = self._read_cpu_memory()
            self._integrate_cpu(end)
            self._baseline = None

        cpu = {}
        for field, name in _CPU_FIELDS.items():
            usec = self._cpu_usec.get(field)
            cpu[name] = usec / _USEC_PER_SEC if usec is not None else None

        measured = self._covered_sec > 0
        observed = round(self._gpu_sec, 6) if measured else None
        average = 100 * self._gpu_sec / self._covered_sec if measured else None
        return {
            "available": any(value is not None for value in cpu.values()) or measured,
            "sample_interval_sec": self._interval_sec,
            "cpu": {
                **cpu,
                "peak_rss_mb": self._peak_rss,
                "peak_memory_mb": self._peak_memory,
                "samples": self._cpu_samples,
            },
            "gpu": {
                "available": measured,
                "attribution": "cgroup_pids" if measured else None,
                "gpu_sec": None if self._missing_intervals else observed,
                "observed_gpu_sec": observed,
                "covered_sec": round(self._covered_sec, 6) if measured else None,
                "missing_intervals": self._missing_intervals if self._gpu_requested else 0,
                "avg_gpu_util_pct": round(average, 2) if average is not None else None,
                "peak_gpu_util_pct": self._peak_util,
                "peak_vram_mb": self._peak_vram,
                "samples": self._gpu_samples,
            },
        }
