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
_MIB = 2**20


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""

def _counters(path: Path) -> dict[str, int]:
    return {p[0]: int(p[1]) for line in _read(path).splitlines() if len(p := line.split()) == 2 and p[1].isdecimal()}

def _pids(path: Path) -> set[int]:
    tokens = _read(path).split()
    return set() if any(not t.isdecimal() or int(t) == 0 for t in tokens) else {int(t) for t in tokens}

@dataclass(frozen=True)
class GpuSample:
    """Store one GPU reading for the cgroup's PIDs with utilization summed across devices."""
    matched_pids: tuple[int, ...] = ()
    gpu_util_pct: int | None = None
    vram_mb: int | None = None

_NO_GPU = GpuSample()


def _parse_pmon(text: str, before: set[int], after: set[int]) -> GpuSample:
    header, fb_col = False, None
    rows: dict[tuple[int, int], tuple[str, str]] = {}
    for fields in (line.split() for line in text.splitlines()):
        if not fields:
            continue
        if fields[0] == "#":
            if fields[1:6] == ["gpu", "pid", "type", "sm", "mem"]:
                header, fb_col = True, fields.index("fb") - 1 if "fb" in fields else None
            continue
        if not header or len(fields) < 5 or not fields[0].isdecimal():
            return _NO_GPU
        if fields[1] == "-":
            continue
        # Discard the probe if a PID joined or left the cgroup while nvidia-smi ran; otherwise GPU
        # usage can belong to a process outside the cgroup.
        if not fields[1].isdecimal() or ((pid := int(fields[1])) in before) != (pid in after):
            return _NO_GPU
        if pid in before and rows.setdefault((int(fields[0]), pid), val := (fields[3], fields[fb_col] if fb_col is not None and fb_col < len(fields) else "-")) != val:
            return _NO_GPU
    if not rows:
        return _NO_GPU
    sms = [(dev, int(sm)) for (dev, _), (sm, _) in rows.items() if sm.isdecimal() and int(sm) <= 100]
    active = [(dev, pct) for dev, pct in sms if pct]
    # Omit utilization when two active processes share one GPU, because summing per-process SM
    # percentages can double-count overlapping work.
    util = sum(pct for _, pct in active) if len(sms) == len(rows) and len({d for d, _ in active}) == len(active) else None
    vram = sum(int(m) for _, m in rows.values()) if all(m.isdecimal() for _, m in rows.values()) else None
    return GpuSample(tuple(sorted({pid for _, pid in rows})), util, vram)


class CgroupResources:
    """Measure CPU, memory, and GPU usage across start/stop periods."""

    def __init__(self, cgroup: str | Path, interval_sec: float = 1.0):
        if not math.isfinite(interval_sec) or interval_sec <= 0:
            raise ValueError("interval_sec must be finite and positive")
        self._cgroup, self._interval = Path(cgroup), interval_sec
        self._baseline: dict[str, int] | None = None
        self._cpu: dict[str, int | None] = dict.fromkeys(_CPU_FIELDS, 0)
        self._cpu_samples = self._periods = self._gpu_samples = self._missing = 0
        self._peak_memory: float | None = None
        self._peak_rss: float | None = None
        self._peak_util: int | None = None
        self._peak_vram: int | None = None
        self._last_util: int | None = None
        self._gpu_requested = False
        self._gpu_sec = self._covered_sec = self._last_ts = 0.0

    def read_gpu(self) -> GpuSample:
        """Probe NVIDIA GPUs once for PIDs currently in this cgroup."""
        self._gpu_requested = True
        procs = self._cgroup / "cgroup.procs"
        if not (before := _pids(procs)):
            return _NO_GPU
        try:
            res = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "um"], capture_output=True, text=True, errors="replace", check=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return _NO_GPU
        return _parse_pmon(res.stdout, before, _pids(procs))

    def _read_cpu_memory(self) -> tuple[dict[str, int], float | None, float | None]:
        cpu = _counters(self._cgroup / "cpu.stat")
        self._cpu_samples += "usage_usec" in cpu
        raw = _read(self._cgroup / "memory.current").strip()
        memory = int(raw) / _MIB if raw.isdecimal() else None
        stats = _counters(self._cgroup / "memory.stat")
        rss = (stats["anon"] + stats["file_mapped"]) / _MIB if {"anon", "file_mapped"} <= stats.keys() else None
        self._peak_memory = max(self._peak_memory or 0.0, memory) if memory is not None else self._peak_memory
        self._peak_rss = max(self._peak_rss or 0.0, rss) if rss is not None else self._peak_rss
        return cpu, memory, rss

    def start(self) -> None:
        """Start a measurement period with a fresh CPU baseline."""
        if self._baseline is not None:
            raise RuntimeError("Stop the current measurement before starting another")
        self._baseline, _, _ = self._read_cpu_memory()
        self._last_ts, self._last_util = time.monotonic(), None

    def _integrate(self, util: int | None) -> None:
        now = time.monotonic()
        elapsed, self._last_ts = now - self._last_ts, now
        if not self._gpu_requested or elapsed == 0:
            return
        # Treat a gap longer than twice the sample interval as missing so stop() withholds
        # gpu_sec instead of extrapolating across stale readings.
        if util is None or elapsed > 2 * self._interval:
            self._missing += 1
            return
        self._gpu_sec += elapsed * util / 100
        self._covered_sec += elapsed

    def sample(self, gpu: GpuSample | None = None) -> dict[str, Any]:
        """Record one point. Pass read_gpu() to include GPU activity."""
        if self._baseline is None:
            raise RuntimeError("Call start() before taking samples")
        self._gpu_requested = self._gpu_requested or gpu is not None
        sample = gpu or _NO_GPU
        self._last_util = sample.gpu_util_pct
        self._integrate(self._last_util)
        if self._last_util is not None:
            self._gpu_samples, self._peak_util = self._gpu_samples + 1, max(self._peak_util or 0, self._last_util)
        self._peak_vram = max(self._peak_vram or 0, sample.vram_mb) if sample.vram_mb is not None else self._peak_vram
        cpu, memory, rss = self._read_cpu_memory()
        return {"cgroup_cpu_core_sec": cpu["usage_usec"] / 1_000_000 if "usage_usec" in cpu else None, "memory_mb": memory, "rss_mb": rss, "gpu_util_pct": self._last_util, "vram_mb": sample.vram_mb, "matched_pids": list(sample.matched_pids)}

    def stop(self) -> dict[str, Any]:
        """End the active period and return totals across all periods."""
        if self._baseline is not None:
            self._integrate(self._last_util)
            end, _, _ = self._read_cpu_memory()
            self._cpu = {k: v + end[k] - self._baseline[k] if v is not None and k in self._baseline and k in end and end[k] >= self._baseline[k] else None for k, v in self._cpu.items()}
            self._periods += 1
            self._baseline = None
        cpu = {_CPU_FIELDS[k]: v / 1_000_000 if self._periods > 0 and v is not None else None for k, v in self._cpu.items()}
        measured = self._covered_sec > 0
        observed = round(self._gpu_sec, 6) if measured else None
        return {"available": any(v is not None for v in cpu.values()) or measured, "sample_interval_sec": self._interval, "cpu": {**cpu, "peak_rss_mb": self._peak_rss, "peak_memory_mb": self._peak_memory, "samples": self._cpu_samples}, "gpu": {"available": measured, "attribution": "cgroup_pids" if measured else None, "gpu_sec": observed if not self._missing else None, "observed_gpu_sec": observed, "covered_sec": round(self._covered_sec, 6) if measured else None, "missing_intervals": self._missing, "avg_gpu_util_pct": round(100 * self._gpu_sec / self._covered_sec, 2) if measured else None, "peak_gpu_util_pct": self._peak_util, "peak_vram_mb": self._peak_vram, "samples": self._gpu_samples}}
