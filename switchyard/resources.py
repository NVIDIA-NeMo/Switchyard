# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure one local Linux cgroup v2 workload on demand."""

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
        # A workload can exit between any two reads.
        return ""


def _counters(path: Path) -> dict[str, int]:
    result = {}
    for line in _read(path).splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdecimal():
            result[fields[0]] = int(fields[1])
    return result


def _pids(path: Path) -> set[int]:
    pids = set()
    for value in _read(path).split():
        if not value.isdecimal() or (pid := int(value)) == 0:
            return set()
        pids.add(pid)
    return pids


@dataclass(frozen=True)
class GpuSample:
    """One process-scoped reading. Utilization sums across devices."""

    matched_pids: tuple[int, ...] = ()
    gpu_util_pct: int | None = None
    vram_mb: int | None = None


_NO_GPU = GpuSample()


def _parse_pmon(text: str, before: set[int], after: set[int]) -> GpuSample:
    # Drivers add columns between the utilization counters and frame buffer usage.
    header = False
    fb = None
    rows: dict[tuple[int, int], tuple[str, str]] = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "#":
            if fields[1:6] == ["gpu", "pid", "type", "sm", "mem"]:
                header = True
                if "fb" in fields:
                    fb = fields.index("fb") - 1
            continue
        if not header or len(fields) < 5 or not fields[0].isdecimal():
            return _NO_GPU
        if fields[1] == "-":
            continue
        if not fields[1].isdecimal():
            return _NO_GPU
        pid = int(fields[1])
        if (pid in before) != (pid in after):
            return _NO_GPU
        if pid not in before:
            continue
        key = int(fields[0]), pid
        values = fields[3], fields[fb] if fb is not None and fb < len(fields) else "-"
        if rows.setdefault(key, values) != values:
            return _NO_GPU

    if not rows:
        return _NO_GPU
    busy: dict[int, int] = {}
    valid = True
    vram: int | None = 0
    for (device, _), (sm, memory) in rows.items():
        if not sm.isdecimal() or int(sm) > 100:
            valid = False
        elif int(sm):
            # Per-process percentages cannot tell us how long two processes overlapped.
            if device in busy:
                valid = False
            busy[device] = int(sm)
        vram = vram + int(memory) if vram is not None and memory.isdecimal() else None
    pids = tuple(sorted({pid for _, pid in rows}))
    return GpuSample(pids, sum(busy.values()) if valid else None, vram)


class CgroupResources:
    """Collect CPU, memory and optional GPU samples between start() and stop()."""

    def __init__(self, cgroup: str | Path, interval_sec: float = 1.0):
        if not math.isfinite(interval_sec) or interval_sec <= 0:
            raise ValueError("interval_sec must be finite and positive")
        self._cgroup = Path(cgroup)
        self._interval = interval_sec
        self._baseline: dict[str, int] | None = None
        self._cpu: dict[str, int | None] = dict.fromkeys(_CPU_FIELDS, 0)
        self._cpu_samples = 0
        self._peak_memory: float | None = None
        self._peak_rss: float | None = None
        self._gpu_samples = 0
        self._missing = 0
        self._gpu_sec = 0.0
        self._covered_sec = 0.0
        self._peak_util: int | None = None
        self._peak_vram: int | None = None

    def read_gpu(self) -> GpuSample:
        """Probe NVIDIA GPUs once. The caller must share the host PID namespace."""
        procs = self._cgroup / "cgroup.procs"
        before = _pids(procs)
        if not before:
            return _NO_GPU
        try:
            result = subprocess.run(
                ["nvidia-smi", "pmon", "-c", "1", "-s", "um"],
                capture_output=True,
                text=True,
                errors="replace",
                check=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return _NO_GPU
        return _parse_pmon(result.stdout, before, _pids(procs))

    def _read_cpu_memory(self) -> tuple[dict[str, int], float | None, float | None]:
        cpu = _counters(self._cgroup / "cpu.stat")
        self._cpu_samples += int("usage_usec" in cpu)
        current = _read(self._cgroup / "memory.current").strip()
        memory = int(current) / _MIB if current.isdecimal() else None
        if memory is not None:
            self._peak_memory = max(self._peak_memory or 0, memory)
        stats = _counters(self._cgroup / "memory.stat")
        rss = None
        if "anon" in stats and "file_mapped" in stats:
            rss = (stats["anon"] + stats["file_mapped"]) / _MIB
            self._peak_rss = max(self._peak_rss or 0, rss)
        return cpu, memory, rss

    def start(self) -> None:
        """Take a fresh baseline without counting work between periods."""
        if self._baseline is not None:
            raise RuntimeError("Stop the current measurement before starting another")
        self._baseline, _, _ = self._read_cpu_memory()
        self._last_ts = time.monotonic()
        self._last_util: int | None = None

    def _integrate(self, util: int | None) -> None:
        now = time.monotonic()
        elapsed = now - self._last_ts
        self._last_ts = now
        if elapsed == 0:
            return
        if util is None or elapsed > 2 * self._interval:
            self._missing += 1
            return
        self._gpu_sec += elapsed * util / 100
        self._covered_sec += elapsed

    def sample(self, gpu: GpuSample = _NO_GPU) -> dict[str, Any]:
        """Record a point. Pass read_gpu() to include per-process GPU activity."""
        if self._baseline is None:
            raise RuntimeError("Call start() before taking samples")
        self._last_util = gpu.gpu_util_pct
        self._integrate(self._last_util)
        if self._last_util is not None:
            self._gpu_samples += 1
            self._peak_util = max(self._peak_util or 0, self._last_util)
        if gpu.vram_mb is not None:
            self._peak_vram = max(self._peak_vram or 0, gpu.vram_mb)
        cpu, memory, rss = self._read_cpu_memory()
        return {
            "cgroup_cpu_core_sec": cpu["usage_usec"] / 1_000_000 if "usage_usec" in cpu else None,
            "memory_mb": memory,
            "rss_mb": rss,
            "gpu_util_pct": self._last_util,
            "vram_mb": gpu.vram_mb,
            "matched_pids": list(gpu.matched_pids),
        }

    def stop(self) -> dict[str, Any]:
        """Finish the active period and return totals for all measured periods."""
        if self._baseline is not None:
            self._integrate(self._last_util)
            end, _, _ = self._read_cpu_memory()
            for key, total in self._cpu.items():
                start = self._baseline.get(key)
                if total is None or start is None or key not in end or end[key] < start:
                    self._cpu[key] = None
                else:
                    self._cpu[key] = total + end[key] - start
            self._baseline = None

        cpu = {
            _CPU_FIELDS[key]: value / 1_000_000 if self._cpu_samples and value is not None else None
            for key, value in self._cpu.items()
        }
        measured = self._covered_sec > 0
        observed = round(self._gpu_sec, 6) if measured else None
        return {
            "available": cpu["cpu_core_sec"] is not None or measured,
            "sample_interval_sec": self._interval,
            "cpu": {
                **cpu,
                "peak_rss_mb": self._peak_rss,
                "peak_memory_mb": self._peak_memory,
                "samples": self._cpu_samples,
            },
            "gpu": {
                "available": measured,
                "attribution": "cgroup_pids" if measured else None,
                "gpu_sec": observed if not self._missing else None,
                "observed_gpu_sec": observed,
                "covered_sec": round(self._covered_sec, 6) if measured else None,
                "missing_intervals": self._missing,
                "avg_gpu_util_pct": round(100 * self._gpu_sec / self._covered_sec, 2)
                if measured
                else None,
                "peak_gpu_util_pct": self._peak_util,
                "peak_vram_mb": self._peak_vram,
                "samples": self._gpu_samples,
            },
        }
