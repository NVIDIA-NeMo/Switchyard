# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from switchyard import resources
from switchyard.resources import CgroupResources

_HEADER = "# gpu pid type sm mem enc dec jpg ofa fb command\n"


def _install_pmon(directory: Path, rows: str) -> None:
    (exe := directory / "nvidia-smi").write_text(f"#!/bin/sh\nprintf '%s' '{_HEADER}{rows}'\n")
    exe.chmod(0o755)


def test_cpu_memory_and_counter_reset(tmp_path: Path) -> None:
    cpu, mem, stat = tmp_path / "cpu.stat", tmp_path / "memory.current", tmp_path / "memory.stat"
    cpu.write_text("usage_usec 4000000\nuser_usec 3000000\nsystem_usec 1000000")
    mem.write_text(str(16 << 20))
    usage = CgroupResources(tmp_path)
    usage.start()
    mem.write_text(str(8 << 20))
    cpu.write_text("usage_usec 5500000\nuser_usec 4250000\nsystem_usec 1250000")
    usage.stop()
    cpu.write_text("usage_usec 9000000\nuser_usec 7000000\nsystem_usec 2000000")
    usage.start()
    stat.write_text(f"anon {3 << 20}\nfile_mapped {2 << 20}")
    usage.sample()
    cpu.write_text("usage_usec 9250000\nuser_usec 7100000\nsystem_usec 2150000")
    res = usage.stop()["cpu"]
    assert (res["cpu_core_sec"], res["user_sec"], res["system_sec"], res["peak_memory_mb"], res["peak_rss_mb"]) == (1.75, 1.35, 0.4, 16, 5)
    usage.start()
    cpu.write_text("usage_usec 50")
    assert usage.stop()["cpu"]["cpu_core_sec"] is None


def test_scoped_gpu_and_missing_intervals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 1.0, 1.5, 15.0, 19.0, 20.0])
    monkeypatch.setattr(resources, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "cgroup.procs").write_text("21\n22\n")
    _install_pmon(tmp_path, "0 21 C 80 5 - - - - 120 a\n0 99 C 90 2 - - - - 900 x\n1 21 C 40 0 - - - - 110 a\n1 22 C 0 0 - - - - 10 b\n")
    usage = CgroupResources(tmp_path)
    usage.start()
    pt = usage.sample(usage.read_gpu())
    assert (pt["matched_pids"], pt["gpu_util_pct"], pt["vram_mb"]) == ([21, 22], 120, 240) and usage.stop()["gpu"]["gpu_sec"] == 1.8
    usage.start()
    usage.sample(resources.GpuSample((21,), 50, 10))
    gpu = usage.stop()["gpu"]
    assert (gpu["gpu_sec"], gpu["observed_gpu_sec"], gpu["covered_sec"]) == (None, 2.3, 2.5)


@pytest.mark.parametrize("rows", ["", "0 77 C 95 0 - - - - 10 x", "0 21 C 101 0 - - - - 10 x", "0 21 C 15 0 - - - - 10 a\n0 22 C 30 0 - - - - 20 b", "0 21 C 15 0 - - - - 10 a\n0 21 C 30 0 - - - - 10 a"])
def test_ambiguous_or_missing_gpu_is_not_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: str) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "cgroup.procs").write_text("21\n22\n")
    _install_pmon(tmp_path, rows)
    usage = CgroupResources(tmp_path)
    usage.start()
    assert usage.sample(usage.read_gpu())["gpu_util_pct"] is None and usage.stop()["gpu"]["gpu_sec"] is None
    assert resources._parse_pmon(_HEADER + "0 21 C 30 0 - - - - 10 a\n1 22 C 40 0 - - - - 20 b", {21, 22}, {21}).gpu_util_pct is None
