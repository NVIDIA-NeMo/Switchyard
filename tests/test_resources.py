# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from switchyard import resources
from switchyard.resources import CgroupResources


def test_cpu_excludes_gaps_and_samples_memory_at_both_boundaries(tmp_path: Path) -> None:
    cpu = tmp_path / "cpu.stat"
    memory = tmp_path / "memory.current"
    stats = tmp_path / "memory.stat"
    cpu.write_text("usage_usec 4000000\nuser_usec 3000000\nsystem_usec 1000000")
    memory.write_text(str(16 << 20))
    usage = CgroupResources(tmp_path)
    usage.start()
    memory.write_text(str(8 << 20))
    cpu.write_text("usage_usec 5500000\nuser_usec 4250000\nsystem_usec 1250000")
    usage.stop()

    cpu.write_text("usage_usec 9000000\nuser_usec 7000000\nsystem_usec 2000000")
    usage.start()
    stats.write_text(f"anon {3 << 20}\nfile_mapped {2 << 20}\nfile {6 << 20}")
    cpu.write_text("usage_usec 9250000\nuser_usec 7100000\nsystem_usec 2150000")
    result = usage.stop()["cpu"]
    assert result["cpu_core_sec"] == 1.75
    assert result["user_sec"] == 1.35
    assert result["system_sec"] == 0.4
    assert result["peak_memory_mb"] == 16
    assert result["peak_rss_mb"] == 5


@pytest.mark.parametrize("end", ["usage_usec 50", "user_usec 200"])
def test_lost_or_reset_counter_invalidates_the_total(tmp_path: Path, end: str) -> None:
    cpu = tmp_path / "cpu.stat"
    cpu.write_text("usage_usec 100")
    usage = CgroupResources(tmp_path)
    usage.start()
    cpu.write_text(end)
    usage.stop()
    cpu.write_text("usage_usec 500")
    usage.start()
    cpu.write_text("usage_usec 800")
    assert usage.stop()["cpu"]["cpu_core_sec"] is None


_HEADER = "# gpu pid type sm mem enc dec jpg ofa fb command\n"


def _install_pmon(directory: Path, rows: str) -> None:
    executable = directory / "nvidia-smi"
    executable.write_text(f"#!/bin/sh\nprintf '%s' '{_HEADER}{rows}'\n")
    executable.chmod(0o755)


class _Clock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now


def test_scoped_gpu_seconds_and_partial_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(resources, "time", clock)
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "cgroup.procs").write_text("21\n22\n")
    _install_pmon(
        tmp_path,
        "0 21 C 80 5 - - - - 120 worker\n"
        "0 21 C 80 5 - - - - 120 worker\n"
        "0 99 C 90 2 - - - - 900 unrelated\n"
        "1 21 C 40 0 - - - - 110 worker\n"
        "1 22 C 0 0 - - - - 10 idle\n",
    )
    usage = CgroupResources(tmp_path)
    usage.start()
    clock.now = 1
    point = usage.sample(usage.read_gpu())
    assert point["matched_pids"] == [21, 22]
    assert point["gpu_util_pct"] == 120
    assert point["vram_mb"] == 240
    clock.now = 1.5
    report = usage.stop()
    assert report["gpu"]["gpu_sec"] == 1.8
    assert report["cpu"]["cpu_core_sec"] is None

    clock.now = 15
    usage.start()
    clock.now = 16
    (tmp_path / "nvidia-smi").unlink()
    usage.sample(usage.read_gpu())
    clock.now = 17
    gpu = usage.stop()["gpu"]
    assert gpu["gpu_sec"] is None
    assert gpu["observed_gpu_sec"] == 1.8
    assert gpu["covered_sec"] == 1.5


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "0 - - - - - - - - - -",
        "0 77 C 95 0 - - - - 10 unrelated",
        "0 21 C - 0 - - - - 10 unsupported",
        "0 21 C 101 0 - - - - 10 invalid",
        "0 21 C 15 0 - - - - 10 a\n0 22 C 30 0 - - - - 20 b",
        "0 21 C 15 0 - - - - 10 a\n0 21 C 30 0 - - - - 10 a",
    ],
)
def test_ambiguous_or_missing_gpu_activity_is_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: str
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "cgroup.procs").write_text("21\n22\n")
    _install_pmon(tmp_path, rows)
    usage = CgroupResources(tmp_path)
    usage.start()
    assert usage.sample(usage.read_gpu())["gpu_util_pct"] is None
    assert usage.stop()["gpu"]["gpu_sec"] is None


def test_a_stalled_probe_cannot_cover_a_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(resources, "time", clock)
    usage = CgroupResources(tmp_path)
    usage.start()
    clock.now = 4
    usage.sample(resources.GpuSample((42,), 50, 10))
    clock.now = 5
    gpu = usage.stop()["gpu"]
    assert gpu["gpu_sec"] is None
    assert gpu["observed_gpu_sec"] == 0.5
    assert gpu["covered_sec"] == 1


def test_pid_leaving_during_probe_invalidates_even_a_partial_match() -> None:
    sample = resources._parse_pmon(
        _HEADER + "0 21 C 30 0 - - - - 10 a\n1 22 C 40 0 - - - - 20 b", {21, 22}, {21}
    )
    assert sample.gpu_util_pct is None
    assert sample.vram_mb is None
