# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path


def test_new_host_catalog_keeps_fields_required_by_pinned_codex(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "benchmark/codex_model_catalog_lib.py"
    spec = importlib.util.spec_from_file_location("catalog", path)
    catalog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(catalog)
    monkeypatch.setattr(
        catalog,
        "_load_codex_model_template",
        lambda _: {
            "slug": "new-host-model",
            "context_window": 262144,
            "base_instructions": "Keep the actual bundled instructions.",
            "supports_reasoning_summaries": False,
        },
    )
    model = catalog._build_codex_model_catalog(
        "codex", [("switchyard/handoff", "Handoff", "Pilot route")]
    )["models"][0]
    assert model["supports_parallel_tool_calls"] is True
    assert model["context_window"] == 262144
    assert "max_context_window" not in model
    assert model["base_instructions"] == "Keep the actual bundled instructions."
    assert model["supports_reasoning_summaries"] is False
    assert model["slug"] == "switchyard/handoff"
