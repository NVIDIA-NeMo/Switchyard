# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone Fern project built from the repository documentation."""

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from scripts.fern_markdown import convert_page

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fern(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("fern-project")
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_fern_docs.py",
            "--output",
            str(output),
            "--source-ref",
            "main",
        ],
        cwd=ROOT,
        check=True,
    )
    return output / "fern"


def mkdocs_pages(value: str | list | dict) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    else:
        for entry in value.values() if isinstance(value, dict) else value:
            yield from mkdocs_pages(entry)


def fern_pages(entries: list[dict]) -> Iterator[Path]:
    for entry in entries:
        if "path" in entry:
            yield Path(entry["path"])
        yield from fern_pages(entry.get("contents", []))


def test_standalone_configuration_and_navigation(fern: Path) -> None:
    config = yaml.safe_load((fern / "docs.yml").read_text())
    assert config["global-theme"] == "nvidia"
    assert any(
        i.get("custom-domain") == "docs.nvidia.com/nemo/switchyard" for i in config["instances"]
    )
    assert json.loads((fern / "fern.config.json").read_text())["organization"] == "nvidia"

    mkdocs = yaml.load((ROOT / "mkdocs.yml").read_text(), Loader=yaml.BaseLoader)
    sources = list(mkdocs_pages(mkdocs["nav"]))
    navigation = yaml.safe_load((fern / "navigation.yml").read_text())
    paths = list(fern_pages(navigation["navigation"]))
    generated = [path.relative_to("pages").with_suffix(".md").as_posix() for path in paths]
    assert [path for path in generated if path in sources] == sources
    assert "routing_algorithms/prefill_routing.md" in generated
    assert len(paths) == len(set(paths))
    assert all((fern / path).is_file() for path in paths)


def test_internal_notes_are_excluded(fern: Path) -> None:
    assert not (fern / "pages/internal").exists()


def test_unmatched_backtick_does_not_hide_the_next_paragraph(tmp_path: Path) -> None:
    source = tmp_path / "index.md"
    guide = tmp_path / "guide.md"
    guide.write_text("# Guide\n", encoding="utf-8")
    example = "```markdown\n[fenced](guide.md)\n```"
    page = f"An unmatched ` here.\n\n{example}\n\nSee [guide](guide.md) or `[inline](guide.md)`.\n"
    source.write_text(page, encoding="utf-8")

    converted = convert_page(source, tmp_path, {guide.resolve(): "/guide"}, "main")

    assert converted == page.replace("[guide](guide.md)", "[guide](/guide)")


def test_assets_and_external_references(fern: Path) -> None:
    pages = fern / "pages"
    tuning = pages / "tuning/examples.mdx"
    image = re.search(
        r'(?:\]\(|src=["\'])([^)"\'\s]+configuration-pareto\.svg)', tuning.read_text()
    )
    assert image is not None
    asset = (tuning.parent / image[1]).resolve()
    assert asset.is_relative_to(fern.resolve())
    assert asset.read_bytes() == (ROOT / "docs/assets/tuning/configuration-pareto.svg").read_bytes()

    home = (pages / "index.mdx").read_text()
    assert "https://github.com/NVIDIA-NeMo/Switchyard/blob/main/examples/litellm/README.md" in home
    rust = (pages / "reference/rust_api.mdx").read_text()
    assert (
        "https://nvidia-nemo.github.io/Switchyard/rust/switchyard_runner/struct.Runner.html" in rust
    )
