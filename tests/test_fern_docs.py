# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone Fern project built from the repository documentation."""

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from scripts.fern_markdown import convert_page
from scripts.prepare_fern_pages import write_redirects

ROOT = Path(__file__).resolve().parents[1]


def write_snapshot(root: Path, label: str) -> None:
    docs = root / "docs"
    (docs / "assets").mkdir(parents=True)
    (root / "mkdocs.yml").write_text(
        f"nav:\n  - Home: index.md\n  - {label} Guide: getting_started.md\n"
    )
    (docs / "index.md").write_text(
        f"# {label} Home\n\n[Install](getting_started.md#install)\n"
        "![Logo](assets/logo.svg)\n[Source](../README.md)\n"
        '<a href="rust/switchyard_protocol/llm/struct.Message.html#structfield.role">Message</a>\n'
    )
    (docs / "getting_started.md").write_text(f"# {label} Guide\n\n## Install\n")
    (docs / "assets/logo.svg").write_text(f"<svg><title>{label}</title></svg>")
    (root / "README.md").write_text(label)


def build(root: Path, release: Path, output: Path) -> Path:
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_fern_docs.py",
            "--output",
            str(output),
            "--source-ref",
            "main",
            "--release-root",
            str(release),
            "--release-ref",
            "v0.4.0",
        ],
        cwd=root,
        check=True,
    )
    return output / "fern"


@pytest.fixture(scope="module")
def fern(tmp_path_factory: pytest.TempPathFactory) -> Path:
    release = tmp_path_factory.mktemp("release")
    write_snapshot(release, "Released")
    return build(ROOT, release, tmp_path_factory.mktemp("fern-project"))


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

    latest, dev = config["versions"]
    assert (latest["display-name"], latest["slug"]) == ("Latest (v0.4.0)", "latest")
    assert (dev["display-name"], dev["slug"]) == ("Dev", "dev")
    latest_nav = yaml.safe_load((fern / latest["path"]).read_text())
    assert list(fern_pages(latest_nav["navigation"])) == [
        Path("latest/pages/index.mdx"),
        Path("latest/pages/getting_started.mdx"),
    ]

    mkdocs = yaml.load((ROOT / "mkdocs.yml").read_text(), Loader=yaml.BaseLoader)
    sources = list(mkdocs_pages(mkdocs["nav"]))
    navigation = yaml.safe_load((fern / dev["path"]).read_text())
    paths = list(fern_pages(navigation["navigation"]))
    generated = [path.relative_to("dev/pages").with_suffix(".md").as_posix() for path in paths]
    assert [path for path in generated if path in sources] == sources
    assert "routing_algorithms/prefill_routing.md" in generated
    assert len(paths) == len(set(paths))
    assert all((fern / path).is_file() for path in paths)


def test_github_pages_redirects(tmp_path: Path) -> None:
    # Check the historical destinations against the routes in the next release.
    fern = build(ROOT, ROOT, tmp_path / "project")
    config = yaml.safe_load((fern / "docs.yml").read_text())
    stable = {
        item["source"]: "https://docs.nvidia.com" + item["destination"]
        for item in config["redirects"]
        if not item["source"].startswith("/dev/")
    }

    site = tmp_path / "site"
    write_redirects(site)
    pages = list(site.rglob("index.html"))
    assert len(pages) == 48
    for page in pages:
        source = "/" + page.relative_to(site).as_posix()
        html = page.read_text()
        refresh = re.search(r'<meta http-equiv="refresh" content="0; url=([^"]+)">', html)
        assert refresh, source
        target = refresh[1]
        canonical = target.split("#")[0]
        assert canonical in stable.values()
        if source in stable:
            assert target == stable[source]
        assert f'<link rel="canonical" href="{canonical}">' in html
        assert f'<a href="{target}">' in html

    assert (
        "#plan-and-execute"
        in (site / "routing_algorithms/plan_execute_routing/index.html").read_text()
    )
    for path in ("rust", "pr-preview", "skill_distillation", "recipes/oci_generative_ai"):
        assert not (site / path).exists()


def test_internal_notes_are_excluded(fern: Path) -> None:
    for channel in ("latest", "dev"):
        assert not (fern / channel / "pages/internal").exists()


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
    pages = fern / "dev/pages"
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


def test_main_edit_leaves_latest_on_the_release(tmp_path: Path) -> None:
    release = tmp_path / "release"
    checkout = tmp_path / "checkout"
    output = tmp_path / "output"
    write_snapshot(release, "Released")
    write_snapshot(checkout, "Development")
    shutil.copytree(ROOT / "fern", checkout / "fern")
    (checkout / "scripts").mkdir()
    for name in ("prepare_fern_docs.py", "fern_markdown.py"):
        shutil.copyfile(ROOT / "scripts" / name, checkout / "scripts" / name)

    fern = build(checkout, release, output)
    latest = fern / "latest/pages"
    dev = fern / "dev/pages"
    for pages, source, ref, route in (
        (latest, release, "v0.4.0", "/nemo/switchyard/released-guide"),
        (dev, checkout, "main", "/nemo/switchyard/dev/development-guide"),
    ):
        home = (pages / "index.mdx").read_text()
        assert f"[Install]({route}#install)" in home
        assert "[#install]" in (pages / "getting_started.mdx").read_text()
        assert f"https://github.com/NVIDIA-NeMo/Switchyard/blob/{ref}/README.md" in home
        assert (pages / "assets/logo.svg").read_bytes() == (
            source / "docs/assets/logo.svg"
        ).read_bytes()

    rust_path = "switchyard_protocol/llm/struct.Message.html#structfield.role"
    assert (
        "https://docs.rs/switchyard-protocol/0.4.0/" + rust_path
        in (latest / "index.mdx").read_text()
    )
    assert (
        "https://nvidia-nemo.github.io/Switchyard/rust/" + rust_path
        in (dev / "index.mdx").read_text()
    )

    config = yaml.safe_load((fern / "docs.yml").read_text())
    redirects = {item["source"]: item["destination"] for item in config["redirects"]}
    assert len(redirects) == len(config["redirects"])
    assert redirects["/getting_started"] == "/nemo/switchyard/released-guide"
    assert redirects["/dev/getting_started"] == "/nemo/switchyard/dev/development-guide"

    released_files = {p: p.read_bytes() for p in latest.rglob("*") if p.is_file()}
    (checkout / "docs/getting_started.md").write_text(
        "# Development Guide\n\n## Install\nNew behavior.\n"
    )
    build(checkout, release, output)
    assert "New behavior." in (dev / "getting_started.mdx").read_text()
    assert {p: p.read_bytes() for p in latest.rglob("*") if p.is_file()} == released_files
