# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a standalone Fern project from the published Switchyard Markdown."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from fern_markdown import convert_page

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def page_title(source: Path) -> str:
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return source.stem.replace("_", " ").title()


def navigation(entries: list, parent: str, routes: dict[Path, str]) -> list[dict]:
    result = []
    for entry in entries:
        if isinstance(entry, str):
            label, value = page_title(DOCS / entry), entry
        else:
            ((label, value),) = entry.items()
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        route = f"{parent}/{slug}"
        if isinstance(value, list):
            result.append(
                {"section": label, "slug": slug, "contents": navigation(value, route, routes)}
            )
        else:
            source = (DOCS / value).resolve()
            source.relative_to(DOCS)
            if source in routes or route in routes.values():
                raise ValueError(f"Duplicate Fern page or route for {value}: {route}")
            routes[source] = route
            result.append(
                {"page": label, "slug": slug, "path": f"pages/{Path(value).with_suffix('.mdx')}"}
            )
    return result


def prepare(output: Path, source_ref: str) -> None:
    fern = output.resolve() / "fern"
    marker = fern / ".switchyard-docs-build"
    if fern.exists() and not marker.is_file() and any(fern.iterdir()):
        raise ValueError(f"Choose a fresh output directory. {fern} already contains files.")

    fern.mkdir(parents=True, exist_ok=True)
    marker.touch()
    config = yaml.safe_load((ROOT / "fern/docs.yml").read_text(encoding="utf-8"))
    prefix = urlsplit("https://" + config["instances"][0]["custom-domain"]).path
    # BaseLoader reads the navigation without evaluating MkDocs plugin tags.
    mkdocs = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    routes: dict[Path, str] = {}
    nav = navigation(mkdocs["nav"], prefix, routes)

    # MkDocs serves this linked guide outside its sidebar.
    prefill = "routing_algorithms/prefill_routing.md"
    if DOCS / prefill not in routes:
        hidden = navigation([{"Prefill Routing": prefill}], prefix, routes)
        hidden[0]["hidden"] = True
        nav.extend(hidden)

    redirects = []
    published = set()
    for source, route in routes.items():
        relative = source.relative_to(DOCS)
        path = fern / "pages" / relative.with_suffix(".mdx")
        published.add(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(convert_page(source, DOCS, routes, source_ref), encoding="utf-8")

        old = relative.with_suffix("")
        if old.name == "index":
            old = old.parent
        legacy = "" if old == Path(".") else "/" + old.as_posix()
        if legacy and prefix + legacy != route:
            redirects.append({"source": legacy, "destination": route})
        redirects.append({"source": legacy + "/index.html", "destination": route})

    config["redirects"] = redirects
    (fern / "docs.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (fern / "navigation.yml").write_text(
        yaml.safe_dump({"navigation": nav}, sort_keys=False), encoding="utf-8"
    )
    shutil.copyfile(ROOT / "fern/fern.config.json", fern / "fern.config.json")
    for asset in (DOCS / "assets").rglob("*"):
        if asset.is_file():
            target = fern / "pages" / asset.relative_to(DOCS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, target)
            published.add(target)
    for stale in (fern / "pages").rglob("*"):
        if stale.is_file() and stale not in published:
            stale.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for the standalone project"
    )
    parser.add_argument("--source-ref", help="Git ref for links to source files (defaults to HEAD)")
    args = parser.parse_args()
    source_ref = (
        args.source_ref
        or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    )
    prepare(args.output, source_ref)
