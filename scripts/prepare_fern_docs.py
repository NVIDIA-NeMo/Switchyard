# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a standalone Fern project from the published Switchyard Markdown."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import yaml
from fern_markdown import convert_page

ROOT = Path(__file__).resolve().parents[1]
STABLE_TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+")


def page_title(source: Path) -> str:
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return source.stem.replace("_", " ").title()


def navigation(
    entries: list, docs: Path, channel: str, parent: str, routes: dict[Path, str]
) -> list[dict]:
    result = []
    for entry in entries:
        if isinstance(entry, str):
            label, value = page_title(docs / entry), entry
        else:
            ((label, value),) = entry.items()
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        route = f"{parent}/{slug}"
        if isinstance(value, list):
            result.append(
                {
                    "section": label,
                    "slug": slug,
                    "contents": navigation(value, docs, channel, route, routes),
                }
            )
        else:
            source = (docs / value).resolve()
            source.relative_to(docs)
            if source in routes or route in routes.values():
                raise ValueError(f"Duplicate Fern page or route for {value}: {route}")
            routes[source] = route
            result.append(
                {
                    "page": label,
                    "slug": slug,
                    "path": f"{channel}/pages/{Path(value).with_suffix('.mdx')}",
                }
            )
    return result


def write_version(
    fern: Path, root: Path, ref: str, base: str, *, release: bool
) -> list[dict[str, str]]:
    docs = root.resolve() / "docs"
    channel = "latest" if release else "dev"
    subpath = "" if release else "/dev"
    prefix = base + subpath
    # BaseLoader reads the navigation without evaluating MkDocs plugin tags.
    mkdocs = yaml.load((root / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    routes: dict[Path, str] = {}
    nav = navigation(mkdocs["nav"], docs, channel, prefix, routes)

    # MkDocs serves this linked guide outside its sidebar.
    prefill = "routing_algorithms/prefill_routing.md"
    if (docs / prefill).is_file() and docs / prefill not in routes:
        hidden = navigation([{"Prefill Routing": prefill}], docs, channel, prefix, routes)
        hidden[0]["hidden"] = True
        nav.extend(hidden)

    pages = fern / channel / "pages"
    published = set()
    redirects = []
    for source, route in routes.items():
        relative = source.relative_to(docs)
        path = pages / relative.with_suffix(".mdx")
        published.add(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = convert_page(
            source, docs, routes, ref, release_version=ref[1:] if release else None
        )
        path.write_text(content, encoding="utf-8")

        old = relative.with_suffix("")
        if old.name == "index":
            old = old.parent
        legacy = "" if old == Path(".") else "/" + old.as_posix()
        if legacy and prefix + legacy != route:
            redirects.append({"source": subpath + legacy, "destination": route})
        redirects.append({"source": subpath + legacy + "/index.html", "destination": route})

    (fern / f"{channel}.yml").write_text(
        yaml.safe_dump({"navigation": nav}, sort_keys=False), encoding="utf-8"
    )
    for asset in (docs / "assets").rglob("*"):
        if asset.is_file():
            target = pages / asset.relative_to(docs)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, target)
            published.add(target)
    for stale in pages.rglob("*"):
        if stale.is_file() and stale not in published:
            stale.unlink()
    return redirects


def prepare(output: Path, source_ref: str, release_root: Path, release_ref: str) -> None:
    if not STABLE_TAG.fullmatch(release_ref):
        raise ValueError(f"Expected a stable release tag such as v0.4.0, got {release_ref!r}")
    fern = output.resolve() / "fern"
    marker = fern / ".switchyard-docs-build"
    if fern.exists() and not marker.is_file() and any(fern.iterdir()):
        raise ValueError(f"Choose a fresh output directory. {fern} already contains files.")

    fern.mkdir(parents=True, exist_ok=True)
    marker.touch()
    config = yaml.safe_load((ROOT / "fern/docs.yml").read_text(encoding="utf-8"))
    base = urlsplit("https://" + config["instances"][0]["custom-domain"]).path
    config["versions"][0]["display-name"] = f"Latest ({release_ref})"
    config["redirects"] = write_version(fern, release_root, release_ref, base, release=True)
    config["redirects"].extend(write_version(fern, ROOT, source_ref, base, release=False))
    (fern / "docs.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    shutil.copyfile(ROOT / "fern/fern.config.json", fern / "fern.config.json")
    # Remove the previous single-version build after writing the new configuration.
    (fern / "navigation.yml").unlink(missing_ok=True)
    if (fern / "pages").is_dir():
        shutil.rmtree(fern / "pages")


def local_release_tag() -> str:
    tags = subprocess.check_output(
        ["git", "tag", "--list", "v*", "--sort=-version:refname"], cwd=ROOT, text=True
    ).splitlines()
    for tag in tags:
        if STABLE_TAG.fullmatch(tag):
            return tag
    raise ValueError(
        "Fetch the stable release tags with git fetch --tags to preview both versions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for the standalone project"
    )
    parser.add_argument("--source-ref", help="Git ref for links to source files (defaults to HEAD)")
    parser.add_argument(
        "--release-root", type=Path, help="Checkout of the published stable release"
    )
    parser.add_argument("--release-ref", help="Stable tag for the release guides, such as v0.4.0")
    args = parser.parse_args()
    if args.release_root and not args.release_ref:
        parser.error("--release-root requires --release-ref")
    source_ref = (
        args.source_ref
        or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    )
    if args.release_root:
        prepare(args.output, source_ref, args.release_root, args.release_ref)
    else:
        release_tag = args.release_ref or local_release_tag()
        if not STABLE_TAG.fullmatch(release_tag):
            parser.error("--release-ref must be a stable tag such as v0.4.0")
        with TemporaryDirectory(prefix="switchyard-release-") as directory:
            subprocess.run(
                ["git", "clone", "--quiet", "--shared", "--no-checkout", str(ROOT), directory],
                check=True,
            )
            subprocess.run(
                ["git", "checkout", "--quiet", "--detach", f"refs/tags/{release_tag}"],
                cwd=directory,
                check=True,
            )
            prepare(args.output, source_ref, Path(directory), release_tag)
