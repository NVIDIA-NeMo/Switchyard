# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt the public MkDocs Markdown sources to Fern MDX."""

import html
import json
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

REPOSITORY = "https://github.com/NVIDIA-NeMo/Switchyard"
RUSTDOC = "https://nvidia-nemo.github.io/Switchyard/rust/"
RUSTDOC_LINK = re.compile(rf"(?:{re.escape(RUSTDOC)}|(?:\.\./|\./)*rust/)([^?#]+)(.*)")
FENCE = re.compile(r"^(?:[ \t>]*)(?:[-+*] |\d+[.)] )?(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
DESTINATION = re.compile(
    r"""(?P<prefix>\]\(\s*|^ {0,3}\[[^\]\n]+\]:[ \t]*)(?:<(?P<angle>[^>\n]+)>|(?P<path>[^\s)]+))""",
    re.MULTILINE,
)
HTML_URL = re.compile(r"""(?P<prefix>\b(?:href|src)=)(?P<quote>["'])(?P<path>.*?)(?P=quote)""")
ADMONITION = re.compile(
    r'^!!! (?P<kind>info|note|warning)(?: "(?P<title>[^"\n]*)")?[ \t]*\n'
    r"(?P<body>(?:\n|^    [^\n]*(?:\n|$))+)",
    re.MULTILINE,
)


def _mask_code(text: str) -> tuple[str, Callable[[str], str]]:
    """Keep fenced examples and inline code byte-for-byte across prose substitutions."""
    literals: list[str] = []

    def save(value: str) -> str:
        literals.append(value)
        return f"\x00{len(literals) - 1}\x00"

    lines: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        lines.append(INLINE_CODE.sub(lambda m: save(m[0]), "".join(paragraph)))
        paragraph.clear()

    block: list[str] = []
    marker = ""
    for line in text.splitlines(keepends=True):
        fence = FENCE.match(line)
        if marker:
            block.append(line)
            if fence and fence["marker"].startswith(marker) and not fence["info"].strip():
                lines.append(save("".join(block).removesuffix("\n")) + "\n")
                block.clear()
                marker = ""
        elif fence:
            flush_paragraph()
            marker = fence["marker"]
            block.append(line)
        elif line.strip():
            paragraph.append(line)
        else:
            flush_paragraph()
            lines.append(line)
    flush_paragraph()
    if block:
        lines.append(save("".join(block)))

    def restore(value: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: literals[int(m[1])], value)

    return "".join(lines), restore


def _admonition(match: re.Match[str]) -> str:
    tag = {"info": "Info", "note": "Note", "warning": "Warning"}[match["kind"]]
    body = re.sub(r"^    ", "", match["body"], flags=re.MULTILINE).strip()
    title = f"**{match['title']}**\n\n" if match["title"] else ""
    return f"<{tag}>\n\n{title}{body}\n\n</{tag}>\n\n"


def _anchors(text: str, restore: Callable[[str], str]) -> str:
    # Fern and MkDocs assign different slugs to punctuation and underscores.
    used: set[str] = set()

    def heading(match: re.Match[str]) -> str:
        title = html.unescape(restore(match["title"]))
        plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
        slug = re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", plain).strip().lower())
        unique = slug
        counter = 1
        while unique in used:
            unique = f"{slug}_{counter}"
            counter += 1
        used.add(unique)
        return f"{match[0]} [#{unique}]"

    return re.sub(r"^(?P<level>#{2,6}) +(?P<title>.+)$", heading, text, flags=re.MULTILINE)


def convert_page(
    source: Path,
    docs_dir: Path,
    routes: dict[Path, str],
    source_ref: str,
    *,
    release_version: str | None = None,
) -> str:
    """Return Fern Markdown while resolving links against the authored source file."""
    source = source.resolve()
    docs_dir = docs_dir.resolve()
    repo = docs_dir.parent
    ref = quote(source_ref, safe="/")
    text, restore = _mask_code(source.read_text(encoding="utf-8"))

    def resolve(destination: str) -> str:
        if rust := RUSTDOC_LINK.fullmatch(destination):
            rust_path, suffix = rust.groups()
            if release_version:
                crate = rust_path.split("/", 1)[0]
                package = crate.replace("_", "-")
                return f"https://docs.rs/{package}/{release_version}/{rust_path}{suffix}"
            return RUSTDOC + rust_path + suffix
        if release_version:
            for kind in ("blob", "tree"):
                start = f"{REPOSITORY}/{kind}/main/"
                if destination.startswith(start):
                    return f"{REPOSITORY}/{kind}/{ref}/" + destination.removeprefix(start)
        url = urlsplit(destination)
        if not url.path or url.scheme or url.netloc or url.path.startswith("/"):
            return destination
        suffix = destination[len(url.path) :]
        path = unquote(url.path)
        target = (source.parent / path).resolve()
        if target in routes:
            return routes[target] + suffix
        if target.is_relative_to(docs_dir) and target.suffix.lower() in {
            ".svg",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".webp",
            ".avif",
        }:
            return destination if path.startswith(".") else "./" + destination
        if target.is_relative_to(repo) and target.exists():
            relative = quote(target.relative_to(repo).as_posix())
            if target.is_relative_to(docs_dir) and target.suffix == ".rs":
                return f"https://raw.githubusercontent.com/NVIDIA-NeMo/Switchyard/{ref}/{relative}{suffix}"
            kind = "tree" if target.is_dir() else "blob"
            return f"{REPOSITORY}/{kind}/{ref}/{relative}{suffix}"
        return destination

    def markdown_link(match: re.Match[str]) -> str:
        destination = resolve(match["angle"] or match["path"])
        if match["angle"] is not None:
            destination = f"<{destination}>"
        return match["prefix"] + destination

    text = DESTINATION.sub(markdown_link, text)
    text = HTML_URL.sub(lambda m: m["prefix"] + m["quote"] + resolve(m["path"]) + m["quote"], text)
    # Fern parses a pair of unescaped currency signs as inline math.
    text = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text)
    text = ADMONITION.sub(_admonition, text)
    text = re.sub(
        r'<details markdown="1">\s*<summary>(.*?)</summary>',
        lambda m: f'<Accordion title="{html.escape(m[1], quote=True)}">',
        text,
    ).replace("</details>", "</Accordion>")
    text = _anchors(text, restore)
    title_match = re.search(r"^# (.+)\n", text, flags=re.MULTILINE)
    if title_match:
        title = restore(title_match[1]).replace("`", "")
        text = text[: title_match.start()] + text[title_match.end() :]
        if not text.startswith("---\n"):
            text = f"---\ntitle: {json.dumps(title, ensure_ascii=False)}\n---\n\n" + text.lstrip(
                "\n"
            )
    return restore(text)
