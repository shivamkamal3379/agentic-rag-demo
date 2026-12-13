"""Turn Mintlify-flavoured MDX into clean Markdown.

- drops frontmatter (keeps `title`), import lines, HTML comments
- drops `:::js` blocks, unwraps `:::python` blocks (the corpus is Python-focused)
- removes self-closing JSX components (code-sample embeds), unwraps container tags
  (<Tip>, <Note>, <Tab title="...">, <Accordion title="...">) and keeps their text
- rewrites `@[`name`]` API references and Markdown links to plain text
Code fences are left untouched.
"""

from __future__ import annotations

import hashlib
import re

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
TITLE_RE = re.compile(r"^title:\s*[\"']?(.*?)[\"']?\s*$", re.M)
IMPORT_RE = re.compile(r"^import\s+.+\s+from\s+['\"].+['\"];?\s*$")
COMMENT_RE = re.compile(r"<!--.*?-->|\{/\*.*?\*/\}", re.S)
SELF_CLOSING_JSX_RE = re.compile(r"<[A-Z][A-Za-z0-9]*(\s[^<>]*)?/>")
TITLED_TAG_RE = re.compile(r"<(?:Tab|Accordion|Step|Card|Update)\b[^>]*?title=\"([^\"]+)\"[^>]*>")
OPEN_TAG_RE = re.compile(r"</?[A-Z][A-Za-z0-9]*(\s[^<>]*)?>")
API_REF_RE = re.compile(r"@\[(`?[^\]]+?`?)\](?:\[[^\]]*\])?")
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]+\)")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)|<img\b[^>]*>", re.I)
FENCE_RE = re.compile(r"^\s*(```|~~~)")
MAX_LINE_CHARS = 1000


def split_frontmatter(text: str) -> tuple[str, str]:
    """Return (title, body)."""
    title = ""
    m = FRONTMATTER_RE.match(text)
    if m:
        t = TITLE_RE.search(m.group(1))
        if t:
            title = t.group(1).strip()
        text = text[m.end() :]
    return title, text


def _strip_language_blocks(lines: list[str]) -> list[str]:
    out: list[str] = []
    mode = None  # None | "keep" | "drop"
    in_fence = False
    for line in lines:
        s = line.strip()
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence:
            if s in (":::js", ":::javascript", ":::ts"):
                mode = "drop"
                continue
            if s == ":::python":
                mode = "keep"
                continue
            if s == ":::" and mode is not None:
                mode = None
                continue
        if mode == "drop":
            # a fence opened inside a dropped block must also be tracked; handled above
            continue
        out.append(line)
    return out


def clean_mdx(raw: str) -> tuple[str, str]:
    """Return (title, cleaned_markdown)."""
    title, body = split_frontmatter(raw)
    body = COMMENT_RE.sub("", body)
    lines = _strip_language_blocks(body.splitlines())

    out: list[str] = []
    in_fence = False
    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line.strip() if line.strip().startswith(("```", "~~~")) else line)
            continue
        if in_fence:
            # very long single lines inside code are data dumps (vectors, raw outputs): truncate
            out.append(line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " ...")
            continue
        if IMPORT_RE.match(line.strip()) or line.strip().startswith("export const "):
            continue
        if re.match(r"^\s+#{1,6}\s", line):  # headings indented inside <Tabs>/<Accordion>
            line = line.lstrip()
        line = IMAGE_RE.sub("", line)
        line = SELF_CLOSING_JSX_RE.sub("", line)
        line = TITLED_TAG_RE.sub(lambda m: f"**{m.group(1)}**", line)
        line = OPEN_TAG_RE.sub("", line)
        line = API_REF_RE.sub(lambda m: m.group(1), line)
        line = LINK_RE.sub(lambda m: m.group(1), line)
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " ..."
        out.append(line.rstrip())

    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()
