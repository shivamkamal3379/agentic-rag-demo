"""Structure-aware chunking.

1. Split a cleaned Markdown page into sections on headings (#..####), outside code fences,
   tracking the heading path ("Interrupts > Common patterns > Approve or reject").
2. Greedily pack consecutive sections into chunks of up to `max_tokens`, so tiny sections
   get context from their neighbours instead of becoming 20-token chunks.
3. A section that alone exceeds `max_tokens` is split on paragraph boundaries (code fences are
   kept whole when possible) with `overlap_tokens` of trailing context carried forward.

Each chunk keeps the heading path of its first section plus every heading it covers.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


@lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


@dataclass
class Section:
    path: list[str]
    text: str  # includes its own heading line


@dataclass
class RawChunk:
    section_path: str
    headings: list[str] = field(default_factory=list)
    text: str = ""
    n_tokens: int = 0


def split_sections(markdown: str, title: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    current_path = [title] if title else []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(path=list(current_path), text=body))
        buf.clear()

    for line in markdown.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            current_path = ([title] if title else []) + [h for _, h in stack]
        buf.append(line)
    flush()
    return sections


def _paragraphs(text: str) -> list[str]:
    """Split on blank lines, but never inside a code fence."""
    paras: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if buf:
                paras.append("\n".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        paras.append("\n".join(buf))
    return paras


def _hard_split(text: str, max_tokens: int, tok: Callable[[str], int]) -> list[str]:
    """Last resort for a single oversized paragraph (usually a long code block): split on lines."""
    pieces, buf, size = [], [], 0
    for line in text.splitlines():
        t = tok(line) + 1
        if buf and size + t > max_tokens:
            pieces.append("\n".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += t
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def _split_large(
    text: str, max_tokens: int, overlap_tokens: int, tok: Callable[[str], int]
) -> list[str]:
    units: list[str] = []
    for p in _paragraphs(text):
        units.extend(_hard_split(p, max_tokens, tok) if tok(p) > max_tokens else [p])

    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for u in units:
        ut = tok(u)
        if cur and cur_tokens + ut > max_tokens:
            pieces.append("\n\n".join(cur))
            # carry trailing paragraphs as overlap
            carry: list[str] = []
            carry_tokens = 0
            for prev in reversed(cur):
                pt = tok(prev)
                if carry_tokens + pt > overlap_tokens:
                    break
                carry.insert(0, prev)
                carry_tokens += pt
            cur, cur_tokens = carry, carry_tokens
        cur.append(u)
        cur_tokens += ut
    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


def chunk_markdown(
    markdown: str,
    title: str,
    min_tokens: int = 400,
    max_tokens: int = 800,
    overlap_tokens: int = 60,
    tok: Callable[[str], int] = count_tokens,
) -> list[RawChunk]:
    chunks: list[RawChunk] = []
    cur: RawChunk | None = None

    def close() -> None:
        nonlocal cur
        if cur and cur.text.strip():
            cur.n_tokens = tok(cur.text)
            chunks.append(cur)
        cur = None

    for sec in split_sections(markdown, title):
        path = " > ".join(sec.path)
        heading = sec.path[-1] if sec.path else title
        st = tok(sec.text)

        if st > max_tokens:
            close()
            for piece in _split_large(sec.text, max_tokens, overlap_tokens, tok):
                chunks.append(
                    RawChunk(section_path=path, headings=[heading], text=piece, n_tokens=tok(piece))
                )
            continue

        starts_top_level = len(sec.path) <= 2  # page intro or an H2 section
        if cur is not None and (
            cur.n_tokens + st > max_tokens
            # once a chunk is big enough, start a new one at the next H2 so chunks stay on-topic
            or (starts_top_level and cur.n_tokens >= min_tokens)
        ):
            close()
        if cur is None:
            cur = RawChunk(section_path=path, headings=[], text="", n_tokens=0)
        cur.text = f"{cur.text}\n\n{sec.text}".strip()
        cur.n_tokens += st
        cur.headings.append(heading)
    close()
    return chunks
