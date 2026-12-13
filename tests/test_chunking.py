from ingest.chunking import chunk_markdown, split_sections
from ingest.clean import clean_mdx


def words(n: int, w: str = "lorem") -> str:
    return " ".join([w] * n)


def wc(text: str) -> int:  # 1 token per whitespace word keeps tests independent of tiktoken
    return len(text.split())


def test_sections_track_heading_path_and_ignore_hashes_in_code():
    md = "intro\n\n## Setup\nfoo\n### Install\n```bash\n# not a heading\npip install x\n```\n## Use\nbar"
    secs = split_sections(md, "Guide")
    paths = [" > ".join(s.path) for s in secs]
    assert paths == ["Guide", "Guide > Setup", "Guide > Setup > Install", "Guide > Use"]
    assert "# not a heading" in secs[2].text


def test_small_sections_are_packed_and_respect_max():
    md = "\n\n".join(f"## S{i}\n{words(50)}" for i in range(10))
    chunks = chunk_markdown(md, "T", min_tokens=120, max_tokens=200, overlap_tokens=10, tok=wc)
    assert all(c.n_tokens <= 200 for c in chunks)
    assert len(chunks) < 10  # neighbours were merged
    assert chunks[0].headings[:2] == ["S0", "S1"]
    assert chunks[0].section_path == "T > S0"


def test_oversized_section_is_split_with_overlap():
    paras = "\n\n".join(f"p{i} " + words(40) for i in range(10))
    md = f"## Big\n{paras}"
    chunks = chunk_markdown(md, "T", min_tokens=50, max_tokens=120, overlap_tokens=45, tok=wc)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 120 for c in chunks)
    assert all(c.section_path == "T > Big" for c in chunks)
    # the last paragraph of chunk i is repeated at the start of chunk i+1
    last_para = chunks[0].text.split("\n\n")[-1]
    assert chunks[1].text.startswith(last_para)


def test_code_fence_not_split_on_blank_lines():
    code = "```python\n" + "\n\n".join(f"x{i} = {i}" for i in range(5)) + "\n```"
    chunks = chunk_markdown(f"## Code\n{code}", "T", tok=wc)
    assert len(chunks) == 1 and chunks[0].text.count("```") == 2


def test_clean_mdx_drops_js_keeps_python_and_strips_jsx():
    raw = """---
title: Interrupts
---
import Foo from '/snippets/foo.mdx';

Intro with @[`interrupt`] and a [link](/oss/x).

:::python
Python only text
:::
:::js
JS only text
:::

<Tip>
Helpful tip
</Tip>
<FooSnippet />
"""
    title, text = clean_mdx(raw)
    assert title == "Interrupts"
    assert "Python only text" in text and "JS only text" not in text
    assert "import Foo" not in text and "<FooSnippet" not in text and "<Tip>" not in text
    assert "Helpful tip" in text
    assert "`interrupt`" in text and "link" in text and "](/oss/x)" not in text
