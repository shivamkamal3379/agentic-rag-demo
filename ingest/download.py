"""Download the corpus: LangChain/LangGraph OSS docs (MIT) from github.com/langchain-ai/docs.

Pinned to a commit so the golden eval set stays valid. Only Markdown/MDX pages under the
selected folders are fetched; nothing large is committed to this repo.

    python -m ingest.download            # -> data/raw/<doc_id>.mdx + data/raw/manifest.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from core.config import get_settings
from core.log import get_logger

REPO = "langchain-ai/docs"
COMMIT = "efc95a2355a3cac0f57678f7af83411e9584a1e4"  # main @ 2026-12-12
SITE = "https://docs.langchain.com"

INCLUDE_PREFIXES = (
    "src/oss/langgraph/",
    "src/oss/langchain/",
    "src/oss/concepts/",
    "src/oss/deepagents/",
    "src/oss/python/migrate/",
    "src/oss/python/releases/",
    "src/oss/python/integrations/vectorstores/",
    "src/oss/python/integrations/retrievers/",
    "src/oss/python/integrations/embeddings/",
    "src/oss/python/integrations/middleware/",
    "src/oss/python/integrations/splitters/",
    "src/oss/python/integrations/stores/",
    "src/oss/python/integrations/document_transformers/",
)
TOP_LEVEL = ("src/oss/common-errors.mdx", "src/oss/release-policy.mdx", "src/oss/versioning.mdx")
EXCLUDE_SUBSTRINGS = ("changelog-js", "/javascript/")

log = get_logger("ingest.download")


def doc_id_for(path: str) -> str:
    rel = path.removeprefix("src/oss/")
    return rel.rsplit(".", 1)[0]


def url_for(path: str) -> str:
    # docs.langchain.com serves src/oss/<x>.mdx at /oss/python/<x> for language-neutral pages
    rel = doc_id_for(path)
    if rel.startswith("python/"):
        return f"{SITE}/oss/{rel}"
    return f"{SITE}/oss/python/{rel}"


def list_files(client: httpx.Client) -> list[str]:
    r = client.get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1")
    r.raise_for_status()
    paths = []
    for item in r.json()["tree"]:
        p = item["path"]
        if item["type"] != "blob" or not p.endswith((".md", ".mdx")):
            continue
        if not (p.startswith(INCLUDE_PREFIXES) or p in TOP_LEVEL):
            continue
        if any(x in p for x in EXCLUDE_SUBSTRINGS):
            continue
        paths.append(p)
    return sorted(paths)


def download(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        paths = list_files(client)
        log.info("corpus.listing", files=len(paths), commit=COMMIT[:8])

        def fetch(path: str) -> dict:
            raw = client.get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}")
            raw.raise_for_status()
            doc_id = doc_id_for(path)
            dest = out_dir / (doc_id.replace("/", "__") + ".mdx")
            dest.write_text(raw.text, encoding="utf-8")
            return {"doc_id": doc_id, "path": path, "url": url_for(path), "file": dest.name}

        with ThreadPoolExecutor(max_workers=8) as pool:
            manifest = list(pool.map(fetch, paths))
    (out_dir / "manifest.json").write_text(
        json.dumps({"repo": REPO, "commit": COMMIT, "docs": manifest}, indent=1), encoding="utf-8"
    )
    log.info("corpus.downloaded", files=len(manifest), dir=str(out_dir))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=get_settings().raw_dir)
    args = ap.parse_args()
    download(args.out)


if __name__ == "__main__":
    main()
