"""Turn the Kubernetes "Concepts" docs into clean Markdown files for upload.

    git clone --filter=blob:none --sparse https://github.com/kubernetes/website.git k8s-website
    git -C k8s-website checkout 91e8a7cbcdccfc9139b4fcd967b16710e3fb7f50
    git -C k8s-website sparse-checkout set content/en/docs/concepts
    python scripts/prepare_k8s_corpus.py k8s-website corpus/kubernetes

The docs are © The Kubernetes Authors, licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). This script removes Hugo
templating (shortcodes, front matter, comments) and site-relative links, keeps
headings, prose, tables and code, and names each file after its page path, e.g.
workloads-pods-pod-lifecycle.md. Pages with almost no text are skipped. The
output is not committed; the pinned commit makes it reproducible."""
from __future__ import annotations

import re
import sys
from pathlib import Path

PINNED_COMMIT = "91e8a7cbcdccfc9139b4fcd967b16710e3fb7f50"
MIN_CHARS = 400

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
TITLE = re.compile(r'^title:\s*["\']?(.*?)["\']?\s*$', re.M)
COMMENT = re.compile(r"<!--.*?-->", re.S)
TOOLTIP = re.compile(r'{{<\s*glossary_tooltip\s+[^>]*?text="([^"]*)"[^>]*>}}')
TOOLTIP_TERM = re.compile(r'{{<\s*glossary_tooltip\s+[^>]*?term_id="([^"]*)"[^>]*>}}')
GLOSSARY_DEF = re.compile(r"{{<\s*glossary_definition[^>]*>}}")
SHORTCODE = re.compile(r"{{[<%].*?[%>]}}", re.S)
MD_LINK = re.compile(r"\[([^\]]+)\]\((?!https?://)[^)]*\)")
HTML_TAG = re.compile(r"</?(?:br|div|span|p|em|strong|code|a|sup|sub|ul|li|ol)\b[^>]*>", re.I)
BLANKS = re.compile(r"\n{3,}")


def clean(text: str) -> tuple[str, str]:
    m = FRONT_MATTER.match(text)
    title = ""
    if m:
        t = TITLE.search(m.group(1))
        title = t.group(1).strip() if t else ""
        text = text[m.end():]
    text = COMMENT.sub("", text)
    text = TOOLTIP.sub(r"\1", text)
    text = TOOLTIP_TERM.sub(lambda mm: mm.group(1).replace("-", " "), text)
    text = GLOSSARY_DEF.sub("", text)
    text = SHORTCODE.sub("", text)      # notes, feature-state, tabs, code includes
    text = MD_LINK.sub(r"\1", text)     # site-relative links point nowhere outside the site
    text = HTML_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return title, BLANKS.sub("\n\n", text).strip()


def out_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "_index":
        parts = parts[:-1] or ["concepts"]
    return "-".join(parts) + ".md"


def main(checkout: str, out_dir: str) -> None:
    root = Path(checkout) / "content/en/docs/concepts"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written, skipped = 0, []
    for src in sorted(root.rglob("*.md")):
        rel = src.relative_to(root)
        title, body = clean(src.read_text(encoding="utf-8"))
        if len(body) < MIN_CHARS:
            skipped.append(str(rel))
            continue
        name = out_name(rel)
        if (out / name).exists() and written:
            raise SystemExit(f"two pages map to {name}")
        (out / name).write_text(f"# {title}\n\n{body}\n" if title else body + "\n", encoding="utf-8")
        written += 1
    (out / "NOTICE").write_text(   # no extension: the loader skips it
        "Kubernetes documentation, content/en/docs/concepts at kubernetes/website "
        f"commit {PINNED_COMMIT}.\n© The Kubernetes Authors. Licensed CC BY 4.0: "
        "https://creativecommons.org/licenses/by/4.0/\nChanges: Hugo templating, front matter, "
        "comments and site-relative links removed.\n", encoding="utf-8")
    print(f"wrote {written} pages to {out}; skipped {len(skipped)} short pages")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
