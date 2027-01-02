"""Static site builder syncing ``docs/blog/`` posts and assets into ``project-page/``."""

from __future__ import annotations

import html
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOG_SRC = ROOT / "docs" / "blog"
SITE_DIR = ROOT / "project-page"
BLOG_OUT = SITE_DIR / "blog"
ASSETS_OUT = SITE_DIR / "assets" / "blog"

_TOPIC_META: list[tuple[str, str, str, str]] = [
    ("elr", "01 · Architecture & ELR", "Looped transformers, attention, MoE, and initialization.", "helion_elr_architecture.jpg"),
    ("data", "02 · Data & Tokenizer", "Permissive licensing, SuperBPE-64k, FIM, and rolling caches.", "helion_data_mix_5b_70b.jpg"),
    ("optim", "03 · Optimizers & Memory", "bf16, 8-bit AdamW/Muon, Kahan, FP8, and 12 GB VRAM tuning.", "helion_pretrain_pipeline.jpg"),
    ("train", "04 · Training & Cloud", "Progressive layer training, metrics, ablations, and cloud launchers.", "progressive_layer_training_diagram.jpg"),
]

_TOPIC_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("data", ("tokenizer", "bpe", "data", "fim", "rolling", "license", "corpus", "wsd")),
    ("optim", ("adamw", "muon", "kahan", "fp8", "12gb", "loss_weighting", "orthogonality", "fused", "cross_entropy")),
    ("train", ("progressive", "ablation", "race", "metric", "gcp", "section9", "colab", "resume", "guaranteed_k1", "phase_schedule")),
    ("elr", ("elr", "looped", "attention", "moe", "tied_embedding", "architecture", "gwl")),
]


@dataclass
class BlogPost:
    """Metadata and body for one markdown blog post."""

    slug: str
    title: str
    excerpt: str
    topic: str
    cover: str
    body_html: str


def _classify_topic(slug: str) -> str:
    low = slug.lower()
    for topic, keys in _TOPIC_KEYWORDS:
        if any(k in low for k in keys):
            return topic
    return "elr"


def _cover_for_topic(topic: str) -> str:
    for tid, _, _, img in _TOPIC_META:
        if tid == topic:
            return img
    return "helion_elr_architecture.jpg"


def _render_media(alt: str, raw_url: str) -> str:
    url = _rewrite_img(raw_url)
    if raw_url.lower().endswith(".mp4"):
        return (
            f'<video controls playsinline muted loop preload="metadata" aria-label="{alt}" '
            f'style="width:100%;border-radius:12px;border:1px solid #e2e8f0;background:#ffffff;display:block;margin:1.25rem 0">'
            f'<source src="{url}" type="video/mp4"></video>'
        )
    return f'<img src="{url}" alt="{alt}" loading="lazy">'


def _inline_md(text: str) -> str:
    esc = html.escape(text)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
    esc = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: _render_media(m.group(1), m.group(2)),
        esc,
    )
    esc = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f'<a href="{_rewrite_link(m.group(2))}">{m.group(1)}</a>',
        esc,
    )
    return esc


def _rewrite_img(url: str) -> str:
    if url.startswith("assets/"):
        return f"../../assets/blog/{url.removeprefix('assets/')}"
    return url


def _rewrite_link(url: str) -> str:
    if url.endswith(".md") and not url.startswith(("http://", "https://")):
        return f"../{url.removesuffix('.md')}/"
    return url


def _slugify_heading(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _md_to_html(md: str) -> tuple[str, str, str, list[tuple[str, str]], bool]:
    """Convert markdown into ``(title, excerpt, body_html, toc, has_mermaid)``."""
    lines = md.splitlines()
    title, excerpt = "Helion Blog Post", ""
    out: list[str] = []
    toc: list[tuple[str, str]] = []
    has_mermaid = False
    in_code, code_lang, code_buf = False, "", []
    in_list: str | None = None
    in_table = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append(f"</{in_list}>")
            in_list = None

    def close_table() -> None:
        nonlocal in_table
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    for line in lines:
        if line.strip().startswith("```"):
            close_list()
            close_table()
            if in_code:
                raw_code = chr(10).join(code_buf)
                if code_lang == "mermaid":
                    has_mermaid = True
                    out.append(f'<div class="mermaid">{html.escape(raw_code)}</div>')
                else:
                    out.append(f"<pre><code>{html.escape(raw_code)}</code></pre>")
                code_buf, code_lang, in_code = [], "", False
            else:
                code_lang = line.strip()[3:].strip().lower()
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue
        stripped = line.strip()
        if not stripped:
            close_list()
            close_table()
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            close_list()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            if not in_table:
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline_md(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in cells) + "</tr>")
            continue
        close_table()
        if stripped.startswith("# "):
            close_list()
            title = stripped[2:].strip()
            continue
        if stripped.startswith("### "):
            close_list()
            out.append(f"<h3>{_inline_md(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            close_list()
            heading_text = stripped[3:].strip()
            anchor = _slugify_heading(heading_text)
            toc.append((anchor, heading_text))
            out.append(f'<h2 id="{anchor}">{_inline_md(heading_text)}</h2>')
        elif stripped == "---":
            close_list()
            out.append("<hr>")
        elif stripped.startswith("> "):
            close_list()
            out.append(f"<blockquote><p>{_inline_md(stripped[2:])}</p></blockquote>")
        elif re.match(r"^[-*] ", stripped):
            if in_list != "ul":
                close_list()
                out.append("<ul>")
                in_list = "ul"
            out.append(f"<li>{_inline_md(stripped[2:])}</li>")
        elif re.match(r"^\d+\. ", stripped):
            if in_list != "ol":
                close_list()
                out.append("<ol>")
                in_list = "ol"
            item_text = re.sub(r"^\d+\. ", "", stripped)
            out.append(f"<li>{_inline_md(item_text)}</li>")
        else:
            close_list()
            if not excerpt and not stripped.startswith("!["):
                excerpt = re.sub(r"[`*_\[\]()]", "", stripped)[:180]
            out.append(f"<p>{_inline_md(stripped)}</p>")
    close_list()
    close_table()
    if in_code:
        out.append(f"<pre><code>{html.escape(chr(10).join(code_buf))}</code></pre>")
    return title, excerpt, "\n".join(out), toc, has_mermaid


def _render_post(
    post: BlogPost,
    prev_p: BlogPost | None,
    next_p: BlogPost | None,
    toc: list[tuple[str, str]],
    has_mermaid: bool,
) -> str:
    prev_html = f'<a href="../{prev_p.slug}/">← {html.escape(prev_p.title[:48])}</a>' if prev_p else "<span></span>"
    next_html = f'<a href="../{next_p.slug}/">{html.escape(next_p.title[:48])} →</a>' if next_p else "<span></span>"
    toc_html = ""
    if len(toc) >= 2:
        items = "".join(
            f'<li><a href="#{a}">{html.escape(re.sub(r"[`*_]", "", h))}</a></li>'
            for a, h in toc
        )
        toc_html = f'<nav class="toc" aria-label="On this page"><strong>On this page</strong><ol>{items}</ol></nav>'
    mermaid_script = (
        '\n  <script type="module">'
        'import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";'
        'mermaid.initialize({startOnLoad:true,theme:"neutral"});'
        '</script>'
        if has_mermaid
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(post.title)} · Helion Blog</title>
  <link rel="icon" href="../../assets/favicon.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&family=Geist:wght@400..700&family=Instrument+Serif:ital@1&display=swap">
  <link rel="stylesheet" href="../../style.css">
  <link rel="stylesheet" href="../blog.css">
</head>
<body>
  <header class="report-top">
    <a href="../">← Helion Blog</a>
    <nav aria-label="Links">
      <a href="../../">Project Page</a>
      <a href="https://github.com/basaanithanaveenkumar/Helion/blob/main/docs/blog/{post.slug}.md">Markdown</a>
      <a href="https://github.com/basaanithanaveenkumar/Helion">GitHub</a>
    </nav>
  </header>
  <div class="cover">
    <p class="kicker">Helion Engineering Blog · {post.topic.upper()}</p>
    <h1>{html.escape(post.title)}</h1>
  </div>
  <main class="layout">
    <article class="article">
      <img src="../../assets/blog/{post.cover}" alt="{html.escape(post.title)}" loading="eager">
      {toc_html}
      {post.body_html}
      <nav class="post-nav" aria-label="Post navigation">{prev_html}{next_html}</nav>
    </article>
  </main>{mermaid_script}
</body>
</html>
"""


def _render_index(posts: list[BlogPost]) -> str:
    chips = [f'<button type="button" class="chip" data-topic="all" aria-pressed="true">All posts ({len(posts)})</button>']
    sections: list[str] = []
    for tid, heading, desc, _ in _TOPIC_META:
        group = [p for p in posts if p.topic == tid]
        if not group:
            continue
        chips.append(f'<button type="button" class="chip" data-topic="{tid}" aria-pressed="false">{html.escape(heading)}</button>')
        cards = "\n".join(
            f'<a class="post" href="./{p.slug}/">'
            f'<img src="../assets/blog/{p.cover}" alt="{html.escape(p.title)}" loading="lazy">'
            f'<div class="body"><small>{html.escape(tid)}</small><b>{html.escape(p.title)}</b>'
            f'<span>{html.escape(p.excerpt)}</span></div></a>'
            for p in group
        )
        sections.append(
            f'<section class="topic" data-topic="{tid}">'
            f'<div class="topic-head"><div><h2>{html.escape(heading)}</h2><p>{html.escape(desc)}</p></div></div>'
            f'<div class="posts">{cards}</div></section>'
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Blog · Helion</title>
  <link rel="icon" href="../assets/favicon.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&family=Geist:wght@400..700&family=Instrument+Serif:ital@1&display=swap">
  <link rel="stylesheet" href="../style.css">
  <link rel="stylesheet" href="./blog.css">
</head>
<body>
  <header class="report-top">
    <a href="../">← Helion</a>
    <nav aria-label="Links">
      <a href="../#architecture">Architecture</a>
      <a href="../#data-mix">Data Mix</a>
      <a href="https://github.com/basaanithanaveenkumar/Helion">GitHub</a>
    </nav>
  </header>
  <div class="cover">
    <div class="blog-hero">
      <img class="blog-mark" src="../assets/favicon.svg" alt="Helion mark" width="52" height="52">
      <div>
        <p class="kicker">Engineering Blog · {len(posts)} Posts</p>
        <h1>How <em>Helion</em> works, stage by stage</h1>
      </div>
    </div>
    <p class="dek">Plain-language notes synced directly from <code>docs/blog/</code>, with Nano Banana diagrams, real RTX 3060 measurements, and honest tradeoffs.</p>
  </div>
  <main class="layout">
    <div class="topic-bar" role="group" aria-label="Filter by topic">{"".join(chips)}</div>
    <a class="spotlight" href="./progressive_layer_training/">
      <img src="../assets/blog/progressive_layer_training_diagram.jpg" alt="Progressive layer-by-layer training diagram" loading="lazy">
      <div>
        <span class="tag">Featured · Measured Ablation</span>
        <h2>Progressive Layer-by-Layer Training in Helion</h2>
        <p>Bottom-up atomic whole-block freezing with sparse upper-block sampling — 15.0% faster and 472 MB lower peak VRAM over 300 steps on RTX 3060.</p>
        <span class="cta">Read the post →</span>
      </div>
    </a>
    {"".join(sections)}
  </main>
  <script>
    const chips = document.querySelectorAll('.chip');
    const topics = document.querySelectorAll('.topic');
    chips.forEach((btn) => btn.addEventListener('click', () => {{
      const target = btn.dataset.topic;
      chips.forEach((c) => c.setAttribute('aria-pressed', String(c === btn)));
      topics.forEach((s) => {{ s.hidden = target !== 'all' && s.dataset.topic !== target; }});
    }}));
  </script>
</body>
</html>
"""


def build() -> int:
    """Copy ``docs/blog/assets/`` and render every markdown post into ``project-page/blog/``."""
    ASSETS_OUT.mkdir(parents=True, exist_ok=True)
    src_assets = BLOG_SRC / "assets"
    if src_assets.is_dir():
        src_names = {asset.name for asset in src_assets.iterdir() if asset.is_file()}
        for existing in ASSETS_OUT.iterdir():
            if existing.is_file() and existing.name not in src_names:
                existing.unlink()
        for asset in src_assets.iterdir():
            if asset.is_file():
                shutil.copy2(asset, ASSETS_OUT / asset.name)
    posts: list[BlogPost] = []
    extras: list[tuple[list[tuple[str, str]], bool]] = []
    for md_path in sorted(BLOG_SRC.glob("*.md")):
        if md_path.name == "index.md":
            continue
        title, excerpt, body_html, toc, has_mermaid = _md_to_html(
            md_path.read_text(encoding="utf-8")
        )
        topic = _classify_topic(md_path.stem)
        posts.append(BlogPost(md_path.stem, title, excerpt, topic, _cover_for_topic(topic), body_html))
        extras.append((toc, has_mermaid))
    for i, post in enumerate(posts):
        post_dir = BLOG_OUT / post.slug
        post_dir.mkdir(parents=True, exist_ok=True)
        prev_p = posts[i - 1] if i > 0 else None
        next_p = posts[i + 1] if i + 1 < len(posts) else None
        toc, has_mermaid = extras[i]
        (post_dir / "index.html").write_text(
            _render_post(post, prev_p, next_p, toc, has_mermaid), encoding="utf-8"
        )
    (BLOG_OUT / "index.html").write_text(_render_index(posts), encoding="utf-8")
    print(f"Built {len(posts)} blog posts into {BLOG_OUT}")
    return len(posts)


if __name__ == "__main__":
    build()
