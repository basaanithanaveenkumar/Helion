---
name: helion-visual-media
description: White & Crimson editorial visual standard for all Helion showcase videos, looping bar GIFs, static comparison bar charts, and HALE-WAM-style architectural schematics.
---

# Helion Visual Media Skill (White & Crimson Standard)

Use this skill whenever creating or updating **any** visual artifact in Helion (`docs/blog/assets/`, `notebooks/assets/`, `project-page/`): showcase videos, looping bar-comparison GIFs, static comparison bar charts, convergence/metric plots, or architectural/pipeline diagrams.

## 1. Canonical Color Palette & Typography

Every visual shares one unified, print-grade editorial palette:

| Token | Hex | RGB | Usage |
| --- | --- | --- | --- |
| `BG` | `#FFFFFF` | `(255, 255, 255)` | Pure white canvas |
| `CARD` | `#F8F9FB` | `(248, 249, 251)` | Neutral card / container fill |
| `CARD_RED` | `#FEF2F2` | `(254, 242, 242)` | Active / improved / core highlight card fill |
| `CARD_SLATE` | `#F1F5F9` | `(241, 245, 249)` | Frozen / baseline / track background |
| `INK` | `#0F172A` | `(15, 23, 42)` | Titles, primary numbers, strong borders |
| `SLATE` | `#475569` | `(71, 85, 105)` | Subtitles, body copy |
| `MUTED` | `#64748B` | `(100, 116, 139)` | Baseline bars, notes, secondary ticks |
| `HAIRLINE` | `#E2E8F0` | `(226, 232, 240)` | Dividers, gridlines, subtle outlines |
| `BORDER` | `#CBD5E1` | `(203, 213, 225)` | Neutral card borders |
| `BORDER_RED` | `#FCA5A5` | `(252, 165, 165)` | Soft crimson card borders / inactive slots |
| `RED` | `#DC2626` | `(220, 38, 38)` | Primary accent, improved bars, deltas, arrows |
| `RED_DARK` | `#B91C1C` | `(185, 28, 28)` | Callout labels, curve endpoints |

**Typography (installed system fonts):**
- Display & UI: `/usr/share/fonts/truetype/lato/Lato-{Light,Regular,Semibold,Bold}.ttf`
- Numbers, shapes, deltas & tags: `/usr/share/fonts/truetype/noto/NotoSansMono-{Regular,Bold}.ttf`
- Persistent top-right mark on all content slides, diagrams, charts, and GIFs: crimson dot + `HELION` (`#0F172A`) + `7B` or model tag (`#DC2626`).

**Hard bans:** No dark-mode backgrounds, no rainbow palettes, no vertical-bar before/after comparison charts, no audio/music in showcase videos, and no garbled AI-generated text inside architectural diagrams.

## 2. Format Specifications

### A. Architectural & Pipeline Schematics (`1920×1080`, 2× supersampled)
Model every architecture/pipeline diagram on the **structured left-to-right column-flow schematic** layout:
1. Solid 4px `#DC2626` top rule, crisp centered title + subtitle (or left-aligned header with `● HELION` mark).
2. Clear uppercase column headers (e.g., `INPUTS → BACKBONE → HEADS / STAGES → OUTPUTS / SUPERVISION`).
3. Rounded container cards (`radius=14..18`) rendered at 2× (`3840×2160`) and downsampled with `Image.Resampling.LANCZOS` for crisp edges.
4. Nested pill badges showing exact layer counts, tensor shapes, parameter deltas, or memory savings.
5. Orthogonal routed arrows (`#0F172A` data flow, `#DC2626` active/improved/gradient/loop paths, `#64748B` dashed offline/frozen/reference paths) with clean triangular arrowheads.
6. One-line monospace/slate footer summarizing the recipe or honest scope boundary.

### B. Static Comparison Bar Images (`1920×1080`)
- Paired **horizontal** bars only: baseline `#64748B` (top) vs. Helion improved `#DC2626` (bottom) inside `#F1F5F9` tracks.
- Right-aligned monospace values and `#DC2626` deltas (`+40.3%`, `−14.2 GiB`, `4.0× smaller`).
- Bottom `#F8F9FB` summary strip with 3–4 key numbers.

### C. Looping Animated Bar-Comparison GIFs (`1280×720 @ 30fps`)
- Duration: `~6.5s` loop (`~1.8s` bar reveal, live step/race animation finishing around `4.2s`, `~2.3s` clean final hold).
- **Mandatory Frame-0 rule:** header, eyebrow, title, legend, and top-right `● HELION` mark **MUST be 100% opaque at `t = 0.0s` (frame 0)** so thumbnails and loop restarts never appear blank.
- Encoding: two-pass `ffmpeg`:
  1. `palettegen=stats_mode=diff:max_colors=128`
  2. `paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle -loop 0`
- Keep GIFs crisp and web-friendly (`< 2.5 MB` typical).

### D. Showcase Videos (`1920×1080 @ 60fps`, silent `-an`)
- Codec: `libx264`, `-pix_fmt yuv420p`, `-crf 16`, `-preset medium`, `-movflags +faststart`, **strictly silent (`-an`)**.
- Total duration: `30.0s` (`1800` frames).
- **Strict pacing:**
  - `0.0s – 2.0s` (**strictly capped at 2.0s**): kinetic animated intro (expanding crimson rule, pulsing dot/ring accent, staggered character slide-in reveal for title, elastic pop-in for tag, underline wipe settling into hairline).
  - `2.0s – 28.0s` (**≥85% runtime on measurable impact**):
    - Scene 2 (`~9.5s`): paired horizontal bars (`#64748B` vs `#DC2626`) + live single-step/metric race.
    - Scene 3 (`~8.0s`): clean animated architecture/flow schematic showing how it works.
    - Scene 4 (`~8.5s`): real 2× supersampled curve or scaling comparison + 4 clean typographic readouts.
  - `28.0s – 30.0s` (**tight 2.0s closing card**): bold brand mark, one-line summary, repo URL + license.

## 3. Syncing to the Project Page

After creating or updating assets in `docs/blog/assets/`:
1. Embed MP4s (`![caption](assets/<name>.mp4)`), GIFs (`![caption](assets/<name>_bars.gif)`), and static images in the matching `docs/blog/*.md` post.
2. Add or update interactive tabs in `project-page/index.html` if showcasing a headline impact.
3. Run `.venv/bin/python scripts/build_project_page.py` — it automatically copies assets, prunes stale files from `project-page/assets/blog/`, and renders `.mp4` links as responsive HTML5 `<video controls playsinline muted loop preload="metadata">` tags.
4. Always run visual QA (`read_file` on extracted PNG frames, including **frame 0 of every GIF** and **mid-intro + impact frames of every MP4**) and `ffprobe` verification before reporting completion.
