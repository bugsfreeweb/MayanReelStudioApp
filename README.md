# Mayan Reel Studio — App, Releases & Website

**An offline, GPU-first video studio for Windows.** Edit, caption, mix and export on your own machine —
Bengali first-class, nothing uploaded, MIT licensed.

[![Mayan Reel Studio — the hero of the site](assets/readme/hero.jpg)](https://bugsfreeweb.github.io/MayanReelStudioApp/)

**[▶ Open the site](https://bugsfreeweb.github.io/MayanReelStudioApp/)** ·
**[↓ Download the latest build](../../releases/latest)** ·
**[📖 The manual](https://bugsfreeweb.github.io/MayanReelStudioApp/docs/)** ·
**[🕘 Changelog](https://bugsfreeweb.github.io/MayanReelStudioApp/changelog/)** ·
**[Read the source](https://github.com/bugsfreeweb/MayanReelStudio)**

![A six-second tour of the site: the film leader, the editor panel, the feature reel, the living map and the Bengali title card](assets/readme/demo.gif)

## What it looks like

| The editor | বাংলা, set like a title card |
|---|---|
| [![The editor: a scrubbed multi-track timeline with a real render in the monitor](assets/readme/editor.jpg)](https://bugsfreeweb.github.io/MayanReelStudioApp/#editor) | [![Bengali subtitle text set live on a title card with a font picker](assets/readme/bangla.jpg)](https://bugsfreeweb.github.io/MayanReelStudioApp/#bangla) |

![The studio mapped as a living graph: every panel, pipeline stage and site file, shaded by what ships today](assets/readme/map.jpg)

![The closing seal: the gold emblem, floating inside counter-rotating rings with a masked gold sweep across the artwork](assets/readme/seal.jpg)

> These are real renders of the page, not mockups: a script scrolls the built site and captures it. The
> editor panel inside the page is drawn in HTML and captioned as a reconstruction — the picture inside it
> is a real export from the app.

This is the **public ship repo** for **Mayan Reel Studio**. It hosts three things:

| What | Where |
| --- | --- |
| **Product website** | `index.html` at the repo root — serve via GitHub Pages |
| **The manual** | `docs/index.html` — what the studio does, and the numbers it was measured at |
| **Changelog** | `changelog/index.html` — every build, read live from the release feed |
| **Release builds** (installer + portable) | the [Releases](../../releases) tab |
| **The app's update feed** | `latest*.yml` attached to each Release — `electron-updater` reads this repo |

> Source code lives in the private development repo
> **[`bugsfreeweb/MayanReelStudio`](https://github.com/bugsfreeweb/MayanReelStudio)**.
> This repo only holds the shipped site and the signed release artifacts, so app updates always
> resolve against finished builds — never against work in progress.

## Download

- **Installer:** `MayanReelStudio-<version>-x64.exe` (per-user, no admin prompt)
- **Portable:** `MayanReelStudio-<version>-portable.exe` (single file, shares the same app data)

Grab the latest from **[Releases](../../releases/latest)**. Windows 10/11 x64; 4 GB of RAM is the
minimum and 16 GB is comfortable for 4K.

## What is on the site

One page, no build step, no framework:

- **Film leader + letterbox intro**, skipped on a repeat visit, with `?intro=off`, and for reduced motion.
- **A scrubbed editor panel** — scroll the page and the cut scrubs with it.
- **A living graph** of every panel, pipeline stage and file in this repo, with commits pulled from the
  GitHub API at load.
- **A Bengali title-card playground** and 48 embedded font families.
- **A download card that asks the GitHub API** for the real version, date and file size instead of
  printing a version by hand.
- **“Measured, not claimed”** — the numbers come from the build's own check scripts, including the slow
  ones (a model fill costs ~11.8 s per frame on CPU), so nobody starts a render blind.

Assets: `assets/` holds the reels, cover and brand lockups; `assets/fonts/` self-hosts the ten type
subsets the page uses (476 KB), so the site makes **no third-party request** and renders offline.

## Why a separate repo

Publishing releases from the churning dev repo breaks the in-app "Check for updates". Keeping releases
here means the feed is stable and public while the source stays private during development.

## Website

A single self-contained `index.html` (no build step, no external CDNs, works offline). Enable **GitHub
Pages → Deploy from branch → `main` / root** to publish it.

---

MIT licensed · 2026 — Organise by: **Bugsfree Studio**. No watermark, no subscription, no telemetry.
