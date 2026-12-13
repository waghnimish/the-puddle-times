# The Puddle Times 🌊

> Human-curated, fact-checked daily climate, ecology & frontline news — distilled into 120-second vertical digests for YouTube Shorts, Instagram Reels, and Facebook Reels.

---

## Editorial Stance

**The Puddle Times is unapologetically anti-capitalist and collectivist.**

We believe capitalism — its extractive logic, endless growth imperative, and externalisation of ecological costs — is a root cause of the climate crisis. Our editorial choices reflect this. We prioritise stories about:

- **Frontline & Global South communities** — Indigenous land defence, climate displacement, and working-class environmental health impacts
- **Earth science & tipping points** — peer-reviewed climate systems research, cryosphere/ocean shifts, and biodiversity collapse
- **Power, extraction & accountability** — landmark climate litigation, fossil fuel lobbying, corporate greenwashing, and extractive finance
- **Systemic & collective shifts** — worker/community organizing, binding policy precedents, and scalable public-good breakthroughs

We deliberately deprioritise stories that reduce climate action to individual consumer lifestyle choices or uncritical corporate ESG announcements.

---

## Daily Digest Structure (`<= 120s`, 9:16 `E1-C` Print Design System)

| Segment | Duration | Details |
|---------|----------|---------|
| **Start Banner (`2A`)** | ~4.8s | Animated Escher puddle woodcut ripples + IST date stamp + dotara/Nika intro *(optional skip via `--cold-open`)* |
| **5 News Stories** | 5 × ~18s | Locked `984×920` editorial frame, 3-beat visual cuts, Ken Burns motion, `-16 LUFS` normalized VO, character-timed captions |
| **4 Switchovers (`3A`)** | 4 × 0.56s | Puddle ripple pulse + jaltarang chime strictly between stories |
| **Closing Climate Vitals (`4B`)** | ~9.2s | Key global climate stat + live daily NOAA/NSIDC planetary telemetry (`CO2`, `Arctic Sea Ice`, `Sea Level`, `Ocean Temp`) |

---

## Pipeline Architecture (4 Automated Stages + 3 Human Editorial Gates)

```text
Stage 1: Offline Ingest, Dedup & Score (0 LLM tokens)
  ├─ Multi-beat RSS & HTML scraping (~45 global & Global South outlets + ReliefWeb/GNews)
  ├─ Two-layer event clustering (RapidFuzz lexical + all-MiniLM-L6-v2 cosine similarity)
  └─ Gated 4-Pillar scorer + LinUCB Contextual Bandit + prototype memory
   ↓
Gate 1: Human Story Selection (CLI `gate1.py` or Telegram Bot `telegram_gate.py --gate 1`)
  └─ Editor picks 5 stories (`y`), skips (`n`), or flags noise (`x`) → trains LinUCB bandit
   ↓
Stage 2: Grounded Research, Script & CLIP Visual Ranking (`research_script.py`)
  ├─ 1 Gemini Flash-Lite call with Google Search Grounding + Gate 2 rewrite few-shot memory
  ├─ Live NOAA Mauna Loa CO2, NSIDC Sea Ice, NOAA STAR Sea Level & NCEI Ocean Temp (0 tokens)
  └─ 3-beat visual enrichment (`<figure>`/`<article>` photos + Pixabay MP4 / Wikimedia Commons pixel-ranked locally via `clip-ViT-B-32`)
   ↓
Gate 2: Human Script Review (`script.md` locally or via Telegram `ok` / `edit N:` / `regen`)
   ↓
Stage 3: Audio Synthesis & Vertical Video Assembly (`generate_audio.py` + `build_video.py`)
  ├─ Nika voice synthesis (`gemini-3.8-flash-tts`) with 3-RPM pacing, backoff retries & SHA-256 WAV resume cache
  └─ Pillow + FFmpeg `E1-C` compositor (`1080×1920` @ 25fps, `-16 LUFS` loudness, `--cold-open` support)
   ↓
Gate 3: Human Final Cut (Telegram MP4 preview → `publish` / `unlisted` / `private` / `q`)
   ↓
Stage 4: Multi-Platform Auto-Publish (`publish.py` + `r2_sync.py`)
  └─ YouTube Shorts API v3 + Instagram Reels + native Facebook Reels (`/video_reels`), per-platform receipt checkpointing, first-comment bibliography & 7-day `seen_urls.json` retirement
```

---

## Quickstart (Local CLI)

```bash
# 1. Install dependencies with uv (Python >= 3.14)
uv sync

# 2. Configure environment
cp .env.example .env
# Fill in GEMINI_API_KEY (plus optional PIXABAY_API_KEY, R2_*, META_ACCESS_TOKEN, TELEGRAM_*)

# 3. Build permanent cached branding stems once (intro/outro audio + puddle ripple frames)
uv run python build_branding.py

# 4. Run daily pipeline stages locally
uv run python ingest.py                         # Stage 1 -> candidates.json
uv run python gate1.py                          # Gate 1  -> shortlist.json + feedback.json
uv run python research_script.py                # Stage 2 -> script.md + script_meta.json
# (Review/edit script.md for Gate 2)
uv run python generate_audio.py                 # Stage 3a -> assets/audio/story_01..05.wav
uv run python build_video.py                    # Stage 3b -> output/daily_digest.mp4 (pass --cold-open to skip intro)
uv run python publish.py --dry-run              # Stage 4 preview
uv run python publish.py --target all --privacy public
```

---

## Automated Cloud Ops (GitHub Actions + Cloudflare + Telegram)

- **Daily Schedule:** Cloudflare Cron Trigger (`cloudflare/wrangler.toml`) dispatches `.github/workflows/daily_digest.yml` daily at **5:47 PM IST (`17 12 * * *` UTC)**. GitHub Actions runs the pipeline with cached `uv` wheels and HuggingFace (`MiniLM` + `CLIP`) weights.
- **Interactive Telegram Gates & Slash Commands:** `cloudflare/telegram_worker.js` dispatches workflow runs from `/run`, `/stage1..4`, `/gate1..3`, `/rerender`, or `/publish`.
- **Zero-Egress State & Checkpoints:** `r2_sync.py` persists `feedback.json`, `script_feedback.json`, `seen_urls.json`, and interrupted draft checkpoints (`script.md`, `story_*.wav`, `.sha256` sidecars, `publish_receipt.json`) in Cloudflare R2.

---

## Tech Stack

| Layer | Tooling |
|-------|---------|
| **Feeds & Extraction** | `feedparser`, `trafilatura`, `requests`, `PyYAML` (`feeds.yaml`) |
| **Offline Dedup & Scoring** | `rapidfuzz`, `sentence-transformers` (`all-MiniLM-L6-v2`), `numpy` (`LinUCB` bandit) |
| **Multimodal B-Roll Ranking** | `sentence-transformers` (`clip-ViT-B-32`) over Pixabay Video & Wikimedia Commons thumbnails |
| **Research & TTS** | `google-genai` (`gemini-flash-lite-latest` w/ Search Grounding + `gemini-3.8-flash-tts` `Nika`) |
| **Design & Video Rendering** | `Pillow` (`design_system.py` E1-C compositor) + `FFmpeg` (`loudnorm`, Ken Burns, sidechain ducking) |
| **Publishing & Cloud State** | YouTube Data API v3, Meta Graph API v21.0 (IG Reels + FB `/video_reels`), `boto3` (Cloudflare R2), Cloudflare Workers, Telegram Bot API |
