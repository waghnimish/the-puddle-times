# The Puddle Times 🌊

> Climate & environment news — distilled into punchy 120-second short-form videos for Instagram Reels, YouTube Shorts, and TikTok.

---

## Editorial Stance

**The Puddle Times is unapologetically anti-capitalist and collectivist.**

We believe capitalism — its extractive logic, endless growth imperative, and externalisation of ecological costs — is a root cause of the climate crisis. Our editorial choices reflect this. We prioritise stories about:

- **Systemic critique** — corporate accountability, fossil fuel lobbying, greenwashing, the failures of market-led climate policy
- **Collective action** — community-led solutions, cooperative movements, indigenous land stewardship, labour and climate justice intersections
- **Policy and structural change** — we prefer systemic solutions over individual consumer behaviour
- **The Global South and frontline communities** — those who contributed least to the crisis and suffer most

We deliberately deprioritise stories that frame climate change as a problem solved by individual consumer choices, or that centre corporate "green" solutions without critique.

---

## Channel Format

| Video | Format | Structure |
|-------|--------|-----------|
| **Daily Digest** | 120s | Hook → 5 stories × 20s → Climate Stat → Outro |
| **Thematic Deep-Dive** | 120s | Mon–Sun intersectional theme calendar |

---

## Pipeline Architecture (5 Stages + 3 Human Gates)

```
Stage 1: Ingest & Score         ← You are here
   ↓
Gate 1: Human Story Selection   (approve top 5)
   ↓
Stage 2: Deep Research & Script
   ↓
Gate 2: Human Script Review     (edit / approve)
   ↓
Stage 3: Audio/Video Generation (TTS + Remotion/FFmpeg)
   ↓
Gate 3: Human Final Cut         (watch preview → publish)
   ↓
Stage 4: Auto-Publish           (Instagram, YouTube Shorts, TikTok)
```

---

## Stage 1 — Ingest & Score

### Setup

```bash
# 1. Clone the repo and enter it
cd the-puddle-times

# 2. Install dependencies (uv handles the venv automatically)
uv sync

# 3. Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
# Get one free at: https://aistudio.google.com/apikey
```

### Run

```bash
# Run once — scrape, score, output candidates.json
uv run python ingest.py

# Run on a daily schedule (set time in .env via INGEST_SCHEDULE_TIME)
uv run python ingest.py --schedule

# Gate 1 — review the leaderboard and approve/reject stories
uv run python gate1.py
```

### Output

Produces `candidates.json` — a ranked leaderboard of the top-N climate stories, e.g.:

```json
{
  "generated_at": "2026-08-15T07:00:00Z",
  "total_scraped": 47,
  "top_n": 10,
  "candidates": [
    {
      "title": "Arctic sea ice hits record summer low",
      "score": 87,
      "score_breakdown": {
        "scale_reach": 23,
        "scientific_urgency": 24,
        "actionability": 16,
        "human_impact": 12,
        "source_authority": 12
      },
      "one_line_pitch": "Arctic ice disappears faster than scientists predicted.",
      "source_name": "Carbon Brief",
      "url": "https://..."
    }
  ]
}
```

---

## Scoring Formula (100 pts)

| Dimension | Max | Description |
|-----------|-----|-------------|
| Scale / Reach (SG) | 25 | Global > regional > local impact |
| Scientific Urgency & Severity (SU) | 25 | How severe and time-sensitive |
| Actionability & Solutions (SS) | 20 | Solutions > pure doom |
| Human & Ecological Impact (SC) | 15 | Direct suffering / biodiversity |
| Source Authority (SA) | 15 | Peer-reviewed / primary source |

---

## RSS Sources

Carbon Brief · Inside Climate News · Yale E360 · Mongabay · Climate Central ·  
NASA Earth · NOAA · The Guardian Environment · BBC Science · Reuters Environment ·  
AP Climate · Bloomberg Green · DeSmog · Nature Climate Change · Science Magazine

---

## Tech Stack

| Layer | Tool |
|-------|------|
| RSS Parsing | feedparser |
| Article Extraction | trafilatura |
| Deduplication | thefuzz |
| Scoring LLM | Gemini 1.5 Flash |
| Scheduling | schedule |
| Video (Stage 3) | Remotion / FFmpeg *(coming soon)* |
| Publishing (Stage 4) | Instagram / YouTube / TikTok APIs *(coming soon)* |
