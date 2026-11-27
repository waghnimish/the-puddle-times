"""
research_script.py — The Puddle Times
Stage 2: Grounded Research, Key Climate Stat Selection & Script Synthesis

1. Reads shortlist.json (5 approved stories) and top broader candidates from candidates.json.
2. Uses Gemini with Google Search Grounding to cross-check facts, gather updates,
   synthesize 5 tight ~38-word voiceovers (~18s each), and select today's most
   significant Key Climate Stat (whether from the 5 digest stories or broader climate news).
3. Pulls live NOAA Mauna Loa daily CO2 readings (0 LLM tokens) and collects up to 3
   real article/corroboration images per story for multi-cut slideshows.
4. Outputs script.md (for Gate 2 human edit/review) and script_meta.json.

Usage:
    uv run python research_script.py
"""

import json
import logging
import os
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

from scraper import _extract_html_images, fetch_article_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SHORTLIST_FILE = Path("shortlist.json")
CANDIDATES_FILE = Path("candidates.json")
SCRIPT_FILE = Path("script.md")
META_FILE = Path("script_meta.json")
GEMINI_MODEL = "gemini-flash-lite-latest"

SYSTEM_PROMPT = textwrap.dedent("""
    You are the research editor & scriptwriter for "The Puddle Times" (a 120-second vertical climate news digest).

    TASK:
    Using the 5 approved stories below AND Google Search grounding to verify facts and check for recent updates:
    1. For each of the 5 stories, write:
       - `headline`: Crisp, factual headline (<= 11 words) for the on-screen card.
       - `vo_text`: Tight, punchy, objective journalistic narration (~36-42 words, 2-3 short sentences). Ground systemic critique in facts, policy, accountability, and real impacts—avoid slogans or preaching.
    2. Select `key_stat` — whichever single climate metric or data point is MOST SIGNIFICANT today globally (it does NOT need to come from the 5 digest stories; it may come from broader today's climate headlines or verified telemetry):
       - `number`: Short bold figure (e.g. "4x", "426.8 ppm", "+1.52 C", "30%", "$7B")
       - `description`: 1 crisp sentence explaining why it matters (<= 18 words)
       - `source`: Authoritative data/news source (e.g. "COPERNICUS", "NATURE CLIMATE CHANGE", "NOAA")

    Keep token usage minimal. Output ONLY a valid JSON object matching this exact schema:
    {
      "stories": [
        {
          "index": 1,
          "headline": "...",
          "vo_text": "..."
        }
      ],
      "key_stat": {
        "number": "...",
        "description": "...",
        "source": "..."
      }
    }
""").strip()


def fetch_live_mauna_loa_co2() -> str:
    """Fetch latest daily atmospheric CO2 reading (ppm) from NOAA GML (0 LLM tokens)."""
    url = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_daily_mlo.txt"
    try:
        resp = requests.get(url, timeout=6, headers={"User-Agent": "ThePuddleTimes/1.0"})
        resp.raise_for_status()
        for line in reversed(resp.text.splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 5:
                val = float(parts[4])
                if val > 300:
                    return f"{val:.1f}"
    except Exception as e:
        logger.warning(f"Could not fetch live NOAA CO2 (using fallback): {e}")
    return "426.8"


def build_research_prompt(stories: list[dict], broader_headlines: list[str]) -> str:
    blocks = ["APPROVED 5 STORIES:\n"]
    for i, story in enumerate(stories, 1):
        content = (story.get("content") or story.get("summary") or "")[:1400]
        blocks.append(textwrap.dedent(f"""
            [Story {i}]
            Title: {story['title']}
            Source: {story.get('source_name', 'Unknown')}
            URL: {story.get('url', '')}
            Text: {content}
        """).strip())

    if broader_headlines:
        blocks.append("\nOTHER RECENT CLIMATE HEADLINES (for Key Stat consideration only):")
        blocks.extend(f"- {h}" for h in broader_headlines[:6])

    blocks.append("\nVerify key facts via Google Search and return ONLY the JSON object.")
    return "\n\n".join(blocks)


def _extract_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def _gather_grounding_urls(response) -> list[str]:
    urls = []
    try:
        cand = response.candidates[0]
        gm = getattr(cand, "grounding_metadata", None)
        if gm and getattr(gm, "grounding_chunks", None):
            for chunk in gm.grounding_chunks:
                web = getattr(chunk, "web", None)
                if web and getattr(web, "uri", None):
                    urls.append(web.uri)
    except Exception:
        pass
    return urls


def enrich_story_images(stories: list[dict], grounding_urls: list[str]) -> list[list[str]]:
    """Ensure each story has up to 3 clean candidate image URLs without extra LLM calls."""
    all_images = []
    for story in stories:
        imgs = list(story.get("image_urls") or [])
        if story.get("image_url") and story["image_url"] not in imgs:
            imgs.insert(0, story["image_url"])

        # Top up from the story's own article HTML if needed
        if len(imgs) < 3 and story.get("url"):
            _, html_imgs = fetch_article_data(story["url"])
            for u in html_imgs:
                if u not in imgs:
                    imgs.append(u)
                if len(imgs) >= 3:
                    break

        all_images.append(imgs[:4])

    # If any story still has < 2 images, inspect grounding URLs cleanly
    for imgs in all_images:
        if len(imgs) >= 2 or not grounding_urls:
            continue
        for g_url in grounding_urls[:4]:
            try:
                r = requests.get(g_url, timeout=6, headers={"User-Agent": "ThePuddleTimes/1.0"})
                if r.ok:
                    for u in _extract_html_images(r.text, r.url, max_images=2):
                        if u not in imgs:
                            imgs.append(u)
                        if len(imgs) >= 3:
                            break
            except Exception:
                continue
            if len(imgs) >= 3:
                break

    return all_images


def write_script():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY is not set in your .env file.")
        sys.exit(1)

    if not SHORTLIST_FILE.exists():
        logger.error("shortlist.json not found. Run Gate 1 (gate1.py) first.")
        sys.exit(1)

    stories = json.loads(SHORTLIST_FILE.read_text(encoding="utf-8"))
    if len(stories) < 5:
        logger.warning(f"Found only {len(stories)} stories in shortlist. Filling remaining slots.")
        while len(stories) < 5:
            stories.append({"title": "[Placeholder Story]", "source_name": "N/A", "content": ""})
    elif len(stories) > 5:
        stories = stories[:5]

    broader_headlines = []
    if CANDIDATES_FILE.exists():
        try:
            cand_data = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
            shortlist_titles = {s["title"] for s in stories}
            for c in cand_data.get("candidates", []):
                if c.get("title") and c["title"] not in shortlist_titles:
                    broader_headlines.append(f"{c['title']} ({c.get('one_line_pitch', '')})")
        except Exception:
            pass

    logger.info("🔍 Researching 5 stories with Google Search Grounding...")
    client = genai.Client(api_key=api_key)
    prompt = build_research_prompt(stories, broader_headlines)

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[SYSTEM_PROMPT, prompt],
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                temperature=0.25,
            ),
        )
        data = _extract_json_payload(response.text)
        grounding_urls = _gather_grounding_urls(response)
        logger.info(f"✓ Grounded synthesis complete ({len(grounding_urls)} search sources referenced).")
    except Exception as e:
        logger.warning(f"Grounded synthesis failed ({e}); retrying without search tool...")
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[SYSTEM_PROMPT, prompt],
            config=types.GenerateContentConfig(temperature=0.25),
        )
        data = _extract_json_payload(response.text)
        grounding_urls = []

    logger.info("🖼️  Collecting multi-image sets for story slideshows...")
    story_images = enrich_story_images(stories, grounding_urls)

    logger.info("🌡️  Fetching live NOAA Mauna Loa CO2 baseline...")
    co2_ppm = fetch_live_mauna_loa_co2()
    warming_c = "+1.48"  # Copernicus 12-mo global surface anomaly baseline

    ai_stories = data.get("stories", [])
    key_stat = data.get("key_stat", {})
    stat_num = str(key_stat.get("number", "426.8 ppm"))
    stat_desc = str(key_stat.get("description", "Atmospheric CO2 reaches a new seasonal baseline."))
    stat_src = str(key_stat.get("source", "NOAA / COPERNICUS"))

    # Write Gate 2 human-reviewable script.md (ONLY the 5 stories + Closing Vitals metadata)
    time_slots = [
        ("0:05", "0:24"),
        ("0:25", "0:44"),
        ("0:45", "1:04"),
        ("1:05", "1:24"),
        ("1:25", "1:44"),
    ]
    md_lines = [
        "# The Puddle Times — Daily Digest Script 🌊",
        "",
        f"**Status:** Draft (Gate 2 Review Required)  ",
        f"**Date:** {datetime.now().strftime('%A, %d %B %Y')}  ",
        "**Intro / Outro:** Using cached Nika branding clips (`assets/branding/`)",
        "",
        "---",
        "",
    ]

    enriched_stories = []
    for idx in range(5):
        orig = stories[idx]
        ai_item = ai_stories[idx] if idx < len(ai_stories) else {}
        headline = (ai_item.get("headline") or orig.get("title", "")).strip()
        vo_text = (ai_item.get("vo_text") or orig.get("one_line_pitch", "")).strip()
        src_name = orig.get("source_name", "Unknown")
        t_start, t_end = time_slots[idx]

        md_lines.extend([
            f"## [{t_start} - {t_end}] Story {idx + 1}: {headline}",
            f"*Source: {src_name}*",
            "",
            vo_text,
            "",
        ])

        enriched_stories.append({
            "index": idx + 1,
            "headline": headline,
            "source_name": src_name,
            "vo_text": vo_text,
            "image_urls": story_images[idx],
            "url": orig.get("url", ""),
        })

    md_lines.extend([
        "---",
        "",
        "## [1:45 - 1:56] Closing Climate Vitals (Visual Card)",
        f"- **Stat:** {stat_num}",
        f"- **Description:** {stat_desc}",
        f"- **Source:** {stat_src}",
        f"- **Baselines:** CO2 {co2_ppm} ppm | Global Warming {warming_c} °C",
        "",
    ])

    SCRIPT_FILE.write_text("\n".join(md_lines), encoding="utf-8")

    meta = {
        "generated_at": datetime.now().isoformat(),
        "stories": enriched_stories,
        "key_stat": {
            "number": stat_num,
            "description": stat_desc,
            "source": stat_src,
        },
        "baselines": {
            "co2_ppm": co2_ppm,
            "warming_c": warming_c,
        },
        "grounding_urls": grounding_urls[:10],
    }
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(f"✅ Script written to {SCRIPT_FILE} and metadata to {META_FILE}")
    print("\n" + "=" * 60)
    print(f"🔥 Script written! Review/edit {SCRIPT_FILE} (Gate 2), then run generate_audio.py.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    write_script()
