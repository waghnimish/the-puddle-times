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
SCRIPT_FEEDBACK_FILE = Path("script_feedback.json")
GEMINI_MODEL = "gemini-flash-lite-latest"

SYSTEM_PROMPT = textwrap.dedent("""
    You are the research editor & scriptwriter for "The Puddle Times" (a 120-second vertical climate news digest).

    TASK:
    Using the 5 approved stories below AND Google Search grounding to verify facts and check for recent updates:
    1. For each of the 5 stories, write:
       - `headline`: Crisp, factual headline (<= 11 words) for the on-screen card.
       - `vo_text`: Tight, punchy, objective journalistic narration (~46-52 words, 2-3 crisp sentences, targeting ~17-18s spoken runtime). Pack in concrete findings, figures, and real-world impacts from the story—never use vague filler like "tracks rapid environmental changes" or "poses a clear danger." Ground systemic critique in facts, policy, and accountability; avoid slogans or preaching.
       - `broll_query`: 2-3 concrete outdoor scene keywords for stock B-roll footage (e.g. "arctic glacier sea ice", "factory smokestack pollution", "rainforest wildfire smoke", "monsoon rain street flood", "dry cracked drought soil"). Never use abstract or ambiguous words like "humid", "heat", "evidence", "research", or "years".
    2. Select `key_stat` — whichever single climate metric or data point is MOST SIGNIFICANT today globally (it does NOT need to come from the 5 digest stories; it may come from broader today's climate headlines or verified telemetry). Do NOT pick atmospheric CO2 ppm, ocean surface temperature anomaly, Arctic sea ice extent, or sea level rise, as those already appear in the live telemetry grid below:
       - `number`: Short bold figure (e.g. "4x", "426.8 ppm", "+1.52 C", "30%", "$7B")
       - `description`: 1 crisp sentence explaining why it matters (<= 18 words)
       - `source`: Authoritative data/news source (e.g. "COPERNICUS", "NATURE CLIMATE CHANGE", "NOAA")

    Keep token usage minimal. Output ONLY a valid JSON object matching this exact schema:
    {
      "stories": [
        {
          "index": 1,
          "headline": "...",
          "vo_text": "...",
          "broll_query": "..."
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
    return "429.4"


def fetch_live_arctic_sea_ice() -> str:
    """Fetch latest daily Arctic Sea Ice Extent (10^6 sq km) from NSIDC v4.0 (0 LLM tokens)."""
    url = "https://noaadata.apps.nsidc.org/NOAA/G02135/north/daily/data/N_seaice_extent_daily_v4.0.csv"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "ThePuddleTimes/1.0"})
        resp.raise_for_status()
        for line in reversed(resp.text.splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4 and parts[0].isdigit():
                val = float(parts[3])
                if val > 0:
                    return f"{val:.2f}"
    except Exception as e:
        logger.warning(f"Could not fetch live NSIDC Arctic sea ice (using fallback): {e}")
    return "10.53"


def fetch_live_sea_level_rise() -> str:
    """Fetch latest global mean sea level rise (mm since 1993) from NOAA STAR (0 LLM tokens)."""
    url = "https://www.star.nesdis.noaa.gov/socd/lsa/SeaLevelRise/slr/slr_sla_gbl_free_all_66.csv"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "ThePuddleTimes/1.0"})
        resp.raise_for_status()
        for line in reversed(resp.text.splitlines()):
            if not line.strip() or line.startswith("#") or line.lower().startswith("year"):
                continue
            vals = [x.strip() for x in line.split(",")[1:] if x.strip()]
            if vals:
                val = float(vals[-1])
                return f"+{val:.1f}" if val >= 0 else f"{val:.1f}"
    except Exception as e:
        logger.warning(f"Could not fetch live NOAA sea level rise (using fallback): {e}")
    return "+85.0"


def fetch_live_ocean_temp() -> str:
    """Fetch latest global ocean surface temp anomaly (°C vs 1901-2000) from NOAA NCEI (0 LLM tokens)."""
    end_year = max(2026, datetime.now().year)
    url = f"https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/global/time-series/globe/ocean/1/0/2020-{end_year}.json"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "ThePuddleTimes/1.0"})
        resp.raise_for_status()
        data = resp.json().get("data", {})
        if data:
            latest_key = sorted(data.keys())[-1]
            dep = float(data[latest_key]["departure"])
            return f"+{dep:.2f}" if dep >= 0 else f"{dep:.2f}"
    except Exception as e:
        logger.warning(f"Could not fetch live NOAA ocean temp (using fallback): {e}")
    return "+1.12"


def load_script_feedback(n: int = 4) -> str:
    """Load the last N Gate 2 human rewrites as few-shot examples for Stage 2."""
    if not SCRIPT_FEEDBACK_FILE.exists():
        return ""
    try:
        rewrites = json.loads(SCRIPT_FEEDBACK_FILE.read_text(encoding="utf-8")).get("rewrites", [])
    except Exception:
        return ""
    if not rewrites:
        return ""

    lines = ["RECENT EDITOR REWRITES (match this factual density, tone, and conciseness):"]
    for i, rw in enumerate(rewrites[-n:], 1):
        lines.append(
            f"Example {i}:\n"
            f"  Before: {rw.get('before_vo', '')}\n"
            f"  After : {rw.get('after_vo', '')}"
        )
    return "\n".join(lines)


def build_research_prompt(stories: list[dict], broader_headlines: list[str]) -> str:
    blocks = ["APPROVED 5 STORIES:\n"]
    for i, story in enumerate(stories, 1):
        content = (story.get("content") or story.get("summary") or "")[:3500]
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

    few_shot = load_script_feedback(n=4)
    if few_shot:
        blocks.append(few_shot)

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


def _visual_search_query(headline: str) -> str:
    """Extract 3-4 concrete visual keywords from a story headline for B-roll lookup."""
    stop = {
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
        "as", "is", "are", "was", "that", "this", "with", "from", "by", "its",
        "new", "study", "report", "research", "shows", "warns", "finds", "data",
        "reveals", "says", "scientists", "researchers", "experts", "despite",
    }
    words = [w for w in re.findall(r"[A-Za-z]{3,}", headline) if w.lower() not in stop]
    return " ".join(words[:4]) or headline


def _fetch_pixabay_broll(query: str, api_key: str, max_items: int = 2) -> list[str]:
    """Fetch royalty-free HD B-roll MP4 URLs from Pixabay if PIXABAY_API_KEY is set."""
    if not api_key:
        return []
    try:
        r = requests.get(
            "https://pixabay.com/api/videos/",
            params={
                "key": api_key,
                "q": query,
                "video_type": "film",
                "per_page": 5,
                "safesearch": "true",
            },
            headers={"User-Agent": "ThePuddleTimes/1.0"},
            timeout=8,
        )
        if not r.ok:
            return []
        bad_tags = (
            "cooking", "kitchen", "pot", "food", "coffee", "tea", "soup",
            "candle", "fireworks", "new year", "party", "confetti", "celebration",
            "campfire", "fireplace", "bbq", "grill",
        )
        clips = []
        for hit in r.json().get("hits", []):
            tags_low = (hit.get("tags") or "").lower()
            if any(bt in tags_low for bt in bad_tags):
                continue
            vids = hit.get("videos") or {}
            chosen = vids.get("medium") or vids.get("small") or vids.get("large") or {}
            url = chosen.get("url")
            if url:
                clips.append(url)
            if len(clips) >= max_items:
                break
        return clips
    except Exception:
        return []


def _fetch_pexels_broll(query: str, api_key: str, max_items: int = 2) -> list[str]:
    """Fetch royalty-free HD B-roll MP4 URLs from Pexels if PEXELS_API_KEY is set."""
    if not api_key:
        return []
    try:
        r = requests.get(
            "https://api.pexels.com/videos/search",
            params={"query": query, "per_page": 4, "orientation": "portrait"},
            headers={"Authorization": api_key, "User-Agent": "ThePuddleTimes/1.0"},
            timeout=8,
        )
        if not r.ok:
            return []
        clips = []
        for vid in r.json().get("videos", []):
            files = sorted(
                [f for f in vid.get("video_files", []) if (f.get("width") or 0) >= 640],
                key=lambda f: f.get("width") or 9999,
            )
            if files and files[0].get("link"):
                clips.append(files[0]["link"])
            if len(clips) >= max_items:
                break
        return clips
    except Exception:
        return []


def _fetch_wikimedia_images(query: str, max_items: int = 2) -> list[str]:
    """Fetch free CC/public-domain photos from Wikimedia Commons (0 API key)."""
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 6,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1080,
                "format": "json",
            },
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            timeout=8,
        )
        if not r.ok:
            return []
        pages = (r.json().get("query") or {}).get("pages") or {}
        urls = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            w = info.get("width", 0)
            h = info.get("height", 0)
            u = info.get("thumburl") or info.get("url")
            if u and mime in ("image/jpeg", "image/png") and w >= 600 and h >= 400:
                urls.append(u)
            if len(urls) >= max_items:
                break
        return urls
    except Exception:
        return []


def enrich_story_images(stories: list[dict], grounding_urls: list[str]) -> list[list[str]]:
    """Ensure each story has up to 3 clean candidate visuals (article photos + B-roll fallback)."""
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    all_images = []
    for story in stories:
        imgs = list(story.get("image_urls") or [])
        if story.get("image_url") and story["image_url"] not in imgs:
            imgs.insert(0, story["image_url"])

        # Top up from the story's own article HTML (or clustered alternate sources) if needed
        if len(imgs) < 3:
            urls_to_check = [story.get("url")] + [
                a.get("url") for a in (story.get("alternate_sources") or [])[:2]
            ]
            for u_check in urls_to_check:
                if not u_check or len(imgs) >= 3:
                    break
                _, _, html_imgs, _ = fetch_article_data(u_check)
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

    # Final B-roll top-up (Pixabay MP4 -> Pexels MP4 -> free Wikimedia Commons photos)
    for story, imgs in zip(stories, all_images):
        if len(imgs) >= 3:
            continue
        query = (story.get("broll_query") or "").strip() or _visual_search_query(
            story.get("headline") or story.get("title", "")
        )
        needed = 3 - len(imgs)
        broll = _fetch_pixabay_broll(query, pixabay_key, max_items=needed)
        if len(broll) < needed:
            broll.extend(_fetch_pexels_broll(query, pexels_key, max_items=needed - len(broll)))
        if len(broll) < needed:
            broll.extend(_fetch_wikimedia_images(query, max_items=needed - len(broll)))
        for u in broll:
            if u not in imgs:
                imgs.append(u)

    return [imgs[:4] for imgs in all_images]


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
                    lead = c.get("lead_summary") or c.get("one_line_pitch") or ""
                    broader_headlines.append(f"{c['title']} ({lead})" if lead else c["title"])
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

    ai_stories = data.get("stories", [])
    for idx, orig in enumerate(stories):
        if idx < len(ai_stories):
            if ai_stories[idx].get("headline"):
                orig["headline"] = ai_stories[idx]["headline"]
            if ai_stories[idx].get("broll_query"):
                orig["broll_query"] = ai_stories[idx]["broll_query"]

    logger.info("🖼️  Collecting multi-image sets for story slideshows...")
    story_images = enrich_story_images(stories, grounding_urls)
    key_stat = data.get("key_stat", {})
    logger.info("🌡️  Fetching live NOAA / NSIDC climate telemetry...")
    co2_ppm = fetch_live_mauna_loa_co2()
    sea_ice_mkm2 = fetch_live_arctic_sea_ice()
    sea_level_mm = fetch_live_sea_level_rise()
    ocean_temp_c = fetch_live_ocean_temp()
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
        vo_text = (ai_item.get("vo_text") or orig.get("lead_summary") or orig.get("one_line_pitch", "")).strip()
        src_name = orig.get("source_name", "Unknown")
        t_start, t_end = time_slots[idx]

        broll_q = orig.get("broll_query", "")
        md_lines.extend([
            f"## [{t_start} - {t_end}] Story {idx + 1}: {headline}",
            f"*Source: {src_name}  |  Visuals: {len(story_images[idx])}"
            + (f"  |  B-Roll: {broll_q}*" if broll_q else "*"),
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
        f"- **Baselines:** CO2 {co2_ppm} ppm | Arctic Sea Ice {sea_ice_mkm2} M km² | Sea Level {sea_level_mm} mm | Ocean Temp {ocean_temp_c} °C",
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
            "sea_ice_mkm2": sea_ice_mkm2,
            "sea_level_mm": sea_level_mm,
            "ocean_temp_c": ocean_temp_c,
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
