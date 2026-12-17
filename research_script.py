"""
research_script.py — The Puddle Times
Stage 2: Grounded Research, Key Climate Stat Selection & Script Synthesis

1. Reads shortlist.json (5 approved stories) and top broader candidates from candidates.json.
2. Uses Gemini with Google Search Grounding to cross-check facts, gather updates,
   synthesize 5 tight ~48-word voiceovers (~18s each), generate 3 two-word visual beat
   queries per story, and select today's most significant Key Climate Stat.
3. Pulls live NOAA / NSIDC planetary telemetry (0 LLM tokens) and collects up to 3
   visuals per story (clean article photos + CLIP-ranked Pixabay MP4s / Wikimedia photos).
4. Outputs script.md (for Gate 2 human edit/review) and script_meta.json.

Usage:
    uv run python research_script.py
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import logging
import os
import re
import sys
import textwrap

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

from scraper import fetch_article_data
from text_embedder import score_images_with_clip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
SHORTLIST_FILE = Path("shortlist.json")
CANDIDATES_FILE = Path("candidates.json")
SCRIPT_FILE = Path("script.md")
META_FILE = Path("script_meta.json")
SCRIPT_FEEDBACK_FILE = Path("script_feedback.json")
GEMINI_MODEL = "gemini-flash-lite-latest"
MIN_CLIP_SCORE = 0.13
VIDEO_TIEBREAKER_BONUS = 0.012

SYSTEM_PROMPT = textwrap.dedent("""
    You are the research editor & scriptwriter for "The Puddle Times" (a 120-second vertical climate news digest).

    TASK:
    Using the 5 approved stories below AND Google Search grounding to verify facts and check for recent updates:
    1. For each of the 5 stories, write:
       - `headline`: Crisp, factual headline (<= 11 words) for the on-screen card.
       - `vo_text`: Tight, punchy, objective journalistic narration (~46-52 words, 3 crisp sentences, targeting ~17-18s spoken runtime). Pack in concrete findings, figures, and real-world impacts from the story—never use vague filler like "tracks rapid environmental changes" or "poses a clear danger." Ground systemic critique in facts, policy, and accountability; avoid slogans or preaching.
       - `broll_queries`: An array of EXACTLY 3 two-word concrete, photographable noun pairs—one aligned to each sentence beat of `vo_text`. Follow these visual journalism rules:
         1. Depict the actual physical landscape, ecosystem, weather event, infrastructure, or affected human environment of that sentence beat.
         2. Never use institutional or author-association props (do not query antennas, laboratories, microscopes, or computer screens just because NASA, a university, or researchers conducted the study—show the physical Earth system or community being studied).
         3. Avoid ambiguous everyday object homonyms or literal metaphors that carry clinical/domestic meanings on stock sites; anchor queries in outdoor environmental, agricultural, civic, or industrial nouns (e.g., prefer "parched farmland" or "heatwave sun" over "thermometer reading", "grocery aisle" over "empty shelf").
         Never use abstract words like "evidence", "policy", "research", "crisis", "impact", or "years".
       - `location`: Optional short geographic anchor for place-specific stories (e.g. "Amazon Peru", "Fiji", "India"), or "" for global/non-place stories. Do NOT cram place names into `broll_queries`.
    2. Select `key_stat` — whichever single climate metric or data point is MOST SIGNIFICANT today globally (it does NOT need to come from the 5 digest stories; it may come from broader today's climate headlines or verified telemetry). Do NOT pick atmospheric CO2 ppm, ocean surface temperature anomaly, Arctic sea ice extent, or sea level rise, as those already appear in the live telemetry grid below:
       - `number`: Short bold figure (e.g. "4x", "+1.52 C", "30%", "$7B")
       - `description`: 1 crisp sentence explaining why it matters (<= 18 words)
       - `source`: Authoritative data/news source (e.g. "COPERNICUS", "NATURE CLIMATE CHANGE", "UNEP")

    Keep token usage minimal. Output ONLY a valid JSON object matching this exact schema:
    {
      "stories": [
        {
          "index": 1,
          "headline": "...",
          "vo_text": "...",
          "broll_queries": ["two words", "two words", "two words"],
          "location": ""
        }
      ],
      "key_stat": {
        "number": "...",
        "description": "...",
        "source": "..."
      }
    }
""").strip()


def now_ist() -> datetime:
    return datetime.now(IST)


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
    end_year = max(2026, now_ist().year)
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
    blocks = [f"APPROVED {len(stories)} STORIES:\n"]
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


def _fallback_beat_queries(headline: str) -> list[str]:
    """Build up to 3 two-word visual queries from a headline when LLM queries are missing."""
    stop = {
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
        "as", "is", "are", "was", "that", "this", "with", "from", "by", "its",
        "new", "study", "report", "research", "shows", "warns", "finds", "data",
        "reveals", "says", "scientists", "researchers", "experts", "despite",
    }
    words = [w for w in re.findall(r"[A-Za-z]{3,}", headline) if w.lower() not in stop]
    if len(words) >= 4:
        q1 = f"{words[0]} {words[1]}"
        q2 = f"{words[2]} {words[3]}"
        q3 = f"{words[0]} {words[-1]}" if len(words) >= 5 else q1
        return [q1, q2, q3]
    base = " ".join(words[:2]) or "earth climate"
    return [base, base, base]


def _normalize_beat_queries(story: dict) -> list[str]:
    """Normalize broll_queries into 3 concise 2-word search strings."""
    raw_list = story.get("broll_queries")
    if isinstance(raw_list, str):
        raw_list = [q.strip() for q in raw_list.split(",") if q.strip()]
    elif not isinstance(raw_list, list):
        single = (story.get("broll_query") or "").strip()
        raw_list = [single] if single else []

    cleaned = []
    for q in raw_list:
        tokens = re.findall(r"[A-Za-z0-9]+", str(q))
        if tokens:
            # Enforce max 2 words for reliable Pixabay AND-tag matching
            cleaned.append(" ".join(tokens[:2]))

    fallbacks = _fallback_beat_queries(story.get("headline") or story.get("title", ""))
    while len(cleaned) < 3:
        cleaned.append(fallbacks[len(cleaned) % len(fallbacks)])
    return cleaned[:3]


def _download_thumb(url: str) -> Image.Image | None:
    """Fetch a small preview JPEG/PNG into memory for fast CLIP pixel ranking."""
    if not url:
        return None
    try:
        r = requests.get(
            url,
            timeout=6,
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
        )
        if not r.ok:
            return None
        im = Image.open(BytesIO(r.content))
        im.load()
        if im.width < 120 or im.height < 90:
            return None
        return im.convert("RGB")
    except Exception:
        return None


def _is_video_media(url: str) -> bool:
    return url.lower().split("?")[0].endswith((".mp4", ".mov", ".webm"))


def _rank_candidates_with_clip(
    candidates: list[tuple[str, str]],
    positive_prompt: str,
    exclude_urls: set[str],
    max_items: int = 1,
    min_score: float = MIN_CLIP_SCORE,
    video_bonus: float = VIDEO_TIEBREAKER_BONUS,
) -> list[str]:
    """
    Given [(media_url, thumb_url), ...], fetch thumbnails concurrently and rank
    their actual pixels with local CLIP against `positive_prompt`, rejecting
    visuals below `min_score` and applying a tiny `video_bonus` tie-breaker.
    """
    filtered = [(m_url, t_url) for m_url, t_url in candidates if m_url and m_url not in exclude_urls]
    if not filtered:
        return []

    with ThreadPoolExecutor(max_workers=min(8, len(filtered))) as pool:
        thumbs = list(pool.map(lambda item: _download_thumb(item[1]), filtered))

    valid_pairs: list[tuple[str, Image.Image]] = [
        (m_url, im) for (m_url, _), im in zip(filtered, thumbs) if im is not None
    ]
    if not valid_pairs:
        return [m_url for m_url, _ in filtered[:max_items]]

    try:
        scores = score_images_with_clip([im for _, im in valid_pairs], positive_prompt=positive_prompt)
        passing = [
            (url, sc + (video_bonus if _is_video_media(url) else 0.0))
            for (url, _), sc in zip(valid_pairs, scores)
            if sc >= min_score
        ]
        passing.sort(key=lambda pair: pair[1], reverse=True)
        return [url for url, _ in passing[:max_items]]
    except Exception as exc:
        logger.warning(f"CLIP visual ranking fallback to default order: {exc}")
        return [u for u, _ in valid_pairs[:max_items]]


def _pixabay_thumb_url(hit: dict, chosen_vid: dict) -> str:
    """Resolve preview JPEG thumbnail URL for a Pixabay video hit."""
    if chosen_vid.get("thumbnail"):
        return chosen_vid["thumbnail"]
    for tier in ("medium", "small", "tiny", "large"):
        t_url = (hit.get("videos") or {}).get(tier, {}).get("thumbnail")
        if t_url:
            return t_url
    pic_id = hit.get("picture_id")
    if pic_id:
        return f"https://i.vimeocdn.com/video/{pic_id}_640x360.jpg"
    return ""


def _collect_pixabay_candidates(
    query: str,
    api_key: str,
    exclude_urls: set[str],
) -> list[tuple[str, str]]:
    """Collect raw (mp4_url, thumb_url) candidates from Pixabay film search."""
    if not api_key or not query:
        return []
    try:
        r = requests.get(
            "https://pixabay.com/api/videos/",
            params={
                "key": api_key,
                "q": query,
                "video_type": "film",
                "per_page": 15,
                "safesearch": "true",
            },
            headers={"User-Agent": "ThePuddleTimes/1.0"},
            timeout=8,
        )
        if not r.ok:
            return []
        candidates: list[tuple[str, str]] = []
        for hit in r.json().get("hits", []):
            vids = hit.get("videos") or {}
            chosen = vids.get("medium") or vids.get("small") or vids.get("large") or {}
            url = chosen.get("url")
            if url and url not in exclude_urls:
                candidates.append((url, _pixabay_thumb_url(hit, chosen)))
        return candidates
    except Exception:
        return []


def _collect_pixabay_photo_candidates(
    query: str,
    api_key: str,
    exclude_urls: set[str],
) -> list[tuple[str, str]]:
    """Collect raw (image_url, thumb_url) candidates from Pixabay photo search."""
    if not api_key or not query:
        return []
    try:
        r = requests.get(
            "https://pixabay.com/api/",
            params={
                "key": api_key,
                "q": query,
                "image_type": "photo",
                "safesearch": "true",
                "min_width": 600,
                "per_page": 12,
            },
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            timeout=8,
        )
        if not r.ok:
            return []
        candidates: list[tuple[str, str]] = []
        for hit in r.json().get("hits", []):
            media_url = hit.get("largeImageURL") or hit.get("webformatURL")
            thumb_url = hit.get("previewURL") or hit.get("webformatURL") or media_url
            if media_url and media_url not in exclude_urls:
                candidates.append((media_url, thumb_url))
        return candidates
    except Exception:
        return []


def _fetch_pixabay_broll(
    query: str,
    api_key: str,
    positive_prompt: str,
    exclude_urls: set[str],
    max_items: int = 1,
) -> list[str]:
    """Fetch royalty-free HD B-roll MP4 URLs from Pixabay, pixel-ranked by local CLIP."""
    candidates = _collect_pixabay_candidates(query, api_key, exclude_urls)
    return _rank_candidates_with_clip(candidates, positive_prompt, exclude_urls, max_items=max_items)


def _collect_wikimedia_candidates(
    query: str,
    exclude_urls: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Collect raw (image_url, thumb_url) candidates from Wikimedia Commons."""
    if not query:
        return []
    excl = exclude_urls or set()
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 12,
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
        candidates: list[tuple[str, str]] = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            w = info.get("width", 0)
            h = info.get("height", 0)
            u = info.get("thumburl") or info.get("url")
            if u and u not in excl and mime in ("image/jpeg", "image/png") and w >= 600 and h >= 400:
                candidates.append((u, u))
        return candidates
    except Exception:
        return []


def _fetch_wikimedia_images(
    query: str,
    positive_prompt: str = "",
    exclude_urls: set[str] | None = None,
    max_items: int = 1,
) -> list[str]:
    """Fetch free CC/public-domain photos from Wikimedia Commons (0 API key), pixel-ranked by CLIP."""
    excl = exclude_urls or set()
    candidates = _collect_wikimedia_candidates(query, excl)
    prompt = positive_prompt or f"Documentary news photojournalism: {query}"
    return _rank_candidates_with_clip(candidates, prompt, excl, max_items=max_items)


def _split_vo_sentences(vo_text: str) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (vo_text or "").strip()) if s.strip()]
    return sents or [vo_text]


def _pool_and_rank_beat(
    query: str,
    pixabay_key: str,
    clip_prompt: str,
    seen_urls: set[str],
    location: str = "",
) -> list[str]:
    """Gather Pixabay MP4s, Pixabay Photos, and Wikimedia photos concurrently and rank head-to-head."""
    wiki_query = f"{location} {query}".strip() if location else query
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_pix_vid = pool.submit(_collect_pixabay_candidates, query, pixabay_key, seen_urls)
        f_pix_img = pool.submit(_collect_pixabay_photo_candidates, query, pixabay_key, seen_urls)
        f_wiki = pool.submit(_collect_wikimedia_candidates, wiki_query, seen_urls)
        wiki_cands = f_wiki.result()
        if not wiki_cands and location:
            wiki_cands = _collect_wikimedia_candidates(query, seen_urls)
        combined = f_pix_vid.result() + f_pix_img.result() + wiki_cands
    return _rank_candidates_with_clip(combined, clip_prompt, seen_urls, max_items=1)


def enrich_story_images(stories: list[dict]) -> list[list[str]]:
    """
    Build up to 3 beat-aligned visuals per story:
      1. Clean article/alternate-source editorial photos (<figure>/<article>/og:image only).
      2. For remaining slots, pool Pixabay MP4s + Pixabay Photos + Wikimedia Commons photos
         head-to-head and rank pixels against the story journalism (never echoing b_query).
      3. Enforce episode-wide deduplication via shared `episode_seen_urls`.
    """
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()
    episode_seen_urls: set[str] = set()
    all_images: list[list[str]] = []

    for story in stories:
        headline = (story.get("headline") or story.get("title") or "").strip()
        location = (story.get("location") or "").strip()
        vo_sents = _split_vo_sentences(story.get("vo_text") or "")
        beat_queries = _normalize_beat_queries(story)
        story["broll_queries"] = beat_queries

        raw_article_imgs = list(story.get("image_urls") or [])
        if story.get("image_url") and story["image_url"] not in raw_article_imgs:
            raw_article_imgs.insert(0, story["image_url"])

        # Top up strictly from the story's own URL or its clustered same-event alternates
        if len(raw_article_imgs) < 3:
            urls_to_check = [story.get("url")] + [
                a.get("url") for a in (story.get("alternate_sources") or [])[:2]
            ]
            for u_check in urls_to_check:
                if not u_check or len(raw_article_imgs) >= 3:
                    break
                _, _, html_imgs, _ = fetch_article_data(u_check)
                for u in html_imgs:
                    if u not in raw_article_imgs:
                        raw_article_imgs.append(u)
                    if len(raw_article_imgs) >= 3:
                        break

        # Rank scraped article images with CLIP so lead editorial photo comes first
        imgs = _rank_candidates_with_clip(
            [(u, u) for u in raw_article_imgs],
            positive_prompt=f"News photograph of {headline}",
            exclude_urls=episode_seen_urls,
            max_items=min(3, len(raw_article_imgs)),
        )
        episode_seen_urls.update(imgs)
        fallback_q = _fallback_beat_queries(headline)[0]

        # Fill remaining slots beat-by-beat so each ~6s cut advances with the narration
        for beat_idx in range(len(imgs), 3):
            b_query = beat_queries[beat_idx]
            b_sent = vo_sents[min(beat_idx, len(vo_sents) - 1)] if vo_sents else headline
            clip_prompt = f"Documentary news photojournalism: {headline}. {b_sent}"

            picked = _pool_and_rank_beat(b_query, pixabay_key, clip_prompt, episode_seen_urls, location=location)
            if not picked and fallback_q != b_query:
                picked = _pool_and_rank_beat(fallback_q, pixabay_key, clip_prompt, episode_seen_urls, location=location)

            for u in picked:
                if u not in episode_seen_urls:
                    imgs.append(u)
                    episode_seen_urls.add(u)

        all_images.append(imgs[:3])

    return all_images


def patch_script_broll(
    script_text: str,
    story_num: int,
    visual_count: int,
    broll_queries: list[str],
) -> tuple[str, bool]:
    """Update Story N's metadata italics line (*Source: ... | Visuals: X | B-Roll: ...*)."""
    pattern = re.compile(
        rf"(^##\s+\[[^\]]+\]\s+Story\s+{story_num}:[^\n]*\n\*Source:\s*([^|\n*]+?)(?:\s*\|[^\n*]*)?\*)",
        re.MULTILINE,
    )
    m = pattern.search(script_text)
    if not m:
        return script_text, False
    src_name = m.group(2).strip()
    broll_display = " · ".join(broll_queries)
    new_meta_line = f"*Source: {src_name}  |  Visuals: {visual_count}" + (
        f"  |  B-Roll: {broll_display}*" if broll_display else "*"
    )
    header_line = m.group(1).splitlines()[0]
    updated = pattern.sub(f"{header_line}\n{new_meta_line}", script_text, count=1)
    return updated, True


def refresh_story_broll(
    story_num: int,
    raw_queries: list[str],
    script_path: Path = SCRIPT_FILE,
    meta_path: Path = META_FILE,
) -> tuple[list[str], list[str]]:
    """Re-fetch and CLIP-rank visuals for Story N using new queries (0 LLM tokens)."""
    if not meta_path.exists():
        raise ValueError("script_meta.json not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stories = meta.get("stories") or []
    if story_num < 1 or story_num > len(stories):
        raise ValueError(f"Story {story_num} not found (valid: 1–{len(stories)}).")

    target = dict(stories[story_num - 1])
    target["broll_queries"] = raw_queries
    target["image_urls"] = []
    norm_queries = _normalize_beat_queries(target)
    target["broll_queries"] = norm_queries

    new_urls = enrich_story_images([target])[0]
    stories[story_num - 1]["broll_queries"] = norm_queries
    stories[story_num - 1]["image_urls"] = new_urls
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if script_path.exists():
        patched, ok = patch_script_broll(
            script_path.read_text(encoding="utf-8"),
            story_num,
            len(new_urls),
            norm_queries,
        )
        if ok:
            script_path.write_text(patched, encoding="utf-8")

    return norm_queries, new_urls


def _synthesize_script_json(client: genai.Client, prompt: str) -> tuple[dict, list[str]]:
    """Synthesize script JSON, skipping Google Search Grounding unless ENABLE_SEARCH_GROUNDING=true."""
    import time
    use_search = os.getenv("ENABLE_SEARCH_GROUNDING", "false").lower() == "true"
    if use_search:
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[SYSTEM_PROMPT, prompt],
                config=types.GenerateContentConfig(tools=[{"google_search": {}}], temperature=0.25),
            )
            urls = _gather_grounding_urls(response)
            logger.info(f"✓ Grounded synthesis complete ({len(urls)} search sources referenced).")
            return _extract_json_payload(response.text), urls
        except Exception as exc:
            logger.warning(f"Grounded synthesis failed ({exc}); falling back without search tool...")
            time.sleep(5)

    last_err: Exception | None = None
    cfg = types.GenerateContentConfig(temperature=0.25, response_mime_type="application/json")
    for model_name in (GEMINI_MODEL, "gemini-3.5-flash-lite"):
        for attempt in range(2):
            if attempt > 0 or model_name != GEMINI_MODEL:
                time.sleep(2)
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[SYSTEM_PROMPT, prompt],
                    config=cfg,
                )
                return _extract_json_payload(response.text), []
            except Exception as exc:
                last_err = exc
                logger.warning(f"Synthesis failed on {model_name} (attempt {attempt + 1}/2): {exc}")
    raise RuntimeError(f"All Gemini synthesis attempts failed: {last_err}")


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
    if not stories:
        logger.error("shortlist.json is empty. Run Gate 1 first.")
        sys.exit(1)
    if len(stories) > 5:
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

    logger.info(f"🔍 Researching {len(stories)} stories with Google Search Grounding...")
    client = genai.Client(api_key=api_key)
    prompt = build_research_prompt(stories, broader_headlines)
    data, grounding_urls = _synthesize_script_json(client, prompt)

    ai_stories = data.get("stories", [])
    for idx, orig in enumerate(stories):
        if idx < len(ai_stories):
            if ai_stories[idx].get("headline"):
                orig["headline"] = ai_stories[idx]["headline"]
            if ai_stories[idx].get("vo_text"):
                orig["vo_text"] = ai_stories[idx]["vo_text"]
            if ai_stories[idx].get("broll_queries"):
                orig["broll_queries"] = ai_stories[idx]["broll_queries"]
            elif ai_stories[idx].get("broll_query"):
                orig["broll_query"] = ai_stories[idx]["broll_query"]
            orig["location"] = str(ai_stories[idx].get("location") or "").strip()

    logger.info("🖼️  Collecting & CLIP-ranking 3-beat visual sets for story slideshows...")
    story_images = enrich_story_images(stories)
    key_stat = data.get("key_stat", {})
    logger.info("🌡️  Fetching live NOAA / NSIDC climate telemetry...")
    co2_ppm = fetch_live_mauna_loa_co2()
    sea_ice_mkm2 = fetch_live_arctic_sea_ice()
    sea_level_mm = fetch_live_sea_level_rise()
    ocean_temp_c = fetch_live_ocean_temp()
    stat_num = str(key_stat.get("number", "426.8 ppm"))
    stat_desc = str(key_stat.get("description", "Atmospheric CO2 reaches a new seasonal baseline."))
    stat_src = str(key_stat.get("source", "NOAA / COPERNICUS"))

    today_ist = now_ist()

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
        "**Status:** Draft (Gate 2 Review Required)  ",
        f"**Date:** {today_ist.strftime('%A, %d %B %Y')}  ",
        "**Intro / Outro:** Using cached Nika branding clips (`assets/branding/`)",
        "",
        "---",
        "",
    ]

    enriched_stories = []
    for idx in range(len(stories)):
        orig = stories[idx]
        ai_item = ai_stories[idx] if idx < len(ai_stories) else {}
        headline = (ai_item.get("headline") or orig.get("title", "")).strip()
        vo_text = (ai_item.get("vo_text") or orig.get("lead_summary") or orig.get("one_line_pitch", "")).strip()
        src_name = orig.get("source_name", "Unknown")
        t_start, t_end = time_slots[idx]

        broll_qs = orig.get("broll_queries") or []
        broll_display = " · ".join(broll_qs)
        md_lines.extend([
            f"## [{t_start} - {t_end}] Story {idx + 1}: {headline}",
            f"*Source: {src_name}  |  Visuals: {len(story_images[idx])}"
            + (f"  |  B-Roll: {broll_display}*" if broll_display else "*"),
            "",
            vo_text,
            "",
        ])

        story_entry = {
            "index": idx + 1,
            "headline": headline,
            "source_name": src_name,
            "vo_text": vo_text,
            "broll_queries": broll_qs,
            "image_urls": story_images[idx],
            "url": orig.get("url", ""),
        }
        if orig.get("location"):
            story_entry["location"] = orig["location"]
        enriched_stories.append(story_entry)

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
        "generated_at": today_ist.isoformat(),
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
