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
from dataclasses import dataclass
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

import numpy as np
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

from scorer import compute_tfidf_vectors, cosine_sim_sparse
from scraper import fetch_article_data
from text_embedder import score_images_with_clip, score_images_with_siglip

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
MIN_CLIP_SCORE = float(os.environ.get("MIN_VISUAL_SCORE", "0.08"))
TIER1_MIN_VISUAL_SCORE = float(os.environ.get("TIER1_MIN_VISUAL_SCORE", "0.08"))
TIER1_MIN_SHORT_SIDE = 600
MAX_ASPECT_RATIO = 2.6
VIS_W_IMG = float(os.environ.get("VIS_W_IMG", "0.60"))
VIS_W_META = float(os.environ.get("VIS_W_META", "0.25"))
VIS_W_LOC = float(os.environ.get("VIS_W_LOC", "0.15"))
VIS_W_MMR = float(os.environ.get("VIS_W_MMR", "0.35"))
VIDEO_TIEBREAKER_BONUS = float(os.environ.get("VIDEO_TIEBREAKER_BONUS", "0.012"))


@dataclass
class MediaCandidate:
    """Structured visual candidate carrying provenance, type, metadata, and location flags."""

    url: str
    thumb_url: str = ""
    source_tier: int = 2
    source_name: str = ""
    media_type: str = "image"  # "image" | "video"
    title: str = ""
    description: str = ""
    tags: str = ""
    location_matched: bool = False

    def metadata_text(self) -> str:
        return " ".join(part.strip() for part in (self.title, self.description, self.tags) if part and str(part).strip())

SYSTEM_PROMPT = textwrap.dedent("""
    You are the anchor, research editor, and scriptwriter for "The Puddle Times" — one cohesive ~100-second vertical spoken climate news broadcast.

    TASK:
    Draft all approved stories together as a single flowing episode. Optionally use Google Search grounding (when enabled) to verify facts and recent updates:
    0. Write `episode_title`: A crisp, factual, active-verb headline for Story 1 (~40-52 characters, zero clickbait, no brand prefix, no `#Shorts` tag, no date suffix).
    1. For each approved story (in the exact order given), populate:
       - `index`: 1-based story index.
       - `headline`: Crisp, factual headline (<= 11 words) for the on-screen card.
       - `source_quote`: Copy the exact 1-sentence verbatim quote from the scraped article text that anchors the story's primary factual outcome, ruling, or headline statistic (including exact units and timeframe). Ground your narration directly in this quote before writing.
       - `narration`: Unified spoken broadcast narration (~40-48 words across 3 crisp spoken sentences):
         * Temporal accuracy: Compare each story's verified `Published (UTC)` date against `TODAY'S RUN DATE (UTC)`. Frame historical or modeled baseline years accurately in context (e.g., a newly published December 2026 study modeling 2023 grid data is a new study of 2023 grid conditions, never flattened into misleading present-tense breaking events).
         * Spoken transitions: `Story 1` opens directly with a sharp, concrete lead hook — never open Story 1 with "Researchers publishing in..." or "Scientists warn that...". `Stories 2..N` open with a brief, natural 2-4 word geographic or thematic pivot (e.g., "In western Ecuador,", "Further north,", "On the legal front,", "Across the Pacific,") so the episode flows as one broadcast rather than isolated flashcards.
         * Ear-first density & TTS clarity: Cap spoken narration at 1-2 core numbers maximum per story. Convert awkward raw calendar ranges ("between 1900 and 2014") into plain spoken durations ("over the past century"). Prefer clear everyday words over TTS-fragile homographs ("floods" / "downpours" over "deluges").
         * Concrete closing beat: Sentence 3 MUST land on a concrete real-world stake, named place, or action rather than abstract boilerplate like "authorities must adapt monitoring infrastructure."
         * Ground systemic critique in facts, policy, and accountability; avoid slogans or preaching.
       - `visual_beats`: An array of EXACTLY 3 paired visual beat objects — one aligned to each sentence beat of `narration`:
         * `scene_description`: A concrete 12-18 word visual sentence describing the physical scene, weather/condition, action, and geographic setting (e.g., "Muddy landslide debris blocking a wet Andean mountain highway under heavy overcast rain clouds"). Never use abstract words or institutional/author props (antennas, labs, microscopes, screens).
         * `search_query`: A concise 3-5 word retrieval string tailored for media search APIs (e.g., "landslide debris mountain road rain").
       - `location`: Optional short geographic anchor for place-specific stories (e.g. "Amazon Peru", "Fiji", "India"), or "" for global/non-place stories. Do NOT cram place names into `search_query`.
    2. Select `key_stat` — whichever single climate metric or data point is MOST SIGNIFICANT today globally (it does NOT need to come from the digest stories). Do NOT pick atmospheric CO2 ppm, ocean surface temperature anomaly, Arctic sea ice extent, or sea level rise, as those already appear in the live telemetry grid:
       - `number`: Short bold figure (e.g. "4x", "+1.52 C", "30%", "$7B")
       - `description`: 1 crisp sentence explaining why it matters (<= 18 words)
       - `source`: Authoritative data/news source (e.g. "COPERNICUS", "NATURE CLIMATE CHANGE", "UNEP")

    Output ONLY a valid JSON object matching the response schema.
""").strip()

SCRIPT_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    required=["episode_title", "stories", "key_stat"],
    property_ordering=["episode_title", "stories", "key_stat"],
    properties={
        "episode_title": types.Schema(
            type=types.Type.STRING,
            description=(
                "Crisp, factual, active-verb headline for Story 1 (~40-52 characters, "
                "zero clickbait, no brand prefix, no #Shorts tag, no date suffix)."
            ),
        ),
        "stories": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                required=["index", "headline", "source_quote", "narration", "visual_beats"],
                property_ordering=[
                    "index",
                    "headline",
                    "source_quote",
                    "narration",
                    "visual_beats",
                    "location",
                ],
                properties={
                    "index": types.Schema(type=types.Type.INTEGER),
                    "headline": types.Schema(type=types.Type.STRING),
                    "source_quote": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Exact 1-sentence verbatim quote from the scraped article text "
                            "anchoring the primary factual outcome, ruling, or headline statistic "
                            "(including exact units and timeframe)."
                        ),
                    ),
                    "narration": types.Schema(
                        type=types.Type.STRING,
                        description="Spoken broadcast narration (~40-48 words, 3 crisp sentences).",
                    ),
                    "visual_beats": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            required=["scene_description", "search_query"],
                            property_ordering=["scene_description", "search_query"],
                            properties={
                                "scene_description": types.Schema(
                                    type=types.Type.STRING,
                                    description="Concrete 12-18 word physical scene, weather/condition, action, and setting.",
                                ),
                                "search_query": types.Schema(
                                    type=types.Type.STRING,
                                    description="Concise 3-5 word retrieval string for media search APIs.",
                                ),
                            },
                        ),
                    ),
                    "location": types.Schema(type=types.Type.STRING),
                },
            ),
        ),
        "key_stat": types.Schema(
            type=types.Type.OBJECT,
            required=["number", "description", "source"],
            property_ordering=["number", "description", "source"],
            properties={
                "number": types.Schema(type=types.Type.STRING),
                "description": types.Schema(type=types.Type.STRING),
                "source": types.Schema(type=types.Type.STRING),
            },
        ),
    },
)

_ABSTRACT_OPEN_RE = re.compile(
    r"^\s*(?:researchers?\s+(?:publishing|in|found|warn)|scientists?\s+(?:warn|find|report|say)|"
    r"a\s+new\s+(?:study|modeling\s+study|analysis|paper)|using\s+(?:satellite|model|climate)\s+data|"
    r"study\s+(?:finds|shows|models|estimates))\b",
    re.IGNORECASE,
)
_CONCRETE_EVENT_RE = re.compile(
    r"\b(?:ruled|court|tribunal|verdict|sued|lawsuit|passed|rejected|banned|approved|enacted|"
    r"signed|struck|strike|protest|blockade|evacuated|displaced|flood|floods|flooding|"
    r"wildfire|storm|cyclone|hurricane|typhoon|landslide|drought|heatwave|spill|collapse|"
    r"blackout|shutdown|launched|restored|downpour|deluge|record\s+heat)\b",
    re.IGNORECASE,
)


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


def _is_custom_pick_order(picked_indices: list[int] | None) -> bool:
    if not picked_indices or len(picked_indices) < 2:
        return False
    return picked_indices != sorted(picked_indices)


def _immediacy_score(story: dict) -> float:
    """Favor concrete real-world events/rulings over methodology-first academic abstracts."""
    title = (story.get("title") or "").strip()
    lead = (story.get("lead_summary") or story.get("summary") or story.get("content") or "")[:300]
    combined = f"{title}. {lead}"

    score = float(len(_CONCRETE_EVENT_RE.findall(combined))) * 1.5
    if _ABSTRACT_OPEN_RE.search(title) or _ABSTRACT_OPEN_RE.search(lead):
        score -= 3.5

    desk = story.get("editorial_desk", "")
    if desk == "lead_event":
        score += 2.0
    elif desk == "accountability_agency":
        score += 1.2
    elif desk == "earth_science":
        score -= 0.8

    if story.get("scale_mode") == "acute_mass_toll":
        score += 1.0
    elif story.get("scale_mode") == "structural_precedent":
        score += 0.8
    return score


def order_stories_for_lead_immediacy(
    stories: list[dict],
    picked_indices: list[int] | None = None,
) -> list[dict]:
    """
    Order approved stories for Stage 2 drafting.
    Preserves explicit custom non-ascending Gate 1 permutations (e.g. [4, 1, 2]).
    Otherwise promotes the highest-immediacy concrete event to Story 1 and orders
    remaining stories to avoid adjacent identical editorial desks where possible.
    """
    if len(stories) <= 1:
        return list(stories)

    inferred = picked_indices
    if inferred is None and all(isinstance(s.get("gate1_index"), int) for s in stories):
        inferred = [int(s["gate1_index"]) for s in stories]

    if _is_custom_pick_order(inferred):
        return list(stories)

    ranked = sorted(enumerate(stories), key=lambda pair: (_immediacy_score(pair[1]), -pair[0]), reverse=True)
    ordered = [ranked[0][1]]
    remaining = [s for _, s in ranked[1:]]

    while remaining:
        prev_desk = ordered[-1].get("editorial_desk", "")
        next_idx = 0
        if prev_desk:
            for i, cand in enumerate(remaining):
                if cand.get("editorial_desk", "") != prev_desk:
                    next_idx = i
                    break
        ordered.append(remaining.pop(next_idx))
    return ordered


def _norm_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def check_source_quote_overlap(source_quote: str, article_text: str) -> tuple[bool, float]:
    """
    Non-blocking grounding check comparing source_quote against scraped article text.
    Returns (passes_check, overlap_ratio).
    """
    norm_q = _norm_for_overlap(source_quote)
    norm_a = _norm_for_overlap(article_text)
    if not norm_q:
        return False, 0.0
    if not norm_a:
        return False, 0.0
    if norm_q in norm_a:
        return True, 1.0
    q_tokens = set(norm_q.split())
    a_tokens = set(norm_a.split())
    overlap = len(q_tokens & a_tokens) / max(1, len(q_tokens))
    return overlap >= 0.70, round(overlap, 3)


def build_research_prompt(
    stories: list[dict],
    broader_headlines: list[str],
    run_date_utc: str | None = None,
) -> str:
    today_utc = run_date_utc or now_ist().astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%d")
    blocks = [
        f"TODAY'S RUN DATE (UTC): {today_utc}",
        f"APPROVED {len(stories)} STORIES:\n",
    ]
    for i, story in enumerate(stories, 1):
        content = (story.get("content") or story.get("summary") or "")[:3500]
        pub_date = story.get("published_at_utc") or (story.get("published_at") or "")[:10] or "unknown"
        blocks.append(textwrap.dedent(f"""
            [Story {i}]
            Title: {story['title']}
            Source: {story.get('source_name', 'Unknown')}
            Published (UTC): {pub_date}
            URL: {story.get('canonical_url') or story.get('url', '')}
            Text: {content}
        """).strip())

    if broader_headlines:
        blocks.append("\nOTHER RECENT CLIMATE HEADLINES (for Key Stat consideration only):")
        blocks.extend(f"- {h}" for h in broader_headlines[:6])

    few_shot = load_script_feedback(n=4)
    if few_shot:
        blocks.append(few_shot)

    blocks.append("\nDraft the cohesive broadcast and return ONLY the JSON object matching the schema.")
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
            # Allow up to 5 words per query for richer media API retrieval
            cleaned.append(" ".join(tokens[:5]))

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


def _coerce_media_candidate(item: MediaCandidate | tuple[str, str]) -> MediaCandidate:
    if isinstance(item, MediaCandidate):
        return item
    m_url, t_url = item
    return MediaCandidate(
        url=m_url,
        thumb_url=t_url or m_url,
        source_tier=2,
        source_name="legacy",
        media_type="video" if _is_video_media(m_url) else "image",
    )


def _location_specificity_score(cand: MediaCandidate, location: str) -> float:
    """Reward candidates returned via location-scoped query or mentioning location in metadata."""
    if cand.location_matched:
        return 1.0
    loc = re.sub(r"\s+", " ", (location or "").lower()).strip()
    if not loc:
        return 0.0
    meta = cand.metadata_text().lower()
    if loc in meta:
        return 1.0
    tokens = [t for t in re.findall(r"[a-z0-9]{3,}", loc)]
    if tokens and all(t in meta for t in tokens):
        return 0.8
    return 0.0


def _compute_metadata_text_sims(candidates: list[MediaCandidate], story_text: str) -> list[float]:
    """Compute offline TF-IDF cosine similarity between candidate metadata and story text."""
    if not candidates or not (story_text or "").strip():
        return [0.0] * len(candidates)
    texts = [story_text] + [c.metadata_text() for c in candidates]
    vecs = compute_tfidf_vectors(texts)
    story_vec = vecs[0]
    return [cosine_sim_sparse(story_vec, cv) for cv in vecs[1:]]


def _pick_with_visual_mmr(
    scored_items: list[tuple[MediaCandidate, float, np.ndarray | None]],
    selected_embs: list[np.ndarray],
    max_items: int = 1,
    w_mmr: float = VIS_W_MMR,
) -> list[tuple[MediaCandidate, np.ndarray | None]]:
    """Greedily pick up to max_items while penalizing near-duplicate SigLIP 2 image embeddings."""
    remaining = list(scored_items)
    picked: list[tuple[MediaCandidate, np.ndarray | None]] = []
    cur_embs = list(selected_embs)
    while remaining and len(picked) < max_items:
        best_i = 0
        best_val = float("-inf")
        for i, (_, base_sc, emb) in enumerate(remaining):
            max_sim = 0.0
            if emb is not None and cur_embs:
                max_sim = max(float(np.dot(emb, se)) for se in cur_embs)
            eff = base_sc - w_mmr * max(0.0, max_sim)
            if eff > best_val:
                best_val = eff
                best_i = i
        chosen_cand, _, chosen_emb = remaining.pop(best_i)
        picked.append((chosen_cand, chosen_emb))
        if chosen_emb is not None:
            cur_embs.append(chosen_emb)
    return picked


def _validate_still_image(
    im: Image.Image,
    min_short_side: int = TIER1_MIN_SHORT_SIDE,
    max_aspect: float = MAX_ASPECT_RATIO,
) -> bool:
    """Validate that a still image has >= min_short_side and non-extreme aspect ratio."""
    w, h = im.size
    if min(w, h) < min_short_side:
        return False
    ratio = max(w, h) / max(1, min(w, h))
    return ratio <= max_aspect


def _strip_html_mini(raw: str) -> str:
    if not raw:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(raw))).strip()


def _score_and_rank_candidates(
    candidates: list[MediaCandidate | tuple[str, str]],
    positive_prompt: str,
    exclude_urls: set[str],
    max_items: int = 1,
    min_score: float = MIN_CLIP_SCORE,
    video_bonus: float = VIDEO_TIEBREAKER_BONUS,
    location: str = "",
    story_text: str = "",
    selected_embs: list[np.ndarray] | None = None,
    require_still_dims: bool = False,
) -> list[tuple[MediaCandidate, np.ndarray | None]]:
    """
    Score candidates using zero-bandwidth preview thumbnails:
      visual_score = W_IMG * siglip2_sim(pixels_or_preview, scene_description)
                   + W_META * text_sim(metadata_text, story_text)
                   + W_LOC * location_specificity_score(c, location)
    Applies VIDEO_TIEBREAKER_BONUS (strictly < W_LOC) and intra-story Visual MMR.
    """
    coerced = [
        _coerce_media_candidate(item)
        for item in candidates
        if item and (_coerce_media_candidate(item).url not in exclude_urls)
    ]
    if not coerced:
        return []

    with ThreadPoolExecutor(max_workers=min(8, len(coerced))) as pool:
        thumbs = list(pool.map(lambda c: _download_thumb(c.thumb_url or c.url), coerced))

    valid_pairs: list[tuple[MediaCandidate, Image.Image]] = []
    for cand, im in zip(coerced, thumbs):
        if im is None:
            continue
        if require_still_dims and cand.media_type == "image" and not _validate_still_image(im):
            continue
        valid_pairs.append((cand, im))
    if not valid_pairs:
        return []

    meta_sims = _compute_metadata_text_sims([c for c, _ in valid_pairs], story_text)
    try:
        img_scores, img_embs = score_images_with_siglip(
            [im for _, im in valid_pairs],
            positive_prompt=positive_prompt,
        )
    except Exception as exc:
        logger.warning(f"SigLIP 2 visual ranking fallback to metadata/default order: {exc}")
        return [(c, None) for c, _ in valid_pairs[:max_items]]

    passing: list[tuple[MediaCandidate, float, np.ndarray | None]] = []
    for i, ((cand, _), img_sc, meta_sc) in enumerate(zip(valid_pairs, img_scores, meta_sims)):
        if img_sc < min_score:
            continue
        loc_sc = _location_specificity_score(cand, location)
        if story_text or location:
            total = VIS_W_IMG * img_sc + VIS_W_META * meta_sc + VIS_W_LOC * loc_sc
        else:
            total = img_sc
        if cand.media_type == "video":
            total += min(video_bonus, max(0.0, VIS_W_LOC - 0.01))
        emb = img_embs[i] if len(img_embs) > i else None
        passing.append((cand, total, emb))

    return _pick_with_visual_mmr(passing, selected_embs or [], max_items=max_items)


def _rank_candidates_with_clip(
    candidates: list[MediaCandidate | tuple[str, str]],
    positive_prompt: str,
    exclude_urls: set[str],
    max_items: int = 1,
    min_score: float = MIN_CLIP_SCORE,
    video_bonus: float = VIDEO_TIEBREAKER_BONUS,
    location: str = "",
    story_text: str = "",
    selected_embs: list[np.ndarray] | None = None,
) -> list[str]:
    """Rank candidates via SigLIP 2 + metadata + location specificity and return winning URLs."""
    ranked = _score_and_rank_candidates(
        candidates,
        positive_prompt=positive_prompt,
        exclude_urls=exclude_urls,
        max_items=max_items,
        min_score=min_score,
        video_bonus=video_bonus,
        location=location,
        story_text=story_text,
        selected_embs=selected_embs,
    )
    return [cand.url for cand, _ in ranked]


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
) -> list[MediaCandidate]:
    """Collect structured video MediaCandidates from Pixabay film search (Tier 2)."""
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
        candidates: list[MediaCandidate] = []
        for hit in r.json().get("hits", []):
            vids = hit.get("videos") or {}
            chosen = vids.get("medium") or vids.get("small") or vids.get("large") or {}
            url = chosen.get("url")
            if url and url not in exclude_urls:
                candidates.append(
                    MediaCandidate(
                        url=url,
                        thumb_url=_pixabay_thumb_url(hit, chosen),
                        source_tier=2,
                        source_name="pixabay_video",
                        media_type="video",
                        title=str(hit.get("tags") or ""),
                        tags=str(hit.get("tags") or ""),
                    )
                )
        return candidates
    except Exception:
        return []


def _collect_pixabay_photo_candidates(
    query: str,
    api_key: str,
    exclude_urls: set[str],
) -> list[MediaCandidate]:
    """Collect structured photo MediaCandidates from Pixabay photo search (Tier 3 fallback)."""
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
        candidates: list[MediaCandidate] = []
        for hit in r.json().get("hits", []):
            media_url = hit.get("largeImageURL") or hit.get("webformatURL")
            thumb_url = hit.get("previewURL") or hit.get("webformatURL") or media_url
            if media_url and media_url not in exclude_urls:
                candidates.append(
                    MediaCandidate(
                        url=media_url,
                        thumb_url=thumb_url,
                        source_tier=3,
                        source_name="pixabay_photo",
                        media_type="image",
                        title=str(hit.get("tags") or ""),
                        tags=str(hit.get("tags") or ""),
                    )
                )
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
    """Fetch royalty-free HD B-roll MP4 URLs from Pixabay, ranked by SigLIP 2."""
    candidates = _collect_pixabay_candidates(query, api_key, exclude_urls)
    return _rank_candidates_with_clip(candidates, positive_prompt, exclude_urls, max_items=max_items)


def _collect_wikimedia_candidates(
    query: str,
    exclude_urls: set[str] | None = None,
    location_matched: bool = False,
) -> list[MediaCandidate]:
    """Collect structured MediaCandidates from Wikimedia Commons preserving title/description/categories."""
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
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 1080,
                "format": "json",
            },
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            timeout=8,
        )
        if not r.ok:
            return []
        pages = (r.json().get("query") or {}).get("pages") or {}
        candidates: list[MediaCandidate] = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            w = info.get("width", 0)
            h = info.get("height", 0)
            u = info.get("thumburl") or info.get("url")
            if not (u and u not in excl and mime in ("image/jpeg", "image/png") and w >= 600 and h >= 400):
                continue
            ext = info.get("extmetadata") or {}
            desc = _strip_html_mini((ext.get("ImageDescription") or {}).get("value", ""))
            cats = _strip_html_mini((ext.get("Categories") or {}).get("value", ""))
            candidates.append(
                MediaCandidate(
                    url=u,
                    thumb_url=u,
                    source_tier=2,
                    source_name="wikimedia",
                    media_type="image",
                    title=str(page.get("title") or "").replace("File:", "").strip(),
                    description=desc[:300],
                    tags=cats[:200],
                    location_matched=location_matched,
                )
            )
        return candidates
    except Exception:
        return []


def _collect_nasa_candidates(
    query: str,
    exclude_urls: set[str] | None = None,
    location: str = "",
) -> list[MediaCandidate]:
    """Collect structured MediaCandidates from the keyless NASA Images & Video API (Tier 2)."""
    search_q = f"{location} {query}".strip() if location else query
    if not search_q:
        return []
    excl = exclude_urls or set()
    try:
        r = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": search_q, "media_type": "image", "page_size": 10},
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            timeout=8,
        )
        if not r.ok:
            return []
        items = ((r.json().get("collection") or {}).get("items")) or []
        candidates: list[MediaCandidate] = []
        for item in items:
            data = (item.get("data") or [{}])[0]
            links = item.get("links") or []
            thumb = links[0].get("href", "") if links else ""
            if not thumb or thumb in excl:
                continue
            # NASA search links[0].href is always a static image preview (.jpg/.png), never an .mp4
            m_type = "video" if _is_video_media(thumb) else "image"
            keywords = data.get("keywords") or []
            tags = ", ".join(str(k) for k in keywords) if isinstance(keywords, list) else str(keywords)
            title = str(data.get("title") or "")
            desc = str(data.get("description") or "")[:300]
            loc_hit = bool(location) and location.lower() in f"{title} {desc} {tags}".lower()
            candidates.append(
                MediaCandidate(
                    url=thumb,
                    thumb_url=thumb,
                    source_tier=2,
                    source_name="nasa",
                    media_type=m_type,
                    title=title,
                    description=desc,
                    tags=tags,
                    location_matched=loc_hit,
                )
            )
        return candidates
    except Exception:
        return []


def _collect_openverse_candidates(
    query: str,
    exclude_urls: set[str] | None = None,
    location: str = "",
) -> list[MediaCandidate]:
    """Collect structured MediaCandidates from the keyless Openverse API (Tier 2)."""
    search_q = f"{location} {query}".strip() if location else query
    if not search_q:
        return []
    excl = exclude_urls or set()
    try:
        r = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": search_q, "page_size": 10},
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            timeout=8,
        )
        if not r.ok:
            return []
        candidates: list[MediaCandidate] = []
        for item in r.json().get("results") or []:
            url = item.get("url") or item.get("thumbnail")
            if not url or url in excl:
                continue
            thumb = item.get("thumbnail") or url
            raw_tags = item.get("tags") or []
            tags = ", ".join(
                t.get("name", "") if isinstance(t, dict) else str(t)
                for t in raw_tags
            ).strip(", ")
            title = str(item.get("title") or "")
            loc_hit = bool(location) and location.lower() in f"{title} {tags}".lower()
            candidates.append(
                MediaCandidate(
                    url=url,
                    thumb_url=thumb,
                    source_tier=2,
                    source_name="openverse",
                    media_type="image",
                    title=title,
                    tags=tags,
                    location_matched=loc_hit,
                )
            )
        return candidates
    except Exception:
        return []


def _collect_coverr_candidates(
    query: str,
    exclude_urls: set[str] | None = None,
    location: str = "",
) -> list[MediaCandidate]:
    """Collect structured video MediaCandidates from Coverr (gracefully skips if COVERR_API_KEY unset)."""
    api_key = os.getenv("COVERR_API_KEY", "").strip()
    if not api_key or not query:
        return []
    excl = exclude_urls or set()
    try:
        r = requests.get(
            "https://api.coverr.co/videos",
            params={"query": query, "page_size": 8},
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)",
            },
            timeout=8,
        )
        if not r.ok:
            return []
        candidates: list[MediaCandidate] = []
        for hit in r.json().get("hits") or r.json().get("videos") or []:
            urls = hit.get("urls") or {}
            mp4 = urls.get("mp4_download") or urls.get("mp4") or hit.get("mp4")
            thumb = hit.get("thumbnail") or hit.get("poster") or ""
            if not mp4 or mp4 in excl:
                continue
            tags_val = hit.get("tags") or ""
            tags = ", ".join(str(t) for t in tags_val) if isinstance(tags_val, list) else str(tags_val)
            title = str(hit.get("title") or "")
            loc_hit = bool(location) and location.lower() in f"{title} {tags}".lower()
            candidates.append(
                MediaCandidate(
                    url=mp4,
                    thumb_url=thumb or mp4,
                    source_tier=2,
                    source_name="coverr",
                    media_type="video",
                    title=title,
                    description=str(hit.get("description") or "")[:200],
                    tags=tags,
                    location_matched=loc_hit,
                )
            )
        return candidates
    except Exception:
        return []


def _fetch_wikimedia_images(
    query: str,
    positive_prompt: str = "",
    exclude_urls: set[str] | None = None,
    max_items: int = 1,
) -> list[str]:
    """Fetch free CC/public-domain photos from Wikimedia Commons (0 API key), ranked by SigLIP 2."""
    excl = exclude_urls or set()
    candidates = _collect_wikimedia_candidates(query, excl)
    prompt = positive_prompt or query
    return _rank_candidates_with_clip(candidates, prompt, excl, max_items=max_items)


def _split_vo_sentences(vo_text: str) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (vo_text or "").strip()) if s.strip()]
    return sents or [vo_text]


def _verify_media_asset(cand: MediaCandidate) -> bool:
    """Pre-verify that a winning image/video URL is downloadable and meets dimension/stream checks."""
    url = cand.url
    if not url:
        return False
    try:
        resp = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
        )
        if not resp.ok or not resp.content:
            return False
        if cand.media_type == "video" or _is_video_media(url):
            return len(resp.content) > 1024
        with Image.open(BytesIO(resp.content)) as im:
            im.load()
            return _validate_still_image(im)
    except Exception:
        return False


def _extract_visual_beats(story: dict) -> list[dict[str, str]]:
    """Normalize visual_beats into 3 {scene_description, search_query} dicts."""
    headline = (story.get("headline") or story.get("title") or "").strip()
    vo_sents = _split_vo_sentences(story.get("vo_text") or story.get("narration") or "")
    legacy_qs = _normalize_beat_queries(story)
    raw_beats = story.get("visual_beats") or []

    beats: list[dict[str, str]] = []
    for i in range(3):
        item = raw_beats[i] if i < len(raw_beats) and isinstance(raw_beats[i], dict) else {}
        scene = str(item.get("scene_description") or "").strip()
        query = str(item.get("search_query") or "").strip()
        if not scene:
            scene = f"{headline}. {vo_sents[min(i, len(vo_sents) - 1)]}".strip(". ")
        if not query:
            query = legacy_qs[min(i, len(legacy_qs) - 1)]
        beats.append({"scene_description": scene, "search_query": query})
    return beats


def _pool_and_rank_beat(
    query: str,
    pixabay_key: str,
    clip_prompt: str,
    seen_urls: set[str],
    location: str = "",
    story_text: str = "",
    selected_embs: list[np.ndarray] | None = None,
    tier: int = 2,
) -> list[tuple[MediaCandidate, np.ndarray | None]]:
    """
    Gather candidates strictly within the requested provenance tier:
      - tier=2: Wikimedia (location-scoped), NASA, Openverse, Pixabay Video, Coverr
      - tier=3: Pixabay Photos fallback
    Scores using SigLIP 2 + offline TF-IDF metadata + location specificity + Visual MMR.
    """
    if tier == 3:
        pool_cands = _collect_pixabay_photo_candidates(query, pixabay_key, seen_urls)
    else:
        wiki_query = f"{location} {query}".strip() if location else query
        with ThreadPoolExecutor(max_workers=5) as pool:
            f_wiki = pool.submit(_collect_wikimedia_candidates, wiki_query, seen_urls, bool(location))
            f_nasa = pool.submit(_collect_nasa_candidates, query, seen_urls, location)
            f_ov = pool.submit(_collect_openverse_candidates, query, seen_urls, location)
            f_pv = pool.submit(_collect_pixabay_candidates, query, pixabay_key, seen_urls)
            f_cov = pool.submit(_collect_coverr_candidates, query, seen_urls, location)
            wiki_cands = f_wiki.result()
            if not wiki_cands and location:
                wiki_cands = _collect_wikimedia_candidates(query, seen_urls, False)
            pool_cands = wiki_cands + f_nasa.result() + f_ov.result() + f_pv.result() + f_cov.result()

    return _score_and_rank_candidates(
        pool_cands,
        positive_prompt=clip_prompt,
        exclude_urls=seen_urls,
        max_items=1,
        location=location,
        story_text=story_text,
        selected_embs=selected_embs,
    )


def enrich_story_images(stories: list[dict], verify_assets: bool = True) -> list[list[str]]:
    """
    Build a pre-verified 3-beat visual set per story via strict 3-tier waterfall:
      Tier 1: Primary journalism (og:image / sister outlets, >= 600px, >= TIER1_MIN_VISUAL_SCORE).
      Tier 2: Documentary archives & motion clips (Wikimedia, NASA, Openverse, Pixabay Video, Coverr).
      Tier 3: Stock photo fallback (Pixabay Photos) only if Tiers 1 & 2 yield < 3 beats.
    Applies intra-story Visual MMR and locks 3 verified slots (reusing a verified asset
    from the same story if all tiers fall short of 3 distinct assets).
    """
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()
    episode_seen_urls: set[str] = set()
    all_images: list[list[str]] = []

    for story in stories:
        headline = (story.get("headline") or story.get("title") or "").strip()
        location = (story.get("location") or "").strip()
        story_text = f"{headline}. {story.get('vo_text') or story.get('narration') or ''}".strip()
        beats = _extract_visual_beats(story)
        story["visual_beats"] = beats
        story["broll_queries"] = [b["search_query"] for b in beats]

        raw_article_imgs = list(story.get("image_urls") or [])
        if story.get("image_url") and story["image_url"] not in raw_article_imgs:
            raw_article_imgs.insert(0, story["image_url"])

        if len(raw_article_imgs) < 3:
            urls_to_check = [story.get("canonical_url") or story.get("url")] + [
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

        # Tier 1: Validate & score lead journalism images against Beat 1 scene_description
        tier1_cands = [
            MediaCandidate(url=u, thumb_url=u, source_tier=1, source_name="primary_article", media_type="image", title=headline)
            for u in raw_article_imgs
        ]
        selected_cands: list[MediaCandidate] = []
        selected_embs: list[np.ndarray] = []

        t1_ranked = _score_and_rank_candidates(
            tier1_cands,
            positive_prompt=beats[0]["scene_description"],
            exclude_urls=episode_seen_urls,
            max_items=3,
            min_score=TIER1_MIN_VISUAL_SCORE,
            location=location,
            story_text=story_text,
            require_still_dims=True,
        )
        for cand, emb in t1_ranked:
            if len(selected_cands) >= 3:
                break
            if verify_assets and not _verify_media_asset(cand):
                continue
            selected_cands.append(cand)
            episode_seen_urls.add(cand.url)
            if emb is not None:
                selected_embs.append(emb)

        fallback_q = _fallback_beat_queries(headline)[0]
        # Tier 2 then Tier 3 for remaining beats (including Beat 1 if Tier 1 degraded)
        for tier in (2, 3):
            for beat_idx in range(len(selected_cands), 3):
                b_query = beats[beat_idx]["search_query"]
                scene_desc = beats[beat_idx]["scene_description"]
                picked = _pool_and_rank_beat(
                    b_query, pixabay_key, scene_desc, episode_seen_urls,
                    location=location, story_text=story_text, selected_embs=selected_embs, tier=tier,
                )
                if not picked and fallback_q != b_query:
                    picked = _pool_and_rank_beat(
                        fallback_q, pixabay_key, scene_desc, episode_seen_urls,
                        location=location, story_text=story_text, selected_embs=selected_embs, tier=tier,
                    )
                for cand, emb in picked:
                    if cand.url in episode_seen_urls:
                        continue
                    if verify_assets and not _verify_media_asset(cand):
                        continue
                    selected_cands.append(cand)
                    episode_seen_urls.add(cand.url)
                    if emb is not None:
                        selected_embs.append(emb)

        urls = [c.url for c in selected_cands[:3]]
        story["distinct_visual_count"] = len(set(urls))
        if urls:
            while len(urls) < 3:
                urls.append(urls[0])  # explicit verified reuse if all 3 tiers fall short
        all_images.append(urls)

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
) -> tuple[list[str], list[str], int]:
    """Re-fetch and SigLIP-2-rank visuals for Story N using new queries (0 LLM tokens)."""
    if not meta_path.exists():
        raise ValueError("script_meta.json not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stories = meta.get("stories") or []
    if story_num < 1 or story_num > len(stories):
        raise ValueError(f"Story {story_num} not found (valid: 1–{len(stories)}).")

    target = dict(stories[story_num - 1])
    headline = str(target.get("headline") or target.get("title") or "").strip()
    target["broll_queries"] = raw_queries
    target["image_urls"] = []
    norm_queries = _normalize_beat_queries(target)
    target["broll_queries"] = norm_queries
    # Rebuild visual_beats so _extract_visual_beats uses the user's new queries instead of stale beats
    new_beats = [
        {"scene_description": f"{headline}. {q}".strip(". "), "search_query": q}
        for q in norm_queries
    ]
    target["visual_beats"] = new_beats

    new_urls = enrich_story_images([target])[0]
    distinct_count = int(target.get("distinct_visual_count", len(set(new_urls))))
    stories[story_num - 1]["broll_queries"] = norm_queries
    stories[story_num - 1]["visual_beats"] = new_beats
    stories[story_num - 1]["image_urls"] = new_urls
    stories[story_num - 1]["distinct_visual_count"] = distinct_count
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if script_path.exists():
        patched, ok = patch_script_broll(
            script_path.read_text(encoding="utf-8"),
            story_num,
            distinct_count,
            norm_queries,
        )
        if ok:
            script_path.write_text(patched, encoding="utf-8")

    return norm_queries, new_urls, distinct_count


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
    cfg = types.GenerateContentConfig(
        temperature=0.25,
        response_mime_type="application/json",
        response_schema=SCRIPT_RESPONSE_SCHEMA,
    )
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
    stories = order_stories_for_lead_immediacy(stories)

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
            ai_item = ai_stories[idx]
            if ai_item.get("headline"):
                orig["headline"] = ai_item["headline"]
            source_quote = str(ai_item.get("source_quote") or "").strip()
            if source_quote:
                orig["source_quote"] = source_quote
                article_text = orig.get("content") or orig.get("summary") or ""
                ok, overlap = check_source_quote_overlap(source_quote, article_text)
                if not ok:
                    logger.warning(
                        f"Story {idx + 1} source_quote overlap low ({overlap:.2f}); verify at Gate 2."
                    )
            narration = str(ai_item.get("narration") or ai_item.get("vo_text") or "").strip()
            if narration:
                orig["vo_text"] = narration
                orig["narration"] = narration
            if ai_item.get("visual_beats"):
                orig["visual_beats"] = ai_item["visual_beats"]
                orig["broll_queries"] = [
                    str(b.get("search_query") or "").strip()
                    for b in ai_item["visual_beats"]
                    if isinstance(b, dict) and b.get("search_query")
                ]
            elif ai_item.get("broll_queries"):
                orig["broll_queries"] = ai_item["broll_queries"]
            elif ai_item.get("broll_query"):
                orig["broll_query"] = ai_item["broll_query"]
            orig["location"] = str(ai_item.get("location") or "").strip()

    logger.info("🖼️  Collecting & SigLIP-2-ranking pre-verified 3-beat visual sets...")
    story_images = enrich_story_images(stories, verify_assets=True)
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
        source_quote = re.sub(r"\s+", " ", str(orig.get("source_quote") or ai_item.get("source_quote") or "")).strip()
        vo_text = (
            orig.get("vo_text")
            or ai_item.get("narration")
            or ai_item.get("vo_text")
            or orig.get("lead_summary")
            or orig.get("one_line_pitch", "")
        ).strip()
        src_name = orig.get("source_name", "Unknown")
        t_start, t_end = time_slots[idx] if idx < len(time_slots) else ("0:00", "0:20")

        broll_qs = orig.get("broll_queries") or []
        broll_display = " · ".join(broll_qs)
        distinct_vis = int(orig.get("distinct_visual_count", len(set(story_images[idx]))))
        md_lines.extend([
            f"## [{t_start} - {t_end}] Story {idx + 1}: {headline}",
            f"*Source: {src_name}  |  Visuals: {distinct_vis}"
            + (f"  |  B-Roll: {broll_display}*" if broll_display else "*"),
        ])
        if source_quote:
            md_lines.append(f'> 📄 "{source_quote}"')
        md_lines.extend(["", vo_text, ""])

        story_entry = {
            "index": idx + 1,
            "headline": headline,
            "source_name": src_name,
            "source_quote": source_quote,
            "narration": vo_text,
            "vo_text": vo_text,
            "visual_beats": orig.get("visual_beats") or [],
            "broll_queries": broll_qs,
            "distinct_visual_count": distinct_vis,
            "image_urls": story_images[idx],
            "url": orig.get("canonical_url") or orig.get("url", ""),
        }
        if orig.get("published_at_utc"):
            story_entry["published_at_utc"] = orig["published_at_utc"]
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

    raw_ep_title = str(data.get("episode_title") or "").strip()
    if not raw_ep_title and enriched_stories:
        raw_ep_title = enriched_stories[0]["headline"]

    meta = {
        "generated_at": today_ist.isoformat(),
        "episode_title": raw_ep_title,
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
