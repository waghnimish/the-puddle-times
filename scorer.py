"""
scorer.py — The Puddle Times
Stage 1: Gemini-powered 100-point impact scoring for climate articles.

Uses the google-genai (Interactions API) SDK to score each article on
5 dimensions defined in the channel spec, returning structured JSON scores
and a brief editorial rationale for each story.
"""

import json
import logging
import re
import textwrap
import time
from pathlib import Path

from google import genai
from google.genai import types

GEMINI_MODEL = "gemini-flash-lite-latest"

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────
FEEDBACK_FILE = Path("feedback.json")

SYSTEM_PROMPT = textwrap.dedent("""
    You are an editorial scoring engine for "The Puddle Times" (climate & environment video news).
    
    CRITICAL RULE: The story must be directly related to climate, ecology, energy, or environmental justice.
    If there is no direct ecological connection, score it 0.
    
    EDITORIAL LENS:
    - Prioritize: systemic critique (fossil lobbying, regulatory failure, corporate greenwashing), policy/structural accountability, collective responses (community organizing, indigenous stewardship, labor-climate alliances), and underreported Global South perspectives.
    - Deprioritize: uncritical corporate techno-fixes, market-led solutions, or framing climate action solely around individual consumer choices.
    - Ground the analysis in facts and policy, avoiding preachy or dogmatic slogans.

    Score out of 100 on these dimensions:
    1. scale_reach (0–25): Geographic/ecosystem scale. Global/regional > local.
    2. scientific_urgency (0–25): Severity of climate/ecological threats or data.
    3. actionability (0–20): Focus on policy, structural reform, or community organizing.
    4. human_impact (0–15): Direct human suffering, biodiversity loss, or environmental inequality.
    5. source_authority (0–15): Source credibility and independence.

    Return ONLY JSON:
    {
      "scale_reach": <int 0-25>,
      "scientific_urgency": <int 0-25>,
      "actionability": <int 0-20>,
      "human_impact": <int 0-15>,
      "source_authority": <int 0-15>,
      "rationale": "<1-2 sentence objective explanation of the score>",
      "one_line_pitch": "<journalistic, fact-focused ≤10-word hook for the video script>"
    }
""").strip()


def load_feedback(n: int = 20) -> str:
    """
    Load the most recent N feedback entries and format them as few-shot
    examples to inject into the scoring prompt.
    Returns an empty string if no feedback exists yet.
    """
    if not FEEDBACK_FILE.exists():
        return ""

    try:
        data = json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
        entries = data.get("feedback", [])
    except Exception:
        return ""

    if not entries:
        return ""

    # Take the most recent N entries
    recent = entries[-n:]

    lines = [
        "\n\nEDITORIAL MEMORY (learned from past Gate 1 selections — apply these preferences):"
    ]
    for entry in recent:
        decision = "✅ APPROVED" if entry.get("approved") else "❌ REJECTED"
        fb = entry.get("feedback", "").strip()
        lines.append(
            f"  {decision}: \"{entry['title'][:80]}\" (score: {entry['score']}/100)"
            + (f"\n    Editor note: {fb}" if fb else "")
        )

    lines.append(
        "\nUse the above examples to calibrate your scores to match the editor's taste."
    )
    return "\n".join(lines)


def _build_prompt(article: dict) -> str:
    content_snippet = (article.get("content") or article.get("summary") or "")[:800]
    return textwrap.dedent(f"""
        Title: {article['title']}
        Source: {article['source_name']} (Authority: {article['source_authority']})
        Content: {content_snippet}
    """).strip()


def _parse_score(raw: str) -> dict | None:
    """Extract JSON from Gemini's response, stripping markdown fences if present."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(f"Could not parse score JSON: {raw[:200]}")
        return None


def score_article(article: dict, client: genai.Client) -> dict:
    """
    Score a single article using Gemini.
    Returns the article dict enriched with 'score' and 'score_breakdown'.
    """
    prompt = _build_prompt(article)
    feedback_context = load_feedback()
    system = SYSTEM_PROMPT + feedback_context

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[system, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw = response.text
        parsed = _parse_score(raw)

        if parsed:
            computed_total = (
                parsed.get("scale_reach", 0) +
                parsed.get("scientific_urgency", 0) +
                parsed.get("actionability", 0) +
                parsed.get("human_impact", 0) +
                parsed.get("source_authority", 0)
            )
            article["score"] = computed_total
            article["score_breakdown"] = {
                "scale_reach":        parsed.get("scale_reach"),
                "scientific_urgency": parsed.get("scientific_urgency"),
                "actionability":      parsed.get("actionability"),
                "human_impact":       parsed.get("human_impact"),
                "source_authority":   parsed.get("source_authority"),
            }
            article["rationale"] = parsed.get("rationale", "")
            article["one_line_pitch"] = parsed.get("one_line_pitch", "")
        else:
            article["score"] = 0
            article["score_breakdown"] = {}
            article["rationale"] = "Scoring failed — could not parse JSON."
            article["one_line_pitch"] = ""

    except Exception as e:
        logger.error(f"Gemini scoring error for '{article['title']}': {e}")
        article["score"] = 0
        article["score_breakdown"] = {}
        article["rationale"] = f"Error: {e}"
        article["one_line_pitch"] = ""

    return article


def score_all(articles: list[dict], api_key: str, rate_limit_delay: float = 4.5) -> list[dict]:
    """
    Score all articles using Gemini. Returns articles sorted by score descending.

    Args:
        articles:          List of article dicts.
        api_key:           Gemini API key.
        rate_limit_delay:  Seconds to wait between API calls (default 1s).
    """
    client = genai.Client(api_key=api_key)

    scored = []
    total = len(articles)

    for i, article in enumerate(articles, 1):
        logger.info(f"Scoring [{i}/{total}]: {article['title'][:70]}...")
        scored_article = score_article(article, client)
        scored.append(scored_article)

        if i < total:
            time.sleep(rate_limit_delay)

    scored.sort(key=lambda a: a.get("score", 0), reverse=True)
    logger.info(f"Scoring complete. Top score: {scored[0]['score'] if scored else 'N/A'}/100")
    return scored
