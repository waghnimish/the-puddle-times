"""
ingest.py — The Puddle Times
Stage 1 Orchestrator: Scrape → Deduplicate → Score → Output

Usage:
  python ingest.py              # Run once immediately
  python ingest.py --schedule   # Run daily at INGEST_SCHEDULE_TIME from .env
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import schedule
from dotenv import load_dotenv

from scraper import scrape_all
from deduplicator import deduplicate
from scorer import score_all

# ─────────────────────────────────────────────
#  Logging setup
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ingest.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

OUTPUT_FILE = Path("candidates.json")


def run_pipeline() -> None:
    """
    Execute the full Stage 1 pipeline:
      1. Scrape all RSS feeds
      2. Deduplicate near-identical stories
      3. Score with Gemini
      4. Write top-N to candidates.json
    """
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "")
    top_n = int(os.getenv("TOP_N_CANDIDATES", "10"))
    dedup_threshold = int(os.getenv("DEDUP_THRESHOLD", "80"))

    if not api_key or api_key == "your_gemini_api_key_here":
        logger.error(
            "GEMINI_API_KEY is not set. "
            "Copy .env.example → .env and add your key from https://aistudio.google.com/apikey"
        )
        return

    run_start = datetime.now(timezone.utc)
    logger.info("=" * 60)
    logger.info(f"🌊 The Puddle Times — Ingest Pipeline Starting")
    logger.info(f"   Run time : {run_start.isoformat()}")
    logger.info(f"   Top N    : {top_n}")
    logger.info(f"   Dedup    : {dedup_threshold}% similarity threshold")
    logger.info("=" * 60)

    # ── Stage 1a: Scrape ──────────────────────────────────────────
    logger.info("\n📡 STAGE 1A — Scraping RSS feeds (last 24 hours)...")
    articles = scrape_all()
    logger.info(f"   Raw articles fetched: {len(articles)}")

    if not articles:
        logger.warning("No articles fetched. Check your internet connection or RSS feeds.")
        return

    # ── Stage 1b: Deduplicate ─────────────────────────────────────
    logger.info("\n🔁 STAGE 1B — Deduplicating stories...")
    articles = deduplicate(articles, threshold=dedup_threshold)

    # ── Stage 1c: Score ───────────────────────────────────────────
    logger.info(f"\n🤖 STAGE 1C — Scoring {len(articles)} articles with Gemini...")
    articles = score_all(articles, api_key=api_key)

    # ── Output ────────────────────────────────────────────────────
    top_candidates = articles[:top_n]

    output = {
        "generated_at": run_start.isoformat(),
        "total_scraped": len(articles),
        "top_n": top_n,
        "candidates": top_candidates,
    }

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    logger.info("\n" + "=" * 60)
    logger.info(f"✅ Pipeline complete! Top {top_n} candidates saved to {OUTPUT_FILE}")
    logger.info("\n📋 LEADERBOARD:")
    for i, c in enumerate(top_candidates, 1):
        logger.info(f"   {i:>2}. [{c['score']:>3}/100] {c['title'][:65]}")
        logger.info(f"       Source: {c['source_name']}")
        logger.info(f"       Pitch:  {c.get('one_line_pitch', '')}")
    logger.info("=" * 60)
    logger.info("\n👆 Open candidates.json and pick your top 5 stories (Gate 1).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The Puddle Times — Stage 1 Ingest & Score Engine"
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run on a daily schedule instead of once. Set time with INGEST_SCHEDULE_TIME in .env",
    )
    args = parser.parse_args()

    if args.schedule:
        load_dotenv()
        run_time = os.getenv("INGEST_SCHEDULE_TIME", "07:00")
        logger.info(f"⏰ Scheduler mode: pipeline will run daily at {run_time}")
        logger.info("   Press Ctrl+C to stop.\n")

        # Run once immediately on start, then schedule
        run_pipeline()
        schedule.every().day.at(run_time).do(run_pipeline)

        while True:
            schedule.run_pending()
            time.sleep(30)
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
