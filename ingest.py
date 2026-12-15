"""
ingest.py — The Puddle Times
Stage 1 Orchestrator (0 Gemini API calls):
  Scrape (feeds.yaml) -> Two-Layer Event Dedup -> Offline ML + LinUCB Score -> Top-10 Slate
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

from deduplicator import deduplicate
from scorer import score_all, select_top_slate
from scraper import scrape_all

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
    """Execute Stage 1 offline pipeline with 0 Gemini calls."""
    load_dotenv()
    top_n = int(os.getenv("TOP_N_CANDIDATES", "10"))
    dedup_threshold = int(os.getenv("DEDUP_THRESHOLD", "80"))

    run_start = datetime.now(timezone.utc)
    logger.info("=" * 64)
    logger.info("🌊 The Puddle Times — Stage 1 Ingest (0 Gemini calls)")
    logger.info(f"   Run time : {run_start.isoformat()}")
    logger.info(f"   Top N    : {top_n}")
    logger.info("=" * 64)

    # Stage 1a: Scrape full text from feeds.yaml
    logger.info("\n📡 STAGE 1A — Scraping anchor & discovery feeds...")
    articles = scrape_all(timeframe_hours=24, min_articles=20, use_seen_cache=True)
    if not articles:
        logger.warning("No articles fetched. Check internet connection or feeds.yaml.")
        return

    # Stage 1b: Two-layer event deduplication
    logger.info("\n🔁 STAGE 1B — Event clustering & deduplication...")
    unique_events = deduplicate(articles, lexical_threshold=dedup_threshold)

    # Stage 1c: Offline ML + LinUCB Bandit scoring
    logger.info(f"\n🧠 STAGE 1C — Scoring {len(unique_events)} unique events offline...")
    scored = score_all(unique_events)

    # Stage 1d: Two-Pass Top-10 slate selection
    top_candidates = select_top_slate(scored, top_n=top_n, max_per_outlet=2)

    # Thin climate-day safeguard: widen scrape window to 48h if < 5 qualifying climate stories
    if len(top_candidates) < 5:
        logger.info(f"\n⚠️  Only {len(top_candidates)} qualifying climate stories in 24h; widening to 48h...")
        articles_48 = scrape_all(timeframe_hours=48, min_articles=20, use_seen_cache=True)
        if len(articles_48) > len(articles):
            articles = articles_48
            unique_events = deduplicate(articles, lexical_threshold=dedup_threshold)
            scored = score_all(unique_events)
            top_candidates = select_top_slate(scored, top_n=top_n, max_per_outlet=2)

    output = {
        "generated_at": run_start.isoformat(),
        "total_scraped": len(articles),
        "unique_events": len(unique_events),
        "top_n": len(top_candidates),
        "candidates": top_candidates,
    }
    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("\n" + "=" * 64)
    logger.info(f"✅ Stage 1 complete! Top {len(top_candidates)} slate saved to {OUTPUT_FILE}")
    logger.info("\n📋 GATE 1 SLATE:")
    for i, c in enumerate(top_candidates, 1):
        logger.info(
            f"   {i:>2}. [{c['score']:>3}/100] [{c.get('pillar_label', '')}] "
            f"{c['title'][:65]}"
        )
        logger.info(f"       Source: {c['source_name']}  |  Scale: {c.get('scale_mode', '')}")
        if c.get("lead_summary"):
            logger.info(f"       Lead:   {c['lead_summary'][:110]}")
    logger.info("=" * 64)
    logger.info("\n👆 Run `python gate1.py` to pick your top 5 stories.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The Puddle Times — Stage 1 Offline Ingest & Score Engine"
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run daily at INGEST_SCHEDULE_TIME from .env",
    )
    args = parser.parse_args()

    if args.schedule:
        load_dotenv()
        run_time = os.getenv("INGEST_SCHEDULE_TIME", "07:00")
        logger.info(f"⏰ Scheduler mode: pipeline will run daily at {run_time}")
        run_pipeline()
        schedule.every().day.at(run_time).do(run_pipeline)
        while True:
            schedule.run_pending()
            time.sleep(30)
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
