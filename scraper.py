"""
scraper.py — The Puddle Times
Stage 1: RSS feed fetching and article text extraction.

Fetches articles published in the last 24 hours from curated feeds, including
global science, news wires, and dedicated environmental justice/Global South sources.
Extracts clean full text using trafilatura.
"""

import feedparser
import trafilatura
import requests
import logging
import re
from datetime import datetime, timezone, timedelta
from typing import Optional
from urllib.parse import urljoin

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  Curated Climate & Environment RSS Feeds
#  Including dedicated Global South & Environmental Justice sources
# ─────────────────────────────────────────────
RSS_FEEDS = [
    # Global South, Environmental Justice, & Frontline Focus
    {"name": "Climate Home News",             "url": "https://www.climatechangenews.com/feed/", "authority": 92},
    {"name": "Grist – Environmental Justice", "url": "https://grist.org/justice/feed/", "authority": 89},
    {"name": "The New Humanitarian",          "url": "https://www.thenewhumanitarian.org/rss/all.xml", "authority": 88},
    {"name": "Indigenous Env Network",        "url": "https://www.ienearth.org/feed/", "authority": 85},
    {"name": "Mongabay",                      "url": "https://news.mongabay.com/feed/", "authority": 88},

    # Science & Earth Data
    {"name": "Nature – Climate Change",       "url": "https://www.nature.com/nclimate.rss", "authority": 98},
    {"name": "Science – Environment",         "url": "https://www.science.org/rss/news_current.xml", "authority": 97},
    {"name": "Carbon Brief",                  "url": "https://www.carbonbrief.org/feed", "authority": 95},
    {"name": "NASA Earth News",               "url": "https://www.nasa.gov/rss/dyn/earth.rss", "authority": 96},
    {"name": "NOAA News",                     "url": "https://www.noaa.gov/media-releases.rss", "authority": 95},

    # News Wires & Investigative Outlets
    {"name": "Reuters – Environment",         "url": "https://feeds.reuters.com/reuters/environment", "authority": 92},
    {"name": "AP – Climate",                  "url": "https://rsshub.app/apnews/topics/climate-and-environment", "authority": 91},
    {"name": "The Guardian – Environment",    "url": "https://www.theguardian.com/environment/rss", "authority": 90},
    {"name": "Inside Climate News",           "url": "https://insideclimatenews.org/feed/", "authority": 90},
    {"name": "Yale Environment 360",          "url": "https://e360.yale.edu/feed", "authority": 93},
    {"name": "DeSmog",                        "url": "https://www.desmog.com/feed/", "authority": 85},
]

FETCH_TIMEOUT = 10  # seconds


def _extract_html_images(html: str, base_url: str, max_images: int = 5) -> list[str]:
    """Extract clean article image URLs (og:image, twitter:image, and body <img> tags)."""
    candidates = []
    # 1. Meta hero images first
    meta_patterns = [
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
        r'<meta[^>]+name=["\']twitter:image["\'][^>]+content=["\']([^"\']+)["\']',
    ]
    for pat in meta_patterns:
        for m in re.findall(pat, html, flags=re.IGNORECASE):
            candidates.append(urljoin(base_url, m.strip()))

    # 2. Body <img> tags
    for m in re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, flags=re.IGNORECASE):
        candidates.append(urljoin(base_url, m.strip()))

    # Filter out icons, sprites, data URIs, SVGs, and duplicates
    skip_tokens = ("logo", "icon", "avatar", "favicon", "sprite", "pixel", "1x1", "badge", "emoji", "ads")
    clean = []
    seen = set()
    for u in candidates:
        low = u.lower()
        if not u.startswith(("http://", "https://")):
            continue
        if low.endswith(".svg") or ".svg?" in low or "data:image" in low:
            continue
        if any(tok in low for tok in skip_tokens):
            continue
        if u not in seen:
            seen.add(u)
            clean.append(u)
        if len(clean) >= max_images:
            break
    return clean


def fetch_article_data(url: str) -> tuple[Optional[str], list[str]]:
    """Fetch clean article text and candidate image URLs in a single HTTP request."""
    try:
        response = requests.get(url, timeout=FETCH_TIMEOUT, headers={
            "User-Agent": "ThePuddleTimes/1.0 (climate news aggregator)"
        })
        response.raise_for_status()
        html = response.text
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
        )
        html_images = _extract_html_images(html, url)
        return text, html_images
    except Exception as e:
        logger.warning(f"Could not fetch full text from {url}: {e}")
        return None, []


def fetch_full_text(url: str) -> Optional[str]:
    """Extract clean article text from a URL using trafilatura."""
    text, _ = fetch_article_data(url)
    return text


def scrape_feed(feed_meta: dict, timeframe_hours: int = 24) -> list[dict]:
    """
    Parse a single RSS feed and return articles published within the timeframe.
    """
    articles = []
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=timeframe_hours)

    try:
        parsed = feedparser.parse(feed_meta["url"])

        for entry in parsed.entries:
            title = entry.get("title", "").strip()
            url = entry.get("link", "").strip()
            summary = entry.get("summary", entry.get("description", "")).strip()

            # Normalise published date to timezone-aware datetime
            published_dt = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                try:
                    published_dt = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                except ValueError:
                    pass

            # If no date is parseable, fallback to current time to avoid skipping
            if not published_dt:
                published_dt = now

            # Strict timeframe filter
            if published_dt < cutoff:
                continue

            if not title or not url:
                continue

            # Extract all candidate image URLs from RSS metadata + article HTML
            rss_images = []
            if "media_content" in entry and entry.media_content:
                for mc in entry.media_content:
                    if mc.get("url"):
                        rss_images.append(mc["url"])
            if "media_thumbnail" in entry and entry.media_thumbnail:
                for mt in entry.media_thumbnail:
                    if mt.get("url"):
                        rss_images.append(mt["url"])
            if "links" in entry:
                for link in entry.links:
                    if link.get("type", "").startswith("image/") and link.get("href"):
                        rss_images.append(link["href"])
            if summary:
                for m in re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', summary):
                    rss_images.append(m)

            full_text, html_images = fetch_article_data(url)
            content = full_text or summary  # Fallback to RSS summary

            image_urls = []
            seen_urls = set()
            for u in rss_images + html_images:
                if u and u.startswith(("http://", "https://")) and u not in seen_urls:
                    seen_urls.add(u)
                    image_urls.append(u)
                if len(image_urls) >= 5:
                    break
            image_url = image_urls[0] if image_urls else None

            articles.append({
                "title": title,
                "url": url,
                "summary": summary,
                "content": content,
                "image_url": image_url,
                "image_urls": image_urls,
                "published_at": published_dt.isoformat(),
                "source_name": feed_meta["name"],
                "source_authority": feed_meta["authority"],
                "score": None,
                "score_breakdown": None,
            })

        logger.info(f"✓ {feed_meta['name']}: found {len(articles)} articles from last {timeframe_hours}h")

    except Exception as e:
        logger.error(f"✗ Failed to scrape {feed_meta['name']}: {e}")

    return articles


def scrape_all(timeframe_hours: int = 24) -> list[dict]:
    """
    Scrape all configured RSS feeds and return articles from the last 24h.
    """
    all_articles = []
    for feed_meta in RSS_FEEDS:
        articles = scrape_feed(feed_meta, timeframe_hours=timeframe_hours)
        all_articles.extend(articles)

    logger.info(f"Total articles fetched in the last {timeframe_hours}h: {len(all_articles)}")
    return all_articles
