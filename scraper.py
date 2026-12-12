"""
scraper.py — The Puddle Times
Stage 1: Multi-beat RSS & discovery feed fetching + parallel full-text extraction.

Loads feeds from feeds.yaml (anchor outlets + zero-key discovery feeds like
ReliefWeb and targeted Google News RSS queries), deduplicates against a rolling
7-day seen_urls.json cache, and automatically widens 24h -> 48h on thin days.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
import html as html_lib
import json
import logging
import re

import feedparser
import requests
import trafilatura
import yaml

logger = logging.getLogger(__name__)

FEEDS_CONFIG_FILE = Path("feeds.yaml")
SEEN_URLS_FILE = Path("seen_urls.json")
SEEN_TTL_DAYS = 7
FETCH_TIMEOUT = 10
FEED_TIMEOUT = 20
MAX_WORKERS = 12

# Structural non-story patterns (only unmistakable non-news items)
_NON_STORY_TITLE_RE = re.compile(
    r"^(?:corrections?|errata|clarifications?|crossword|horoscope|wordle|"
    r"live\s+updates?\s*:|podcast\s*:|newsletter\s*:|watch\s+live\s*:|"
    r"\d+\s+(?:grantmakers|grants|ways|tips|things|reasons)\b)|"
    r"(?:[-–—]\s*podcast\s*$|help\s+us\s+fund|charity\s+appeal|support\s+our\s+appeal|"
    r"in\s+this\s+week['’]s\s+newsletter|\bseries\s+wins\b|\bwins\s+[^.]{0,40}\b(?:award|prize|medal)\b)",
    re.IGNORECASE,
)
_NON_STORY_URL_RE = re.compile(
    r"/(?:crosswords?|puzzles?|horoscopes?|podcasts?|newsletters?|games?|shop|store|audio)/",
    re.IGNORECASE,
)


def clean_html_text(raw: str) -> str:
    """Strip HTML tags and unescape entities cleanly."""
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html_lib.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def canonicalize_url(url: str) -> str:
    """Strip common tracking query parameters for reliable URL deduplication."""
    if not url:
        return ""
    parsed = urlparse(url.strip())
    drop_prefixes = ("utm_", "fbclid", "gclid", "mc_", "ref", "ocid", "at_")
    kept_qs = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(drop_prefixes)
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        clean_path,
        "",
        urlencode(kept_qs),
        "",
    ))


def load_feeds_config(config_path: Path = FEEDS_CONFIG_FILE) -> list[dict]:
    """Load enabled anchor and discovery feeds from feeds.yaml."""
    if not config_path.exists():
        logger.warning(f"{config_path} not found; no feeds configured.")
        return []
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    feeds = []
    for section in ("anchor_feeds", "discovery_feeds"):
        for item in data.get(section, []) or []:
            if item.get("enabled", True):
                feeds.append(item)
    return feeds


def load_seen_urls(path: Path = SEEN_URLS_FILE, ttl_days: int = SEEN_TTL_DAYS) -> dict[str, str]:
    """Load rolling 7-day seen URLs map {canonical_url: iso_timestamp}."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cutoff = datetime.now(timezone.utc) - timedelta(days=ttl_days)
    pruned = {}
    for u, ts in raw.items():
        try:
            dt = datetime.fromisoformat(ts)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                pruned[u] = dt.isoformat()
        except Exception:
            continue
    return pruned


def save_seen_urls(seen: dict[str, str], urls: list[str], path: Path = SEEN_URLS_FILE) -> None:
    """Record newly surfaced URLs into the rolling 7-day cache."""
    now_iso = datetime.now(timezone.utc).isoformat()
    for u in urls:
        cu = canonicalize_url(u)
        if cu:
            seen[cu] = now_iso
    path.write_text(json.dumps(seen, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_html_images(html: str, base_url: str, max_images: int = 5) -> list[str]:
    """Extract clean article image URLs (og:image, twitter:image, and <figure>/<article> <img> tags)."""
    candidates = []
    meta_patterns = [
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
        r'<meta[^>]+name=["\']twitter:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']twitter:image["\']',
    ]
    for pat in meta_patterns:
        for m in re.findall(pat, html, flags=re.IGNORECASE):
            candidates.append(urljoin(base_url, m.strip()))

    # Restrict body image scraping strictly to <figure> and <article> blocks so
    # sidebar/footer "Related Articles" thumbnails are not pulled in.
    scoped_blocks = re.findall(r"<figure\b[^>]*>(.*?)</figure>", html, flags=re.IGNORECASE | re.DOTALL)
    if not scoped_blocks:
        scoped_blocks = re.findall(r"<article\b[^>]*>(.*?)</article>", html, flags=re.IGNORECASE | re.DOTALL)
    for block in scoped_blocks:
        # Strip nested <aside> / related-links blocks inside <article>
        cleaned_block = re.sub(
            r"<(?:aside|nav|footer)\b[^>]*>.*?</(?:aside|nav|footer)>",
            " ",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )
        for m in re.findall(r'<img[^>]+(?:data-src|src)=["\']([^"\']+)["\']', cleaned_block, flags=re.IGNORECASE):
            candidates.append(urljoin(base_url, m.strip()))

    skip_tokens = (
        "logo", "icon", "avatar", "favicon", "sprite",
        "pixel", "1x1", "badge", "emoji", "ads", "googleusercontent",
        "placeholder", "lazyload", "spacer", "author", "newsletter",
    )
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


def _is_safe_http_url(url: str) -> bool:
    """Allow only public http/https URLs before making outbound fetches."""
    import ipaddress
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


def fetch_article_data(url: str) -> tuple[str, Optional[str], list[str], Optional[datetime]]:
    """
    Fetch clean full article text, candidate image URLs, and optional publish date
    in one HTTP request.
    Returns (resolved_url, extracted_text, image_urls, published_dt).
    """
    if not _is_safe_http_url(url):
        return url, None, [], None
    try:
        response = requests.get(
            url,
            timeout=FETCH_TIMEOUT,
            allow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ThePuddleTimes/1.0)"},
        )
        response.raise_for_status()
        resolved_url = response.url or url
        html = response.text
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
            fast=True,
        )
        if not text or len(text.strip()) < 150:
            extra_parts = [text.strip()] if text else []
            for pat in (
                r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']',
                r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']',
            ):
                m = re.search(pat, html, flags=re.IGNORECASE)
                if m:
                    desc = clean_html_text(m.group(1))
                    if desc and desc not in extra_parts:
                        extra_parts.append(desc)
            for cap in re.findall(r'<figcaption[^>]*>(.*?)</figcaption>', html, flags=re.IGNORECASE | re.DOTALL)[:3]:
                c_txt = clean_html_text(cap)
                if len(c_txt) >= 20 and c_txt not in extra_parts:
                    extra_parts.append(c_txt)
            combined = "\n".join(p for p in extra_parts if p).strip()
            if len(combined) > len((text or "").strip()):
                text = combined
        pub_dt: Optional[datetime] = None
        try:
            meta = trafilatura.extract_metadata(html)
            if meta and meta.date:
                pub_dt = datetime.fromisoformat(meta.date[:10]).replace(tzinfo=timezone.utc)
        except Exception:
            pass
        images = _extract_html_images(html, resolved_url)
        return resolved_url, text, images, pub_dt
    except Exception as e:
        logger.debug(f"Could not fetch article {url}: {e}")
        return url, None, [], None


def _parse_entry_dt(entry) -> datetime:
    for attr in ("published_parsed", "updated_parsed"):
        val = getattr(entry, attr, None)
        if val:
            return datetime(*val[:6], tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def _extract_rss_images(entry, raw_summary: str) -> list[str]:
    rss_images = []
    for mc in getattr(entry, "media_content", None) or []:
        if mc.get("url"):
            rss_images.append(mc["url"])
    for mt in getattr(entry, "media_thumbnail", None) or []:
        if mt.get("url"):
            rss_images.append(mt["url"])
    for link in getattr(entry, "links", None) or []:
        if link.get("type", "").startswith("image/") and link.get("href"):
            rss_images.append(link["href"])
    if raw_summary:
        for m in re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', raw_summary):
            rss_images.append(m)
    return rss_images


def _is_structural_non_story(title: str, url: str, text: str) -> bool:
    if not title or len(title) < 12:
        return True
    if _NON_STORY_TITLE_RE.search(title) or _NON_STORY_TITLE_RE.search(text[:250]):
        return True
    if _NON_STORY_URL_RE.search(url) or "/newsletters/" in url.lower():
        return True
    if "news.google.com" in url.lower() and len(text.strip()) < 180:
        return True
    if len(text.strip()) < 100:
        return True
    return False


def _scrape_html_index(
    feed_meta: dict,
    seen_urls: dict[str, str],
) -> list[dict]:
    """Extract article links + titles directly from an HTML section/topic page."""
    stubs = []
    try:
        base_url = feed_meta["url"]
        resp = requests.get(
            base_url,
            timeout=FEED_TIMEOUT,
            headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
        )
        resp.raise_for_status()
        base_host = urlparse(base_url).netloc.lower()
        url_pat = re.compile(feed_meta["url_pattern"]) if feed_meta.get("url_pattern") else None
        skip_paths = ("/tag/", "/category/", "/author/", "/about", "/contact", "/login", "/subscribe")

        seen_links = set()
        max_items = int(feed_meta.get("max_items", 20))
        for href, inner in re.findall(
            r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            resp.text,
            flags=re.IGNORECASE | re.DOTALL,
        ):
            full_url = urljoin(base_url, href.strip())
            parsed = urlparse(full_url)
            if parsed.netloc.lower() != base_host or parsed.scheme not in ("http", "https"):
                continue
            if any(sp in parsed.path.lower() for sp in skip_paths):
                continue
            if url_pat and not url_pat.search(parsed.path):
                continue

            title = clean_html_text(inner)
            if len(title) < 20 or len(title) > 200:
                continue
            cu = canonicalize_url(full_url)
            if cu in seen_urls or cu in seen_links:
                continue
            seen_links.add(cu)

            stubs.append({
                "title": title,
                "url": full_url,
                "summary": "",
                "rss_images": [],
                "published_at": None,  # checked via article metadata in _hydrate_stub
                "source_name": feed_meta["name"],
                "beat": feed_meta.get("beat", "general"),
                "is_discovery": bool(feed_meta.get("is_discovery", False)),
            })
            if len(stubs) >= max_items:
                break

        logger.info(f"✓ {feed_meta['name']} (HTML): {len(stubs)} candidate links")
    except Exception as e:
        logger.error(f"✗ Failed to parse HTML index {feed_meta['name']}: {e}")
    return stubs


def _scrape_feed_entries(
    feed_meta: dict,
    cutoff: datetime,
    seen_urls: dict[str, str],
) -> list[dict]:
    """Fetch and parse RSS metadata (or HTML section page) for one feed."""
    if feed_meta.get("type") == "html":
        return _scrape_html_index(feed_meta, seen_urls)

    stubs = []
    try:
        resp = requests.get(
            feed_meta["url"],
            timeout=FEED_TIMEOUT,
            headers={
                "User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)",
                "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
            },
        )
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
        if feed.bozo and not feed.entries:
            logger.warning(f"Feed parse error for {feed_meta['name']}: {feed.bozo_exception}")
            return []

        max_items = int(feed_meta.get("max_items", 30))
        for entry in feed.entries[:max_items]:
            published_dt = _parse_entry_dt(entry)
            if published_dt < cutoff:
                continue

            title = clean_html_text(entry.get("title", ""))
            url = entry.get("link", "").strip()
            if not url or not title:
                continue

            if canonicalize_url(url) in seen_urls:
                continue

            raw_summary = entry.get("summary", entry.get("description", ""))
            summary = clean_html_text(raw_summary)

            # For Google News / aggregator feeds, extract actual publisher name if present
            source_name = feed_meta["name"]
            if feed_meta.get("is_discovery"):
                src_obj = entry.get("source")
                if isinstance(src_obj, dict) and src_obj.get("title"):
                    source_name = src_obj["title"].strip()
                elif " - " in title and "news.google.com" in feed_meta["url"]:
                    parts = title.rsplit(" - ", 1)
                    if len(parts[1]) <= 45:
                        title, source_name = parts[0].strip(), parts[1].strip()

            stubs.append({
                "title": title,
                "url": url,
                "summary": summary,
                "rss_images": _extract_rss_images(entry, raw_summary),
                "published_at": published_dt.isoformat(),
                "source_name": source_name,
                "beat": feed_meta.get("beat", "general"),
                "is_discovery": bool(feed_meta.get("is_discovery", False)),
            })

        logger.info(f"✓ {feed_meta['name']}: {len(stubs)} candidate entries")
    except Exception as e:
        logger.error(f"✗ Failed to parse feed {feed_meta['name']}: {e}")
    return stubs


def _hydrate_stub(
    stub: dict,
    seen_urls: dict[str, str],
    cutoff: Optional[datetime] = None,
) -> Optional[dict]:
    """Fetch full article text & images for a single RSS/HTML stub."""
    resolved_url, full_text, html_images, meta_dt = fetch_article_data(stub["url"])
    canon = canonicalize_url(resolved_url)
    if canon in seen_urls:
        return None

    published_at = stub["published_at"]
    if published_at is None:
        if meta_dt and cutoff and meta_dt < cutoff:
            return None
        published_at = (meta_dt or datetime.now(timezone.utc)).isoformat()

    content = (full_text or stub["summary"] or "").strip()
    if _is_structural_non_story(stub["title"], resolved_url, f"{stub['summary']} {content}"):
        return None

    image_urls = []
    seen_img = set()
    for u in stub["rss_images"] + html_images:
        if u and u.startswith(("http://", "https://")) and u not in seen_img:
            seen_img.add(u)
            image_urls.append(u)
        if len(image_urls) >= 5:
            break

    return {
        "title": stub["title"],
        "url": resolved_url,
        "summary": stub["summary"],
        "content": content,
        "image_url": image_urls[0] if image_urls else None,
        "image_urls": image_urls,
        "published_at": published_at,
        "source_name": stub["source_name"],
        "beat": stub["beat"],
        "is_discovery": stub["is_discovery"],
        "score": None,
        "score_breakdown": None,
    }


def scrape_all(
    timeframe_hours: int = 24,
    min_articles: int = 20,
    use_seen_cache: bool = True,
) -> list[dict]:
    """
    Scrape all enabled feeds in feeds.yaml with parallel full-text extraction.
    Automatically widens 24h -> 48h if fewer than min_articles survive.
    """
    feeds = load_feeds_config()
    if not feeds:
        return []

    seen_urls = load_seen_urls() if use_seen_cache else {}

    def _run_window(hours: int) -> list[dict]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        stubs = []
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(feeds))) as pool:
            futs = [pool.submit(_scrape_feed_entries, f, cutoff, seen_urls) for f in feeds]
            for fut in as_completed(futs):
                stubs.extend(fut.result())

        # Deduplicate raw URLs before hydrating full HTML
        unique_stubs = []
        seen_batch = set()
        for s in stubs:
            cu = canonicalize_url(s["url"])
            if cu not in seen_batch:
                seen_batch.add(cu)
                unique_stubs.append(s)

        articles = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(_hydrate_stub, s, seen_urls, cutoff) for s in unique_stubs]
            for fut in as_completed(futs):
                art = fut.result()
                if art is not None:
                    articles.append(art)
        return articles

    articles = _run_window(timeframe_hours)
    if len(articles) < min_articles and timeframe_hours < 48:
        logger.info(
            f"Thin news day ({len(articles)} < {min_articles}); "
            "widening scrape window from 24h to 48h..."
        )
        articles = _run_window(48)

    logger.info(f"Total full-text articles ready: {len(articles)}")
    return articles
