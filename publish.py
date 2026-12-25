"""
publish.py — The Puddle Times
Stage 4: Metadata Synthesis & Multi-Platform Publisher

Supports:
  - --dry-run          Preview title, description, tags, and <=120s video checks
  - --target youtube   Direct YouTube Shorts upload via YouTube Data API v3
  - --target instagram Native Instagram Reels upload via Meta Graph API v21.0
  - --target facebook  Native Facebook Reels upload via Meta Graph API v21.0 (/video_reels)
  - --target all       Upload once to Cloudflare R2 + publish across YT, IG & FB with
                       per-platform checkpointing (`output/publish_receipt.json`)
  - --target postiz    Unified media-center upload via self-hosted Postiz REST API

Usage:
    uv run python publish.py --dry-run
    uv run python publish.py --target youtube --privacy private
    uv run python publish.py --target all --privacy public
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

from r2_sync import cleanup_daily, upload_file_to_r2
from scraper import canonicalize_url, clean_publisher_name, is_wrapper_url, load_seen_urls, save_seen_urls

MAX_YOUTUBE_TITLE_CHARS = 70
INTRO_DURATION_SEC = float(os.environ.get("INTRO_DURATION_SEC", "1.8"))
STORY_BOUNDARY_PAUSE_MS = int(os.environ.get("STORY_BOUNDARY_PAUSE_MS", "400"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
META_FILE = Path("script_meta.json")
CANDIDATES_FILE = Path("candidates.json")
VIDEO_FILE = Path("output/daily_digest.mp4")
RENDER_META_FILE = Path("output/render_meta.json")
RECEIPT_FILE = Path("output/publish_receipt.json")
CLIENT_SECRETS_FILE = Path("client_secrets.json")
YOUTUBE_TOKEN_FILE = Path("youtube_token.json")
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def now_ist() -> datetime:
    return datetime.now(IST)


def probe_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_publish_receipt(video_sha: str, receipt_path: Path | None = None) -> dict:
    receipt_path = receipt_path or RECEIPT_FILE
    if receipt_path.exists():
        try:
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            if data.get("video_sha256") == video_sha and isinstance(data.get("platforms"), dict):
                return data
        except Exception:
            pass
    return {"video_sha256": video_sha, "platforms": {}}


def _save_publish_receipt(receipt: dict, receipt_path: Path | None = None) -> None:
    receipt_path = receipt_path or RECEIPT_FILE
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")


GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


def _resolve_thumb_offset_ms(render_meta_path: Path = RENDER_META_FILE) -> int:
    """Return Instagram Reels cover frame offset in ms (6000ms normal, 1000ms cold-open)."""
    if render_meta_path.exists():
        try:
            rm = json.loads(render_meta_path.read_text(encoding="utf-8"))
            if "thumb_offset_ms" in rm:
                return int(rm["thumb_offset_ms"])
            if rm.get("cold_open"):
                return 1000
        except Exception:
            pass
    return 6000


def _resolve_ig_permalink(media_id: str, token: str) -> str:
    """
    Fetch clickable Instagram Reel permalink (or profile `/reels/` URL) for `media_id`.
    Never fabricates `/reel/{numeric_id}/` since Instagram requires a Base64 shortcode.
    """
    username = ""
    for attempt in range(2):
        try:
            resp = requests.get(
                f"{GRAPH_API_BASE}/{media_id}",
                params={"fields": "permalink,username", "access_token": token},
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("permalink"):
                return str(payload["permalink"])
            username = str(payload.get("username") or "").strip()
        except Exception as exc:
            if attempt == 0:
                time.sleep(1)
                continue
            logger.warning(f"  Could not fetch IG permalink ({exc}); using non-shortcode fallback.")
    if username:
        return f"https://www.instagram.com/{username}/reels/"
    return f"Published (media_id={media_id})"


def _resolve_fb_permalink(fb_video_id: str, page_token: str) -> str:
    """Fetch clickable Facebook Reel URL for `fb_video_id` (falls back to valid `/reel/{id}`)."""
    try:
        resp = requests.get(
            f"{GRAPH_API_BASE}/{fb_video_id}",
            params={"fields": "permalink_url", "access_token": page_token},
            timeout=15,
        )
        resp.raise_for_status()
        link = resp.json().get("permalink_url")
        if link:
            s_link = str(link)
            return s_link if s_link.startswith("http") else f"https://www.facebook.com{s_link}"
    except Exception as exc:
        logger.warning(f"  Could not fetch FB permalink ({exc}); using /reel/ URL.")
    return f"https://www.facebook.com/reel/{fb_video_id}"


def _format_receipt_entry(key: str, raw_val: object) -> str:
    """Normalize legacy receipt values (raw IDs or dicts) into clean display strings/URLs."""
    val = str(raw_val.get("url") or raw_val.get("id") or "") if isinstance(raw_val, dict) else str(raw_val).strip()
    if not val or val.startswith(("http://", "https://", "Published ")):
        return val
    if key == "youtube":
        return f"https://youtube.com/shorts/{val}"
    if key == "facebook" and val.isdigit():
        return f"https://www.facebook.com/reel/{val}"
    if key == "instagram" and val.isdigit():
        token = os.getenv("META_ACCESS_TOKEN", "").strip()
        return _resolve_ig_permalink(val, token) if token else f"Published (media_id={val})"
    return val


def notify_publish_links(
    done: dict[str, object],
    date_str: str | None = None,
    failed_platforms: list[str] | None = None,
) -> bool:
    """Send clickable YouTube / Instagram / Facebook verification links to Telegram."""
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tg_token or not chat_id:
        return False
    stamp = date_str or now_ist().strftime("%d %b")
    failed = failed_platforms or []
    header = (
        f"⚠️ Partial Publish · The Puddle Times · {stamp} "
        f"(failed: {', '.join(failed)} — all other requested platforms were attempted; send /publish to retry failed):"
        if failed
        else f"✅ Published · The Puddle Times · {stamp}:"
    )
    lines = [header]
    for label, key in (("YouTube", "youtube"), ("Instagram", "instagram"), ("Facebook", "facebook")):
        if done.get(key):
            lines.append(f"• {label}: {_format_receipt_entry(key, done[key])}")
    try:
        requests.post(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            data={"chat_id": chat_id, "text": "\n".join(lines)},
            timeout=15,
        ).raise_for_status()
        return True
    except Exception as exc:
        logger.warning(f"Could not send Telegram publish verification card: {exc}")
        return False


def _run_platform_step(label: str, key: str, fn, receipt: dict) -> None:
    """Execute one platform upload if not already in `receipt`, saving receipt immediately."""
    existing = receipt["platforms"].get(key)
    if existing:
        normalized = _format_receipt_entry(key, existing)
        if normalized != existing:
            receipt["platforms"][key] = normalized
            _save_publish_receipt(receipt)
        logger.info(f"⏭️  Skipping {label} (already published in receipt: {normalized}).")
        return
    receipt["platforms"][key] = fn()
    _save_publish_receipt(receipt)


def format_youtube_title(meta: dict, date_str: str | None = None, max_chars: int = MAX_YOUTUBE_TITLE_CHARS) -> str:
    """
    Build hook-first YouTube title: `Headline | DD Mon` (<= 70 chars).
    Drops brand prefix and `#Shorts` suffix; falls back to Story 1 headline.
    """
    stamp = date_str or now_ist().strftime("%d %b")
    suffix = f" | {stamp}"
    stories = meta.get("stories") or []
    raw_hook = str(meta.get("episode_title") or "").strip()
    if not raw_hook:
        raw_hook = str(stories[0].get("headline", "")).strip() if stories else "Daily Climate Briefing"
    # Strip accidental trailing #Shorts or brand prefix if emitted by an older draft
    raw_hook = raw_hook.replace("#Shorts", "").replace("#shorts", "").strip()
    if raw_hook.lower().startswith("the puddle times"):
        parts = raw_hook.split("|", 1)
        if len(parts) == 2 and parts[1].strip():
            raw_hook = parts[1].strip()
    budget = max(12, max_chars - len(suffix))
    if len(raw_hook) > budget:
        trimmed = raw_hook[:budget].rsplit(" ", 1)[0].rstrip(" ,;:-|")
        raw_hook = trimmed or raw_hook[:budget].rstrip()
    return f"{raw_hook}{suffix}"


def _format_mm_ss(seconds: float) -> str:
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


def build_chapter_lines(
    stories: list[dict],
    intro_duration_sec: float | None = None,
    story_durations_sec: list[float] | None = None,
    switchover_duration_sec: float = 0.0,
    boundary_pause_ms: int | None = None,
    default_story_sec: float = 18.0,
) -> list[str]:
    """
    Compute clickable M:SS YouTube chapter lines.
    - Omits `0:00 Intro` when intro_sec <= 0.0 (e.g. --cold-open) to avoid duplicate 0:00 entries.
    - Measured story_durations_sec from render_meta.json already include STORY_BOUNDARY_PAUSE_MS,
      so pause_sec is only added when estimating from default_story_sec.
    """
    intro_sec = INTRO_DURATION_SEC if intro_duration_sec is None else max(0.0, float(intro_duration_sec))
    pause_sec = (STORY_BOUNDARY_PAUSE_MS if boundary_pause_ms is None else max(0, int(boundary_pause_ms))) / 1000.0
    lines = ["0:00 Intro"] if intro_sec > 0.0 else []
    cursor = intro_sec
    for idx, story in enumerate(stories):
        if idx > 0:
            cursor += max(0.0, float(switchover_duration_sec))
        hl = str(story.get("headline") or f"Story {idx + 1}").strip()
        lines.append(f"{_format_mm_ss(cursor)} {hl}")
        has_measured = bool(story_durations_sec and idx < len(story_durations_sec))
        if has_measured:
            cursor += max(0.0, float(story_durations_sec[idx]))
        else:
            cursor += max(0.0, default_story_sec) + pause_sec
    return lines


def _load_render_timing(render_meta_path: Path = RENDER_META_FILE) -> tuple[float, list[float] | None, float]:
    intro_sec = float(os.environ.get("INTRO_DURATION_SEC", str(INTRO_DURATION_SEC)))
    story_durs: list[float] | None = None
    sw_sec = 0.0
    if render_meta_path.exists():
        try:
            rm = json.loads(render_meta_path.read_text(encoding="utf-8"))
            if "intro_duration_sec" in rm:
                intro_sec = float(rm["intro_duration_sec"])
            if isinstance(rm.get("story_durations_sec"), list):
                story_durs = [float(x) for x in rm["story_durations_sec"]]
            if "switchover_duration_sec" in rm:
                sw_sec = float(rm["switchover_duration_sec"])
        except Exception:
            pass
    return intro_sec, story_durs, sw_sec


def build_metadata(
    meta_path: Path = META_FILE,
    video_path: Path = VIDEO_FILE,
    render_meta_path: Path = RENDER_META_FILE,
) -> dict:
    """Build hook-first YouTube title, structured description with chapters & canonical citations, and tags."""
    if not video_path.exists():
        logger.error(f"Video not found: {video_path}. Run build_video.py first.")
        sys.exit(1)

    duration = probe_video_duration(video_path)
    if duration > 120.0:
        logger.warning(f"Video duration {duration:.2f}s exceeds 120s Shorts/digest limit!")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    stories = meta.get("stories", [])
    key_stat = meta.get("key_stat", {})
    baselines = meta.get("baselines", {})

    date_str = now_ist().strftime("%d %b")
    title = format_youtube_title(meta, date_str=date_str)
    intro_sec, story_durs, sw_sec = _load_render_timing(render_meta_path)
    chapters = build_chapter_lines(
        stories,
        intro_duration_sec=intro_sec,
        story_durations_sec=story_durs,
        switchover_duration_sec=sw_sec,
    )

    desc_lines = [
        "Today's 2-minute global climate briefing from The Puddle Times.",
        "",
        "CHAPTERS:",
        *chapters,
        "",
        "SOURCES:",
    ]
    for s in stories:
        raw_url = str(s.get("canonical_url") or s.get("url") or "").strip()
        clean_url = canonicalize_url(raw_url) if raw_url else ""
        if is_wrapper_url(clean_url):
            clean_url = ""
        src = clean_publisher_name(str(s.get("source_name") or ""), clean_url)
        if clean_url:
            desc_lines.append(f"• {src} — {clean_url}")
        else:
            desc_lines.append(f"• {src}")

    if key_stat:
        desc_lines.extend([
            "",
            f"KEY CLIMATE STAT: {key_stat.get('number', '')} — {key_stat.get('description', '')} ({key_stat.get('source', '')})",
        ])

    if baselines:
        desc_lines.append(
            f"LIVE TELEMETRY: CO2 {baselines.get('co2_ppm', '?')} ppm | "
            f"Arctic Sea Ice {baselines.get('sea_ice_mkm2', '?')} M km² | "
            f"Sea Level {baselines.get('sea_level_mm', '?')} mm | "
            f"Ocean Temp {baselines.get('ocean_temp_c', '?')} °C"
        )

    desc_lines.extend([
        "",
        "Music: Saseendran (https://pixabay.com/users/saseendran-43074427/) via Pixabay",
        "Visual motif: Inspired by M.C. Escher's \"Puddle\" (1952)",
        "Voice: Nika (AI-assisted narration). Grounded in cited primary reporting.",
        "",
        "#ClimateNews #Environment #ClimateScience #DailyBriefing",
    ])

    ig_caption = (
        f"The Puddle Times · {date_str} — 120s Daily Climate & Ecology Digest.\n"
        "Sources, links & credits in the first comment.\n\n"
        "#ThePuddleTimes #ClimateNews #Ecology #Environment #Reels"
    )
    fb_caption = (
        f"The Puddle Times · {date_str} — 120s Daily Climate & Ecology Digest.\n"
        "Sources, links & credits in the first comment.\n\n"
        "#ThePuddleTimes #ClimateNews #Ecology #Environment #Reels"
    )

    return {
        "title": title,
        "description": "\n".join(desc_lines),
        "ig_caption": ig_caption,
        "fb_caption": fb_caption,
        "tags": ["The Puddle Times", "Climate News", "Ecology", "Daily News", "Environment"],
        "duration": duration,
        "thumb_offset_ms": _resolve_thumb_offset_ms(render_meta_path),
    }


def upload_youtube(video_path: Path, meta_info: dict, privacy: str = "private") -> str:
    """Upload daily_digest.mp4 to YouTube Shorts via YouTube Data API v3."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not CLIENT_SECRETS_FILE.exists():
        logger.error("client_secrets.json not found in project root.")
        sys.exit(1)

    creds = None
    if YOUTUBE_TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(YOUTUBE_TOKEN_FILE), YOUTUBE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS_FILE), YOUTUBE_SCOPES)
            creds = flow.run_local_server(port=0)
        YOUTUBE_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
        logger.info(f"Saved YouTube OAuth token to {YOUTUBE_TOKEN_FILE}")

    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": meta_info["title"],
            "description": meta_info["description"],
            "tags": meta_info["tags"],
            "categoryId": "25",  # News & Politics
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    logger.info(f"Uploading {video_path.name} ({meta_info['duration']:.2f}s) to YouTube [{privacy}]...")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            logger.info(f"  Upload progress: {int(status.progress() * 100)}%")

    video_id = response["id"]
    url = f"https://youtube.com/shorts/{video_id}"
    logger.info(f"✅ Uploaded to YouTube: {url} (privacy={privacy})")
    return url


def upload_instagram(video_path: Path, meta_info: dict, video_url: str | None = None) -> str:
    """
    Publish daily_digest.mp4 as an Instagram Reel via Meta Graph API (v21.0)
    with `thumb_offset` set to Story 1's visual card so the profile grid stays varied.
    """
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not token:
        logger.error("META_ACCESS_TOKEN not set in .env.")
        sys.exit(1)

    graph = GRAPH_API_BASE
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    if not ig_user_id:
        pages = requests.get(
            f"{graph}/me/accounts",
            params={"fields": "id,name,instagram_business_account", "access_token": token},
            timeout=15,
        )
        pages.raise_for_status()
        for pg in pages.json().get("data", []):
            iba = pg.get("instagram_business_account") or {}
            if iba.get("id"):
                ig_user_id = iba["id"]
                break
    if not ig_user_id:
        logger.error("No linked instagram_business_account found for META_ACCESS_TOKEN.")
        sys.exit(1)

    if not video_url:
        r2_key = f"daily/daily_digest_{now_ist().strftime('%Y%m%d_%H%M%S')}.mp4"
        logger.info("Uploading MP4 to Cloudflare R2 for Instagram Reels public URL...")
        video_url = upload_file_to_r2(video_path, r2_key, content_type="video/mp4")
        logger.info(f"  ✓ R2 public URL ready: {video_url}")

    caption = meta_info.get("ig_caption") or meta_info.get("title", "")
    thumb_offset = int(meta_info.get("thumb_offset_ms", _resolve_thumb_offset_ms()))
    create_resp = requests.post(
        f"{graph}/{ig_user_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption[:2200],
            "thumb_offset": str(thumb_offset),
            "share_to_feed": "true",
            "access_token": token,
        },
        timeout=30,
    )
    create_resp.raise_for_status()
    creation_id = create_resp.json()["id"]
    logger.info(f"  ✓ IG container created ({creation_id}, thumb_offset={thumb_offset}ms); waiting for Meta processing...")

    for _ in range(36):
        st = requests.get(
            f"{graph}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=15,
        )
        st.raise_for_status()
        code = st.json().get("status_code")
        if code == "FINISHED":
            break
        if code == "ERROR":
            raise RuntimeError(f"Instagram processing failed: {st.json()}")
        time.sleep(5)
    else:
        raise TimeoutError("Timed out waiting for Instagram Reels media processing.")

    pub_resp = requests.post(
        f"{graph}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=30,
    )
    pub_resp.raise_for_status()
    media_id = pub_resp.json()["id"]
    permalink = _resolve_ig_permalink(media_id, token)
    logger.info(f"✅ Published Instagram Reel: {permalink} (media_id={media_id})")

    # Post full stories, sources, telemetry & credits as the first comment
    try:
        requests.post(
            f"{graph}/{media_id}/comments",
            data={"message": meta_info["description"][:2200], "access_token": token},
            timeout=20,
        ).raise_for_status()
        logger.info("  ✓ Posted full stories & credits as first comment.")
    except Exception as ce:
        logger.warning(f"  Could not post IG first comment: {ce}")

    return permalink


def upload_facebook(video_path: Path, meta_info: dict, video_url: str | None = None) -> str:
    """
    Publish daily_digest.mp4 as a native Facebook Reel via Meta Graph API v21.0
    (`/{page_id}/video_reels` 3-step hosted-URL flow).
    """
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not token:
        logger.error("META_ACCESS_TOKEN not set in .env.")
        sys.exit(1)

    graph = GRAPH_API_BASE
    pages = requests.get(
        f"{graph}/me/accounts",
        params={"fields": "id,name,access_token", "access_token": token},
        timeout=15,
    )
    pages.raise_for_status()
    page_data = pages.json().get("data", [])
    if not page_data:
        logger.error("No Facebook Page found for META_ACCESS_TOKEN.")
        sys.exit(1)

    page = page_data[0]
    page_id = page["id"]
    page_token = page["access_token"]

    if not video_url:
        r2_key = f"daily/daily_digest_{now_ist().strftime('%Y%m%d_%H%M%S')}.mp4"
        logger.info("Uploading MP4 to Cloudflare R2 for Facebook Reels public URL...")
        video_url = upload_file_to_r2(video_path, r2_key, content_type="video/mp4")

    # Step 1: Initialize native Facebook Reels upload session
    start_resp = requests.post(
        f"{graph}/{page_id}/video_reels",
        data={"upload_phase": "start", "access_token": page_token},
        timeout=30,
    )
    start_resp.raise_for_status()
    start_json = start_resp.json()
    fb_video_id = start_json["video_id"]
    upload_url = start_json.get("upload_url") or f"https://rupload.facebook.com/video-upload/v21.0/{fb_video_id}"

    # Step 2: Instruct Meta rupload server to pull MP4 directly from R2 URL
    rupload_resp = requests.post(
        upload_url,
        headers={
            "Authorization": f"OAuth {page_token}",
            "file_url": video_url,
        },
        timeout=90,
    )
    rupload_resp.raise_for_status()

    # Step 3: Finalize & publish the Facebook Reel
    finish_resp = requests.post(
        f"{graph}/{page_id}/video_reels",
        data={
            "upload_phase": "finish",
            "video_id": fb_video_id,
            "video_state": "PUBLISHED",
            "title": meta_info["title"].replace(" #Shorts", ""),
            "description": meta_info["fb_caption"],
            "access_token": page_token,
        },
        timeout=60,
    )
    finish_resp.raise_for_status()
    reel_url = _resolve_fb_permalink(fb_video_id, page_token)
    logger.info(f"✅ Published native Facebook Reel to '{page.get('name')}': {reel_url}")

    try:
        requests.post(
            f"{graph}/{fb_video_id}/comments",
            data={"message": meta_info["description"], "access_token": page_token},
            timeout=20,
        ).raise_for_status()
        logger.info("  ✓ Posted full stories & credits as first Facebook comment.")
    except Exception as ce:
        logger.warning(f"  Could not post Facebook first comment: {ce}")

    return reel_url


def retire_reviewed_urls(
    candidates_path: Path = CANDIDATES_FILE,
    meta_path: Path = META_FILE,
    feedback_path: Path = Path("feedback.json"),
) -> int:
    """
    Mark published story URLs (from script_meta.json) and explicitly bad-fit ('x')
    Gate 1 URLs (from feedback.json) as seen in seen_urls.json strictly after
    publish succeeds. Unpicked 'n' runners-up remain available for thin days.
    """
    urls_to_retire: list[str] = []
    if meta_path.exists():
        try:
            m_data = json.loads(meta_path.read_text(encoding="utf-8"))
            for item in m_data.get("stories", []):
                if item.get("url"):
                    urls_to_retire.append(item["url"])
        except Exception:
            pass

    if feedback_path.exists():
        try:
            f_data = json.loads(feedback_path.read_text(encoding="utf-8"))
            # Check recent feedback entries; only retire explicit bad fits ('x')
            for entry in (f_data.get("feedback") or [])[-20:]:
                if entry.get("decision") == "x" and entry.get("url"):
                    urls_to_retire.append(entry["url"])
        except Exception:
            pass

    unique_urls = list(dict.fromkeys(urls_to_retire))
    if unique_urls:
        save_seen_urls(load_seen_urls(), unique_urls)
        logger.info(f"Marked {len(unique_urls)} published/bad-fit URL(s) as seen.")
    return len(unique_urls)


def upload_postiz(video_path: Path, meta_info: dict) -> dict:
    """Optional unified media-center upload via self-hosted Postiz REST API."""
    base_url = os.getenv("POSTIZ_URL", "").rstrip("/")
    api_key = os.getenv("POSTIZ_API_KEY", "").strip()
    if not base_url or not api_key:
        logger.error("POSTIZ_URL and POSTIZ_API_KEY must be set in .env for Postiz upload.")
        sys.exit(1)

    headers = {"Authorization": api_key}
    with video_path.open("rb") as f:
        up = requests.post(f"{base_url}/api/public/v1/upload", headers=headers, files={"file": f}, timeout=120)
    up.raise_for_status()
    media_obj = up.json()

    payload = {
        "type": "draft",
        "date": now_ist().isoformat(),
        "shortLink": False,
        "tags": [],
        "posts": [{
            "value": [{"content": f"{meta_info['title']}\n\n{meta_info['description']}", "image": [media_obj]}],
        }],
    }
    res = requests.post(f"{base_url}/api/public/v1/posts", headers=headers, json=payload, timeout=30)
    res.raise_for_status()
    logger.info("✅ Pushed draft to Postiz.")
    return res.json()


def _prepare_shared_r2_url(want_ig: bool, want_fb: bool, done: dict) -> str | None:
    """Upload MP4 once to Cloudflare R2 when Instagram or Facebook Reels needs a hosted URL."""
    need_r2 = (want_ig and not done.get("instagram")) or (want_fb and not done.get("facebook"))
    if not need_r2:
        return None
    r2_key = f"daily/daily_digest_{now_ist().strftime('%Y%m%d_%H%M%S')}.mp4"
    logger.info("Uploading MP4 once to Cloudflare R2 for Meta Reels publishing...")
    url = upload_file_to_r2(VIDEO_FILE, r2_key, content_type="video/mp4")
    logger.info(f"  ✓ Shared R2 public URL ready: {url}")
    return url


def _build_platform_steps(
    want_yt: bool,
    want_ig: bool,
    want_fb: bool,
    meta_info: dict,
    privacy: str,
    shared_r2_url: str | None,
) -> list[tuple[str, str, object]]:
    steps: list[tuple[str, str, object]] = []
    if want_yt:
        steps.append(("YouTube", "youtube", lambda: upload_youtube(VIDEO_FILE, meta_info, privacy=privacy)))
    if want_ig:
        steps.append(("Instagram", "instagram", lambda: upload_instagram(VIDEO_FILE, meta_info, video_url=shared_r2_url)))
    if want_fb:
        steps.append(("Facebook", "facebook", lambda: upload_facebook(VIDEO_FILE, meta_info, video_url=shared_r2_url)))
    return steps


def _execute_platform_steps(steps: list[tuple[str, str, object]], receipt: dict) -> list[str]:
    """Attempt all requested platforms, recording successes and returning any failed labels."""
    failed: list[str] = []
    for label, key, fn in steps:
        try:
            _run_platform_step(label, key, fn, receipt)
        except Exception as exc:
            logger.error(f"Failed publishing to {label}: {exc}")
            failed.append(label)
    return failed


def _cleanup_daily_best_effort() -> None:
    try:
        cleanup_daily()
    except Exception as ce:
        logger.warning(f"Could not clean up temporary R2 daily/ videos: {ce}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="The Puddle Times — Stage 4 Publisher")
    parser.add_argument("--dry-run", action="store_true", help="Preview generated metadata without uploading")
    parser.add_argument("--target", choices=["youtube", "instagram", "facebook", "all", "postiz"], default="youtube")
    parser.add_argument(
        "--privacy",
        choices=["private", "unlisted", "public"],
        default=os.getenv("YOUTUBE_PRIVACY", "private"),
    )
    args = parser.parse_args()

    meta_info = build_metadata()
    if args.dry_run:
        print("=" * 64)
        print(f"VIDEO        : {VIDEO_FILE} ({meta_info['duration']:.2f}s / 120.0s)")
        print(f"THUMB OFFSET : {meta_info['thumb_offset_ms']}ms")
        print(f"TITLE        : {meta_info['title']}")
        print(f"TAGS         : {', '.join(meta_info['tags'])}")
        print("-" * 64)
        print(meta_info["description"])
        print("=" * 64)
        return

    if args.target == "postiz":
        upload_postiz(VIDEO_FILE, meta_info)
        retire_reviewed_urls()
        return

    receipt = _load_publish_receipt(_file_sha256(VIDEO_FILE))
    done = receipt["platforms"]

    want_yt = args.target in ("youtube", "all")
    want_ig = args.target in ("instagram", "all")
    want_fb = args.target in ("facebook", "all")

    if args.privacy != "public":
        if args.target in ("instagram", "facebook"):
            logger.error(
                f"Meta Reels ({args.target}) only supports --privacy public (got --privacy {args.privacy}); exiting."
            )
            return
        if want_ig or want_fb:
            logger.info(
                f"Skipping Instagram and Facebook for --privacy {args.privacy} (Meta Reels only supports public posts)."
            )
            want_ig = False
            want_fb = False

    shared_r2_url = _prepare_shared_r2_url(want_ig, want_fb, done)
    steps = _build_platform_steps(want_yt, want_ig, want_fb, meta_info, args.privacy, shared_r2_url)
    failed_platforms = _execute_platform_steps(steps, receipt)

    if want_ig or want_fb:
        _cleanup_daily_best_effort()

    if failed_platforms:
        notify_publish_links(done, failed_platforms=failed_platforms)
        sys.exit(1)

    if args.privacy != "private":
        retire_reviewed_urls()
    else:
        logger.info("Keeping candidate URLs unseen in seen_urls.json for --privacy private test run.")
    notify_publish_links(done)


if __name__ == "__main__":
    main()
