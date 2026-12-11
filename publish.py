"""
publish.py — The Puddle Times
Stage 4: Metadata Synthesis & Multi-Platform Publisher

Supports:
  - --dry-run          Preview title, description, tags, and <=120s video checks
  - --target youtube   Direct YouTube Shorts upload via YouTube Data API v3
  - --target postiz    Unified media-center upload via self-hosted Postiz REST API

Usage:
    uv run python publish.py --dry-run
    uv run python publish.py --target youtube --privacy private
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from r2_sync import cleanup_daily, upload_file_to_r2
from scraper import canonicalize_url, load_seen_urls, save_seen_urls

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

META_FILE = Path("script_meta.json")
VIDEO_FILE = Path("output/daily_digest.mp4")
CLIENT_SECRETS_FILE = Path("client_secrets.json")
YOUTUBE_TOKEN_FILE = Path("youtube_token.json")
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def probe_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_metadata(meta_path: Path = META_FILE, video_path: Path = VIDEO_FILE) -> dict:
    """Build YouTube/Reels title, description (with sources & Pixabay credit), and tags."""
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

    date_str = datetime.now().strftime("%d %b")
    lead_hl = stories[0]["headline"] if stories else "Daily Climate Digest"
    prefix = f"The Puddle Times · {date_str} | "
    max_body = 72 - len(" #Shorts")
    raw_title = f"{prefix}{lead_hl}"
    if len(raw_title) > max_body:
        trimmed = raw_title[:max_body].rsplit(" ", 1)[0].rstrip(" ,;:-|")
        raw_title = f"{trimmed}..."
    title = f"{raw_title} #Shorts"

    desc_lines = [
        "The Puddle Times — Same sky in every puddle.",
        "120-second daily climate, ecology & frontline news digest.",
        "",
        "TODAY'S STORIES:",
    ]
    for s in stories:
        src = s.get("source_name", "Source")
        hl = s.get("headline", "")
        url = canonicalize_url(s.get("url", ""))
        desc_lines.append(f"{s.get('index', '-')}. {hl} ({src})")
        if url:
            desc_lines.append(f"   {url}")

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
        "#ThePuddleTimes #ClimateNews #Ecology #Environment #Shorts",
    ])

    ig_caption = (
        f"The Puddle Times · {date_str} — 120s Daily Climate & Ecology Digest.\n"
        "Sources, links & credits in the first comment.\n\n"
        "#ThePuddleTimes #ClimateNews #Ecology #Environment #Reels"
    )
    fb_caption = (
        f"The Puddle Times · {date_str} — 120s Daily Climate & Ecology Digest.\n"
        "Sources, links & credits in the first comment.\n\n"
        "#ThePuddleTimes #ClimateNews #Ecology #Environment"
    )

    return {
        "title": title,
        "description": "\n".join(desc_lines),
        "ig_caption": ig_caption,
        "fb_caption": fb_caption,
        "tags": ["The Puddle Times", "Climate News", "Ecology", "Daily News", "Environment", "Shorts"],
        "duration": duration,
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


def upload_instagram(video_path: Path, meta_info: dict) -> str:
    """
    Upload daily_digest.mp4 to Cloudflare R2 for a public HTTPS URL, then
    publish as an Instagram Reel via Meta Graph API (v21.0).
    """
    import time

    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not token:
        logger.error("META_ACCESS_TOKEN not set in .env.")
        sys.exit(1)

    graph = "https://graph.facebook.com/v21.0"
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

    r2_key = f"daily/daily_digest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    logger.info("Uploading MP4 to Cloudflare R2 for Instagram Reels public URL...")
    video_url = upload_file_to_r2(video_path, r2_key, content_type="video/mp4")
    logger.info(f"  ✓ R2 public URL ready: {video_url}")

    caption = meta_info.get("ig_caption") or meta_info["title"]
    create_resp = requests.post(
        f"{graph}/{ig_user_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption[:2200],
            "share_to_feed": "true",
            "access_token": token,
        },
        timeout=30,
    )
    create_resp.raise_for_status()
    creation_id = create_resp.json()["id"]
    logger.info(f"  ✓ IG container created ({creation_id}); waiting for Meta processing...")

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
    logger.info(f"✅ Published Instagram Reel (media_id={media_id})")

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

    return media_id


def upload_facebook(video_path: Path, meta_info: dict, video_url: str | None = None) -> str:
    """Publish daily_digest.mp4 to the linked Facebook Page via Meta Graph API (v21.0)."""
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not token:
        logger.error("META_ACCESS_TOKEN not set in .env.")
        sys.exit(1)

    graph = "https://graph.facebook.com/v21.0"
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
        r2_key = f"daily/daily_digest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        logger.info("Uploading MP4 to Cloudflare R2 for Facebook Page video URL...")
        video_url = upload_file_to_r2(video_path, r2_key, content_type="video/mp4")

    resp = requests.post(
        f"{graph}/{page_id}/videos",
        data={
            "file_url": video_url,
            "title": meta_info["title"].replace(" #Shorts", ""),
            "description": meta_info["fb_caption"],
            "access_token": page_token,
        },
        timeout=60,
    )
    resp.raise_for_status()
    fb_id = resp.json()["id"]
    logger.info(f"✅ Published to Facebook Page '{page.get('name')}' (video_id={fb_id})")

    try:
        requests.post(
            f"{graph}/{fb_id}/comments",
            data={"message": meta_info["description"], "access_token": page_token},
            timeout=20,
        ).raise_for_status()
        logger.info("  ✓ Posted full stories & credits as first Facebook comment.")
    except Exception as ce:
        logger.warning(f"  Could not post Facebook first comment: {ce}")

    return fb_id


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
        "date": datetime.now().isoformat(),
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
        print(f"VIDEO   : {VIDEO_FILE} ({meta_info['duration']:.2f}s / 120.0s)")
        print(f"TITLE   : {meta_info['title']}")
        print(f"TAGS    : {', '.join(meta_info['tags'])}")
        print("-" * 64)
        print(meta_info["description"])
        print("=" * 64)
        return

    if args.target in ("youtube", "all"):
        upload_youtube(VIDEO_FILE, meta_info, privacy=args.privacy)
    if args.target in ("instagram", "all"):
        upload_instagram(VIDEO_FILE, meta_info)
    if args.target in ("facebook", "all"):
        upload_facebook(VIDEO_FILE, meta_info)
    if args.target in ("instagram", "facebook", "all"):
        try:
            cleanup_daily()
        except Exception as ce:
            logger.warning(f"Could not clean up temporary R2 daily/ videos: {ce}")

    # Mark published story URLs as seen only after a real publish succeeds
    meta_stories = json.loads(META_FILE.read_text(encoding="utf-8")).get("stories", []) if META_FILE.exists() else []
    pub_urls = [s["url"] for s in meta_stories if s.get("url")]
    if pub_urls:
        save_seen_urls(load_seen_urls(), pub_urls)
        logger.info(f"Marked {len(pub_urls)} published story URL(s) as seen.")
    if args.target == "postiz":
        upload_postiz(VIDEO_FILE, meta_info)


if __name__ == "__main__":
    main()
