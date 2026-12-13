"""
r2_sync.py — The Puddle Times
Cloudflare R2 helper (S3-compatible, $0 egress):
  - Upload daily_digest.mp4 to get a public HTTPS URL for Instagram Reels API
  - Sync permanent assets/branding/ binaries and rolling RL state files

Usage:
    uv run python r2_sync.py --push-branding
    uv run python r2_sync.py --pull-branding
"""

import argparse
import logging
import os
from pathlib import Path

import boto3
import requests
from botocore.config import Config
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BRANDING_DIR = Path("assets/branding")
AUDIO_DIR = Path("assets/audio")
STATE_FILES = ["feedback.json", "script_feedback.json", "seen_urls.json"]
DRAFT_FILES = [
    "candidates.json",
    "shortlist.json",
    "script.md",
    "script_meta.json",
    "output/daily_digest.mp4",
    "output/render_meta.json",
    "output/publish_receipt.json",
]


def _get_r2_client():
    load_dotenv()
    account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
    access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    bucket = (os.getenv("R2_BUCKET") or os.getenv("R2_BUCKET_NAME") or "").strip()
    public_url = os.getenv("R2_PUBLIC_URL", "").strip().rstrip("/")
    if not all([account_id, access_key, secret_key, bucket]):
        raise RuntimeError("Missing R2_ACCOUNT_ID / R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY / R2_BUCKET in .env")
    client = boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    return client, bucket, public_url


def upload_file_to_r2(local_path: Path, r2_key: str, content_type: str | None = None) -> str:
    """Upload a local file to Cloudflare R2 via presigned PUT (avoids Expect: 100-continue stall)."""
    client, bucket, public_url = _get_r2_client()
    params = {"Bucket": bucket, "Key": r2_key}
    headers = {}
    if content_type:
        params["ContentType"] = content_type
        headers["Content-Type"] = content_type
    presigned = client.generate_presigned_url("put_object", Params=params, ExpiresIn=600)
    with local_path.open("rb") as f:
        resp = requests.put(presigned, data=f, headers=headers, timeout=120)
        resp.raise_for_status()
    if public_url:
        return f"{public_url}/{r2_key.lstrip('/')}"
    return f"r2://{bucket}/{r2_key}"


def push_branding() -> int:
    """Upload assets/branding/ files to R2 under branding/."""
    if not BRANDING_DIR.exists():
        return 0
    count = 0
    for p in sorted(BRANDING_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            rel = p.relative_to(BRANDING_DIR).as_posix()
            upload_file_to_r2(p, f"branding/{rel}")
            count += 1
    logger.info(f"Uploaded {count} branding files to R2.")
    return count


def pull_branding() -> int:
    """Download branding/ files from R2 into assets/branding/."""
    client, bucket, _ = _get_r2_client()
    paginator = client.get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=bucket, Prefix="branding/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len("branding/"):]
            if not rel:
                continue
            dest = BRANDING_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(dest))
            count += 1
    logger.info(f"Downloaded {count} branding files from R2.")
    return count


def push_state() -> int:
    """Upload runtime RL/seen state JSON files to R2 under state/."""
    count = 0
    for fname in STATE_FILES:
        p = Path(fname)
        if p.exists():
            upload_file_to_r2(p, f"state/{fname}", content_type="application/json")
            count += 1
    return count


def pull_state() -> int:
    """Download runtime RL/seen state JSON files from R2 if present."""
    client, bucket, _ = _get_r2_client()
    count = 0
    for fname in STATE_FILES:
        try:
            client.download_file(bucket, f"state/{fname}", fname)
            count += 1
        except Exception:
            continue
    return count


def push_draft() -> int:
    """Upload latest pipeline checkpoint files to R2 under draft/ (overwrites in place)."""
    count = 0
    for fname in DRAFT_FILES:
        p = Path(fname)
        if p.exists():
            ctype = "video/mp4" if p.suffix == ".mp4" else None
            upload_file_to_r2(p, f"draft/{fname}", content_type=ctype)
            count += 1
    if AUDIO_DIR.exists():
        for wav in sorted(AUDIO_DIR.glob("*.wav")):
            upload_file_to_r2(wav, f"draft/audio/{wav.name}", content_type="audio/wav")
            count += 1
        for meta_f in sorted(AUDIO_DIR.glob("*.sha256")) + sorted(AUDIO_DIR.glob("*.json")):
            ctype = "application/json" if meta_f.suffix == ".json" else "text/plain"
            upload_file_to_r2(meta_f, f"draft/audio/{meta_f.name}", content_type=ctype)
            count += 1
    logger.info(f"Pushed {count} draft checkpoint file(s) to R2.")
    return count


def pull_draft() -> int:
    """Download latest pipeline checkpoint files from R2 draft/ if present."""
    client, bucket, _ = _get_r2_client()
    paginator = client.get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=bucket, Prefix="draft/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len("draft/"):]
            if not rel:
                continue
            dest = (AUDIO_DIR / rel[len("audio/"):]) if rel.startswith("audio/") else Path(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(dest))
            count += 1
    logger.info(f"Pulled {count} draft checkpoint file(s) from R2.")
    return count


def cleanup_draft_media() -> int:
    """Delete heavy draft media (MP4 + WAVs) from R2 after publishing."""
    client, bucket, _ = _get_r2_client()
    deleted = 0
    for prefix in ("draft/output/", "draft/audio/"):
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if keys:
                client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                deleted += len(keys)
    logger.info(f"Cleaned up {deleted} draft media file(s) from R2.")
    return deleted


def _delete_prefix_objects(prefix: str) -> int:
    """Delete all objects matching `prefix` in the configured R2 bucket."""
    client, bucket, _ = _get_r2_client()
    paginator = client.get_paginator("list_objects_v2")
    deleted = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
        if keys:
            client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
            deleted += len(keys)
    return deleted


def cleanup_draft() -> int:
    """Delete the entire draft/ checkpoint prefix from R2 after publish succeeds."""
    deleted = _delete_prefix_objects("draft/")
    logger.info(f"Cleaned up {deleted} draft checkpoint object(s) from R2.")
    return deleted


def cleanup_daily() -> int:
    """Delete all temporary daily/ video uploads from R2 to conserve free storage."""
    deleted = _delete_prefix_objects("daily/")
    logger.info(f"Cleaned up {deleted} temporary daily/ object(s) from R2.")
    return deleted


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cloudflare R2 Asset & State Sync")
    actions = {
        "push_branding": push_branding,
        "pull_branding": pull_branding,
        "push_state": push_state,
        "pull_state": pull_state,
        "push_draft": push_draft,
        "pull_draft": pull_draft,
        "cleanup_daily": cleanup_daily,
        "cleanup_draft": cleanup_draft,
        "cleanup_draft_media": cleanup_draft_media,
    }
    for flag in actions:
        parser.add_argument(f"--{flag.replace('_', '-')}", action="store_true")
    args = parser.parse_args(argv)
    for flag, fn in actions.items():
        if getattr(args, flag):
            fn()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s %(message)s")
    main()
