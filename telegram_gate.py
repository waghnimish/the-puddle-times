"""
telegram_gate.py — The Puddle Times
Interactive Telegram Bot Gatekeeper for GitHub Actions (Gates 1, 2, 3).

Supports:
  --gate 1           Send Top-10 scored slate -> wait for `1 3 5 6 8`, `v N`, `x N: reason`, `q`
  --gate 2           Send script.md -> wait for `ok`, `edit N: <text>`, `regen`, `q`
  --gate 3           Send output/daily_digest.mp4 -> wait for `publish`, `unlisted`, `private`, `q`
  --restore-webhook  Re-register TELEGRAM_WEBHOOK_URL so `/run` works after job ends
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from gate1 import (
    CANDIDATES_FILE,
    TOP_N_TO_REVIEW,
    _parse_indices,
    append_feedback,
    load_feedback_store,
    save_feedback_store,
)
from research_script import patch_script_broll, refresh_story_broll

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SCRIPT_FILE = Path("script.md")
VIDEO_FILE = Path("output/daily_digest.mp4")
PUBLISH_MODE_FILE = Path("output/publish_privacy.txt")
DEFAULT_TIMEOUT_MINUTES = 60


def _tg_config() -> tuple[str, str, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    webhook_url = os.getenv("TELEGRAM_WEBHOOK_URL", "").strip()
    if not token or not chat_id:
        logger.error("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set.")
        sys.exit(1)
    return token, chat_id, webhook_url


def _tg_call(token: str, method: str, data: dict | None = None, files: dict | None = None, timeout: int = 60) -> dict:
    url = f"https://api.telegram.org/bot{token}/{method}"
    resp = requests.post(url, data=data or {}, files=files, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API error on {method}: {payload}")
    return payload


def send_text(token: str, chat_id: str, text: str) -> None:
    # Telegram message limit is 4096 chars; split cleanly on line boundaries if needed
    chunks: list[str] = []
    cur = ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > 3900:
            chunks.append(cur)
            cur = ""
        cur += line
    if cur:
        chunks.append(cur)
    for chunk in chunks:
        _tg_call(token, "sendMessage", data={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": "true"})


TELEGRAM_MAX_VIDEO_BYTES = 48 * 1024 * 1024  # Bot API limit is 50 MB


def _make_telegram_preview(video_path: Path) -> Path:
    """Create a lightweight 720p preview MP4 for Telegram without altering the publish master."""
    preview_path = video_path.with_name("tg_preview.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", "scale=720:-2",
        "-c:v", "libx264", "-crf", "28", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "128k",
        str(preview_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return preview_path


def send_video(token: str, chat_id: str, video_path: Path, caption: str) -> None:
    send_path = video_path
    temp_preview: Path | None = None
    size_bytes = video_path.stat().st_size
    if size_bytes > TELEGRAM_MAX_VIDEO_BYTES:
        logger.info(
            f"Video {video_path.name} is {size_bytes / (1024 * 1024):.1f} MB (> 48 MB); "
            "creating compressed Telegram preview..."
        )
        try:
            temp_preview = _make_telegram_preview(video_path)
            send_path = temp_preview
        except Exception as exc:
            logger.warning(f"Could not compress Telegram preview: {exc}")

    try:
        with send_path.open("rb") as vf:
            _tg_call(
                token,
                "sendVideo",
                data={"chat_id": chat_id, "caption": caption[:1024], "supports_streaming": "true"},
                files={"video": (send_path.name, vf, "video/mp4")},
                timeout=180,
            )
    except Exception as exc:
        logger.warning(f"Telegram sendVideo failed ({exc}); falling back to R2 preview link.")
        from r2_sync import upload_file_to_r2
        preview_url = upload_file_to_r2(send_path, "daily/tg_preview.mp4", content_type="video/mp4")
        send_text(token, chat_id, f"{caption}\n\n▶️ Preview (full-res): {preview_url}")
    finally:
        if temp_preview is not None:
            temp_preview.unlink(missing_ok=True)


def disable_webhook_for_polling(token: str) -> int:
    """Clear webhook so getUpdates works, and return current update offset."""
    _tg_call(token, "deleteWebhook", data={"drop_pending_updates": "false"})
    updates = _tg_call(token, "getUpdates", data={"timeout": 0}).get("result", [])
    return (updates[-1]["update_id"] + 1) if updates else 0


def restore_webhook(token: str, webhook_url: str) -> None:
    if not webhook_url:
        return
    secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    data = {"url": webhook_url, "drop_pending_updates": "true"}
    if secret:
        data["secret_token"] = secret
    _tg_call(token, "setWebhook", data=data)
    logger.info("Restored Telegram webhook for /run triggers.")


def poll_reply(token: str, chat_id: str, offset: int, timeout_minutes: int) -> tuple[str, int]:
    deadline = time.monotonic() + timeout_minutes * 60
    while time.monotonic() < deadline:
        remaining = int(deadline - time.monotonic())
        poll_sec = min(45, max(1, remaining))
        try:
            res = _tg_call(
                token,
                "getUpdates",
                data={"offset": offset, "timeout": poll_sec, "allowed_updates": json.dumps(["message"])},
                timeout=poll_sec + 15,
            )
        except Exception as exc:
            logger.warning(f"Telegram getUpdates retry after error: {exc}")
            time.sleep(5)
            continue

        for upd in res.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or {}
            if str(msg.get("chat", {}).get("id", "")) != str(chat_id):
                continue
            text = (msg.get("text") or "").strip()
            if text:
                return text, offset
    raise TimeoutError(f"Gate timed out after {timeout_minutes} minutes.")


def format_gate1_slate(candidates: list[dict], n_decisions: int, bad_fits: dict[int, str]) -> str:
    lines = [
        f"🌊 THE PUDDLE TIMES — Gate 1 ({len(candidates)} candidates | RL decisions: {n_decisions})",
        "",
    ]
    for idx, art in enumerate(candidates, 1):
        flag = " [BAD FIT]" if idx in bad_fits else ""
        desk = str(art.get("editorial_desk") or "").strip()
        desk_str = f" · [{desk}]" if desk else ""
        lines.append(
            f"{idx}. [{art.get('score', 0)}/100]{flag} {art.get('title', '')}\n"
            f"   {art.get('source_name', 'Unknown')} · {art.get('pillar_label', '')}{desk_str}"
        )
    lines.extend([
        "",
        "Reply with:",
        "• ok — approve top 5 as ranked",
        "• 1 3 5 6 8 — pick up to 5 stories (custom order preserved)",
        "• v 6 — inspect story #6 details",
        "• x 4 9: reason — flag bad fit (-1.0 RL)",
        "• q — cancel run",
    ])
    return "\n".join(lines)


def format_gate2_preview(script_text: str, meta: dict | None = None) -> str:
    """Format Gate 2 Telegram preview with hook-first YouTube title and source_quote blockquotes."""
    text = script_text
    title_line = ""
    if meta:
        from publish import format_youtube_title
        yt_title = format_youtube_title(meta)
        title_line = f"Title: {yt_title}\n\n"
    if meta and isinstance(meta.get("stories"), list):
        for st in meta["stories"]:
            idx = st.get("index")
            quote = re.sub(r"\s+", " ", str(st.get("source_quote") or "")).strip()
            if not idx or not quote:
                continue
            pat = re.compile(
                rf"(^##\s+\[[^\]]+\]\s+Story\s+{idx}:[^\n]*\n\*Source:[^\n]*\*\n)(?!>\s*📄)",
                re.MULTILINE,
            )
            text = pat.sub(rf'\g<1>> 📄 "{quote}"\n', text, count=1)
    return (
        f"📝 GATE 2 — Script Review\n\n{title_line}{text}\n\n"
        "Reply with:\n• ok — approve & render audio/video\n"
        "• edit N: <new narration> — replace Story N text\n"
        "• broll N: q1, q2, q3 — replace & re-fetch Story N visuals (0 tokens)\n"
        "• regen — regenerate script\n• q — cancel run"
    )


def patch_script_story(script_text: str, story_num: int, new_body: str) -> tuple[str, bool]:
    pattern = re.compile(
        rf"(^##\s+\[[^\]]+\]\s+Story\s+{story_num}:[^\n]*\n\*Source:[^\n]*\*(?:\n>[^\n]*)?\n\n)(.+?)(\n\n(?=##\s+\[|---)|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    if not pattern.search(script_text):
        return script_text, False
    updated = pattern.sub(rf"\g<1>{new_body.strip()}\g<3>", script_text, count=1)
    return updated, True


def run_gate1_telegram(token: str, chat_id: str, timeout_minutes: int) -> None:
    if not CANDIDATES_FILE.exists():
        raise FileNotFoundError("candidates.json not found.")
    data = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])[:TOP_N_TO_REVIEW]
    if not candidates:
        raise RuntimeError("No candidates in candidates.json.")

    store = load_feedback_store()
    bad_fits: dict[int, str] = {}
    offset = disable_webhook_for_polling(token)
    send_text(token, chat_id, format_gate1_slate(candidates, store["bandit"].get("n_decisions", 0), bad_fits))

    while True:
        raw, offset = poll_reply(token, chat_id, offset, timeout_minutes)
        low = raw.lower()
        if low in ("q", "cancel", "/cancel"):
            send_text(token, chat_id, "🛑 Run cancelled at Gate 1. Send /run anytime to restart.")
            sys.exit(1)

        if low.startswith("v "):
            nums = _parse_indices(low[2:], len(candidates))
            if nums and len(nums) == 1:
                art = candidates[nums[0] - 1]
                body = re.sub(r"\s+", " ", (art.get("content") or art.get("summary") or "")).strip()[:650]
                send_text(
                    token,
                    chat_id,
                    f"#{nums[0]} [{art.get('score', 0)}/100] {art.get('title', '')}\n"
                    f"Source: {art.get('source_name', '')}\n"
                    f"URL: {art.get('url', '')}\n\n{body}",
                )
            else:
                send_text(token, chat_id, "Usage: v <story_number>")
            continue

        if low.startswith("x "):
            rest = raw[2:].strip()
            idx_part, note_part = (rest.split(":", 1) if ":" in rest else (rest, ""))
            nums = _parse_indices(idx_part, len(candidates))
            if nums:
                for n in nums:
                    if n in bad_fits and not note_part.strip():
                        bad_fits.pop(n, None)
                    else:
                        bad_fits[n] = note_part.strip()
                send_text(token, chat_id, f"Flagged {nums} as bad fit. Now reply with your 5 picks (e.g. 1 3 5 6 8).")
            else:
                send_text(token, chat_id, "Usage: x <num1> [num2]: optional reason")
            continue

        if low == "ok":
            picked_indices = list(range(1, min(5, len(candidates)) + 1))
            for n in picked_indices:
                bad_fits.pop(n, None)
            break

        nums = _parse_indices(raw, len(candidates))
        if nums is None or len(nums) > 5:
            send_text(token, chat_id, "Reply with `ok`, 1–5 story numbers (e.g. `1 3 5 6 8`), `v N`, `x N: reason`, or `q`.")
            continue

        for n in nums:
            bad_fits.pop(n, None)
        picked_indices = nums
        break

    approved = []
    for idx in picked_indices:
        art = dict(candidates[idx - 1])
        art["gate1_index"] = idx
        approved.append(art)

    for idx, art in enumerate(candidates, 1):
        if idx in picked_indices:
            decision = "y"
        elif idx in bad_fits:
            decision = "x"
        else:
            decision = "n"
        append_feedback(store, art, decision, bad_fits.get(idx, ""))

    store["approved_sessions"].append({
        "session_at": datetime.now(timezone.utc).isoformat(),
        "reviewed": len(candidates),
        "approved": [a["title"] for a in approved],
    })
    save_feedback_store(store)
    Path("shortlist.json").write_text(json.dumps(approved, indent=2, ensure_ascii=False), encoding="utf-8")
    send_text(token, chat_id, f"✅ Gate 1 saved ({len(approved)} stories). Generating script...")


def run_gate2_telegram(token: str, chat_id: str, timeout_minutes: int) -> None:
    if not SCRIPT_FILE.exists():
        raise FileNotFoundError("script.md not found.")

    offset = disable_webhook_for_polling(token)
    meta = None
    meta_path = SCRIPT_FILE.with_name("script_meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None
    prompt = format_gate2_preview(SCRIPT_FILE.read_text(encoding="utf-8"), meta=meta)
    send_text(token, chat_id, prompt)

    while True:
        raw, offset = poll_reply(token, chat_id, offset, timeout_minutes)
        low = raw.lower()
        if low in ("ok", "approve", "yes", "y"):
            send_text(token, chat_id, "✅ Gate 2 approved. Synthesizing Nika audio & rendering video (~2 mins)...")
            return
        if low in ("q", "cancel", "/cancel"):
            send_text(token, chat_id, "🛑 Run cancelled at Gate 2. Send /run anytime to restart.")
            sys.exit(1)
        if low == "regen":
            send_text(token, chat_id, "🔄 Regenerating script...")
            try:
                subprocess.run(["uv", "run", "python", "research_script.py"], check=True)
            except subprocess.CalledProcessError as exc:
                logger.warning(f"Gate 2 script regen failed: {exc}")
                send_text(
                    token,
                    chat_id,
                    f"⚠️ Script regeneration hit a temporary error (exit {exc.returncode}). "
                    "Your current draft is untouched — reply `regen` to retry, `edit N: ...`, `broll N: ...`, `ok`, or `q`.",
                )
                continue
            meta = None
            meta_path = SCRIPT_FILE.with_name("script_meta.json")
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = None
            send_text(
                token,
                chat_id,
                format_gate2_preview(SCRIPT_FILE.read_text(encoding="utf-8"), meta=meta),
            )
            continue

        m_broll = re.match(r"^broll\s+(\d+)\s*:\s*(.+)$", raw, re.IGNORECASE | re.DOTALL)
        if m_broll:
            s_num = int(m_broll.group(1))
            raw_qs = [q.strip() for q in re.split(r"[,·;]+", m_broll.group(2)) if q.strip()]
            try:
                res = refresh_story_broll(s_num, raw_qs)
                if len(res) == 3:
                    norm_qs, urls, distinct_count = res
                else:
                    norm_qs, urls = res
                    distinct_count = len(set(urls))
                send_text(
                    token,
                    chat_id,
                    f"🖼️ Updated Story {s_num} B-Roll ({distinct_count} distinct visual(s)): {' · '.join(norm_qs)}. "
                    "Reply `ok` to continue, or `edit`/`broll` again.",
                )
            except Exception as exc:
                logger.warning(f"Gate 2 broll override failed for Story {s_num}: {exc}")
                send_text(token, chat_id, f"⚠️ Could not update Story {s_num} B-Roll: {exc}")
            continue

        m = re.match(r"^edit\s+(\d+)\s*:\s*(.+)$", raw, re.IGNORECASE | re.DOTALL)
        if m:
            s_num = int(m.group(1))
            new_body = m.group(2).strip()
            updated, ok = patch_script_story(SCRIPT_FILE.read_text(encoding="utf-8"), s_num, new_body)
            if ok:
                SCRIPT_FILE.write_text(updated, encoding="utf-8")
                send_text(token, chat_id, f"✏️ Updated Story {s_num}. Reply `ok` to continue, or `edit`/`broll` again.")
            else:
                send_text(token, chat_id, f"Could not find Story {s_num} in script.md.")
            continue

        send_text(token, chat_id, "Reply `ok`, `edit N: <new text>`, `broll N: q1, q2, q3`, `regen`, or `q`.")


def run_gate3_telegram(token: str, chat_id: str, timeout_minutes: int) -> None:
    if not VIDEO_FILE.exists():
        raise FileNotFoundError(f"{VIDEO_FILE} not found.")

    offset = disable_webhook_for_polling(token)
    send_video(
        token,
        chat_id,
        VIDEO_FILE,
        "🎬 GATE 3 — Final Video Preview\n"
        "Reply:\n"
        "• `publish` — Public on YouTube, Instagram & Facebook\n"
        "• `unlisted` — Unlisted on YouTube only (skips Instagram & Facebook)\n"
        "• `private` — Private on YouTube only (skips Instagram & Facebook; keeps URLs unseen)\n"
        "• `q` — cancel run",
    )

    while True:
        raw, offset = poll_reply(token, chat_id, offset, timeout_minutes)
        low = raw.lower()
        if low in ("publish", "public"):
            privacy = "public"
            dest_msg = "Public on YouTube, Instagram & Facebook"
        elif low == "unlisted":
            privacy = "unlisted"
            dest_msg = "Unlisted on YouTube only (skipping Instagram & Facebook)"
        elif low == "private":
            privacy = "private"
            dest_msg = "Private on YouTube only (skipping Instagram & Facebook; keeping URLs unseen)"
        elif low in ("q", "cancel", "/cancel"):
            send_text(token, chat_id, "🛑 Publish cancelled at Gate 3. Send /run anytime to restart.")
            sys.exit(1)
        else:
            send_text(token, chat_id, "Reply `publish`, `unlisted`, `private`, or `q`.")
            continue

        PUBLISH_MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
        PUBLISH_MODE_FILE.write_text(privacy, encoding="utf-8")
        send_text(token, chat_id, f"🚀 Gate 3 approved ({privacy}). Publishing: {dest_msg}...")
        return


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="The Puddle Times — Telegram Gatekeeper")
    parser.add_argument("--gate", type=int, choices=[1, 2, 3], help="Run interactive Telegram Gate 1, 2, or 3")
    parser.add_argument("--restore-webhook", action="store_true", help="Restore TELEGRAM_WEBHOOK_URL")
    parser.add_argument(
        "--timeout-minutes",
        type=int,
        default=int(os.getenv("GATE_TIMEOUT_MINUTES", str(DEFAULT_TIMEOUT_MINUTES))),
    )
    args = parser.parse_args()

    token, chat_id, webhook_url = _tg_config()
    if args.restore_webhook:
        restore_webhook(token, webhook_url)
        return

    if not args.gate:
        parser.error("Specify --gate {1,2,3} or --restore-webhook")

    try:
        if args.gate == 1:
            run_gate1_telegram(token, chat_id, args.timeout_minutes)
        elif args.gate == 2:
            run_gate2_telegram(token, chat_id, args.timeout_minutes)
        elif args.gate == 3:
            run_gate3_telegram(token, chat_id, args.timeout_minutes)
    except TimeoutError as exc:
        send_text(token, chat_id, f"⏳ {exc}\nSend /run anytime to start a fresh run.")
        sys.exit(1)


if __name__ == "__main__":
    main()
