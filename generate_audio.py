"""
generate_audio.py — The Puddle Times
Stage 3a: Daily Story Voice Synthesis (Nika via gemini-3.8-flash-tts)

Reads script.md (after Gate 2 review) and synthesizes strictly the 5 daily story
segments (up to 5 API calls/day total, skipping unchanged cached WAVs on resume).
Intro and Closing Climate Vitals audio come from permanent cached Nika + dotara
assets in assets/branding/.

Usage:
    uv run python generate_audio.py
"""

import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import time
import wave
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SCRIPT_FILE = Path("script.md")
META_FILE = Path("script_meta.json")
SCRIPT_FEEDBACK_FILE = Path("script_feedback.json")
AUDIO_DIR = Path("assets/audio")
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Nika"
TTS_MIN_INTERVAL_SEC = float(os.environ.get("TTS_MIN_INTERVAL_SEC", "21.0"))
STORY_BOUNDARY_PAUSE_MS = int(os.environ.get("STORY_BOUNDARY_PAUSE_MS", "400"))
RATE_LIMIT_DELAY = TTS_MIN_INTERVAL_SEC  # Backward-compatible alias
MAX_TTS_ATTEMPTS = 6
BACKOFF_SCHEDULE_SEC = (25.0, 45.0, 65.0)
TRANSIENT_ERROR_TOKENS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
    "TIMEOUT",
    "TIMED OUT",
    "CONNECTION",
)


def _vo_sha256(vo_text: str) -> str:
    norm = re.sub(r"\s+", " ", vo_text.strip())
    return hashlib.sha256(
        f"{TTS_MODEL}:{TTS_VOICE}:{STORY_BOUNDARY_PAUSE_MS}:{norm}".encode("utf-8")
    ).hexdigest()


def _is_transient_tts_error(err: Exception) -> bool:
    msg = str(err).upper()
    return any(tok in msg for tok in TRANSIENT_ERROR_TOKENS)


def _is_daily_quota_error(err: Exception) -> bool:
    """Return True when the error indicates daily RPD quota exhaustion rather than transient RPM."""
    msg = str(err).lower()
    has_daily_scope = "perday" in msg or "per_day" in msg or "rpd" in msg
    has_quota_signal = "limit" in msg or "quota exceeded" in msg or "exceeded your current quota" in msg
    return has_daily_scope and has_quota_signal


def _parse_retry_delay_sec(err: Exception) -> float | None:
    """Extract explicit retry delay seconds from Gemini error text (e.g. retryDelay / Retry in Xs)."""
    match = re.search(r"(?:retryDelay['\":\s]+|retry\s+in\s+)(\d+(?:\.\d+)?)\s*s?", str(err), re.IGNORECASE)
    if not match:
        return None
    delay = float(match.group(1))
    return delay if delay > 0 else None


def _compute_retry_wait_sec(err: Exception, attempt: int) -> float:
    """Use explicit server retry delay if present, otherwise bounded backoff (25, 45, 65s)."""
    explicit = _parse_retry_delay_sec(err)
    if explicit is not None:
        return min(explicit, 120.0)
    return BACKOFF_SCHEDULE_SEC[min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)]


def _pace_tts_request(last_tts_ts: float | None) -> None:
    """Wait if needed so sequential TTS calls respect TTS_MIN_INTERVAL_SEC."""
    if last_tts_ts is None or TTS_MIN_INTERVAL_SEC <= 0:
        return
    remaining = TTS_MIN_INTERVAL_SEC - (time.monotonic() - last_tts_ts)
    if remaining > 0:
        logger.info(f"  ⏳ Pacing TTS request ({remaining:.1f}s remaining for 3 RPM guard)...")
        time.sleep(remaining)


def _has_reusable_audio(wav_path: Path, hash_path: Path, expected_hash: str) -> bool:
    """Return True if a valid non-empty WAV exists and does not conflict with a newer VO hash."""
    if not (wav_path.exists() and wav_path.stat().st_size > 1000):
        return False
    if hash_path.exists():
        return hash_path.read_text(encoding="utf-8").strip() == expected_hash
    return True


def _synthesize_story_with_retry(client, story: dict):
    """Call Gemini TTS for one story with daily-quota fail-fast and bounded transient retries."""
    for attempt in range(MAX_TTS_ATTEMPTS):
        try:
            return client.models.generate_content(
                model=TTS_MODEL,
                contents=story["vo_text"],
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=TTS_VOICE)
                        )
                    ),
                ),
            )
        except Exception as api_err:
            if _is_daily_quota_error(api_err):
                logger.error("  ✗ Daily Gemini TTS quota (RPD) exhausted; failing fast instead of retrying.")
                raise
            if _is_transient_tts_error(api_err) and attempt < MAX_TTS_ATTEMPTS - 1:
                wait_s = _compute_retry_wait_sec(api_err, attempt)
                logger.warning(
                    f"  ⏳ Transient TTS error on attempt {attempt + 1}/{MAX_TTS_ATTEMPTS} "
                    f"({api_err}); waiting {wait_s:.1f}s before retry..."
                )
                time.sleep(wait_s)
            else:
                raise


def _notify_telegram_failure(message: str) -> None:
    """Best-effort Telegram alert if TTS exhausts all retries in CI."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=10,
        )
    except Exception:
        pass


def parse_script_stories(script_path: Path) -> list[dict]:
    """Extract the 5 story segments (headline, timecode, vo_text) from script.md."""
    if not script_path.exists():
        logger.error(f"Script file {script_path} not found. Run research_script.py first.")
        sys.exit(1)

    content = script_path.read_text(encoding="utf-8")
    parts = re.split(r"(##\s*\[\d+:\d+\s*-\s*\d+:\d+\][^\n]*)", content)
    stories = []

    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""

        match = re.search(r"\[(\d+:\d+\s*-\s*\d+:\d+)\]\s*(.*)", header)
        if not match:
            continue

        timecode = match.group(1).strip()
        title_full = match.group(2).strip()
        low = title_full.lower()

        # Skip Intro/Hook, Closing Climate Vitals, and Outro
        if any(skip in low for skip in ("hook", "intro", "closing", "vital", "outro")):
            continue

        # Clean headline (strip "Story N: " prefix if present)
        headline = re.sub(r"^Story\s*\d+\s*:\s*", "", title_full, flags=re.IGNORECASE).strip()

        vo_lines = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line == "---":
                continue
            if line.startswith("*") and line.endswith("*"):
                continue  # Skip *Source: ...* or *Visual B-Roll...* italics
            if line.startswith(">") and "📄" in line:
                continue  # Skip Gate 2 source_quote verification blockquote
            line = re.sub(r"^>\s*", "", line)
            line = re.sub(r"^\*\*VO:\*\*\s*", "", line)
            line = re.sub(r"^VO:\s*", "", line)
            vo_lines.append(line)

        vo_text = " ".join(vo_lines).strip()
        if vo_text:
            stories.append({
                "index": len(stories) + 1,
                "headline": headline,
                "timecode": timecode,
                "vo_text": vo_text,
            })

    return stories[:5]


def capture_script_feedback(final_stories: list[dict], max_keep: int = 8) -> int:
    """
    Compare Gate 2 final stories (from script.md) against original AI drafts in
    script_meta.json. Save any human rewrites to script_feedback.json for Stage 2
    few-shot prompting. Returns count of newly captured rewrites.
    """
    if not META_FILE.exists():
        return 0
    try:
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        drafts = meta.get("stories", [])
    except Exception:
        return 0

    existing = []
    if SCRIPT_FEEDBACK_FILE.exists():
        try:
            existing = json.loads(SCRIPT_FEEDBACK_FILE.read_text(encoding="utf-8")).get("rewrites", [])
        except Exception:
            existing = []

    seen_pairs = {(r.get("before_vo", ""), r.get("after_vo", "")) for r in existing}
    added = 0
    for st in final_stories:
        idx = st["index"] - 1
        if idx < 0 or idx >= len(drafts):
            continue
        draft = drafts[idx]
        b_hl = re.sub(r"\s+", " ", (draft.get("headline") or "").strip())
        b_vo = re.sub(r"\s+", " ", (draft.get("vo_text") or "").strip())
        a_hl = re.sub(r"\s+", " ", (st.get("headline") or "").strip())
        a_vo = re.sub(r"\s+", " ", (st.get("vo_text") or "").strip())

        if not b_vo or not a_vo or (b_vo == a_vo and b_hl == a_hl):
            continue
        if (b_vo, a_vo) in seen_pairs:
            continue

        existing.append({
            "before_headline": b_hl,
            "before_vo": b_vo,
            "after_headline": a_hl,
            "after_vo": a_vo,
            "source_name": draft.get("source_name", ""),
        })
        seen_pairs.add((b_vo, a_vo))
        added += 1

    if added:
        SCRIPT_FEEDBACK_FILE.write_text(
            json.dumps({"rewrites": existing[-max_keep:]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(f"📝 Captured {added} Gate 2 rewrite(s) into {SCRIPT_FEEDBACK_FILE} for Stage 2 few-shot learning.")
    return added


def append_boundary_pause_bytes(
    pcm_data: bytes,
    sample_rate: int = 24000,
    pause_ms: int | None = None,
    sample_width: int = 2,
    channels: int = 1,
) -> bytes:
    """Append silent room-tone PCM frames (~350-500 ms) so cadence resets between stories."""
    ms = STORY_BOUNDARY_PAUSE_MS if pause_ms is None else max(0, int(pause_ms))
    if ms <= 0:
        return pcm_data
    n_frames = int(round(sample_rate * (ms / 1000.0)))
    silence = b"\x00" * (n_frames * sample_width * channels)
    return pcm_data + silence


def append_boundary_pause_riff(audio_bytes: bytes, pause_ms: int | None = None) -> bytes:
    """Append matching silent frames to a RIFF WAV byte payload using wave metadata."""
    ms = STORY_BOUNDARY_PAUSE_MS if pause_ms is None else max(0, int(pause_ms))
    if ms <= 0:
        return audio_bytes
    with wave.open(io.BytesIO(audio_bytes), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(params.nframes)
    padded = append_boundary_pause_bytes(
        frames,
        sample_rate=params.framerate,
        pause_ms=ms,
        sample_width=params.sampwidth,
        channels=params.nchannels,
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams(params)
        writer.writeframes(padded)
    return buf.getvalue()


def raw_pcm_to_wav(
    pcm_data: bytes,
    wav_path: Path,
    sample_rate: int = 24000,
    pause_ms: int | None = None,
):
    padded = append_boundary_pause_bytes(pcm_data, sample_rate=sample_rate, pause_ms=pause_ms)
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(padded)


def generate_audio():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not found in .env")
        sys.exit(1)

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    stories = parse_script_stories(SCRIPT_FILE)
    if not stories:
        logger.error("Could not parse any story segments from script.md.")
        sys.exit(1)

    capture_script_feedback(stories)

    client = genai.Client(api_key=api_key)
    manifest = []
    last_tts_ts: float | None = None

    logger.info(f"Synthesizing {len(stories)} daily stories with {TTS_MODEL} / {TTS_VOICE}...")

    for story in stories:
        wav_path = AUDIO_DIR / f"story_{story['index']:02d}.wav"
        hash_path = AUDIO_DIR / f"story_{story['index']:02d}.sha256"
        expected_hash = _vo_sha256(story["vo_text"])

        # Reuse valid existing/cached WAV on re-runs (0 TTS calls)
        if _has_reusable_audio(wav_path, hash_path, expected_hash):
            logger.info(f"Using cached audio [{story['index']}/{len(stories)}]: {wav_path.name} (0 tokens)")
            manifest.append({
                "index": story["index"],
                "headline": story["headline"],
                "timecode": story["timecode"],
                "vo_text": story["vo_text"],
                "vo_sha256": expected_hash,
                "audio_file": str(wav_path),
            })
            continue

        _pace_tts_request(last_tts_ts)

        logger.info(f"Synthesizing [{story['index']}/{len(stories)}]: {story['headline'][:55]}...")

        try:
            resp = _synthesize_story_with_retry(client, story)
            last_tts_ts = time.monotonic()

            audio_bytes = None
            for part in resp.candidates[0].content.parts:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    audio_bytes = part.inline_data.data
                    break

            if not audio_bytes:
                raise ValueError("No audio returned from Gemini TTS.")

            if audio_bytes[:4] == b"RIFF":
                wav_path.write_bytes(append_boundary_pause_riff(audio_bytes))
            else:
                raw_pcm_to_wav(audio_bytes, wav_path)
            hash_path.write_text(expected_hash, encoding="utf-8")

            logger.info(f"  ✓ Saved: {wav_path.name}")
            manifest.append({
                "index": story["index"],
                "headline": story["headline"],
                "timecode": story["timecode"],
                "vo_text": story["vo_text"],
                "vo_sha256": expected_hash,
                "audio_file": str(wav_path),
            })

        except Exception as e:
            logger.error(f"  ✗ Failed to synthesize Story {story['index']}: {e}")
            _notify_telegram_failure(
                f"⚠️ Gemini TTS failed on Story {story['index']} after {MAX_TTS_ATTEMPTS} attempts ({e}).\n"
                "Completed story WAVs are saved in the R2 draft checkpoint — send /stage3 in a few minutes to resume."
            )
            sys.exit(1)

    manifest_file = AUDIO_DIR / "audio_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"✅ Generated audio manifest: {manifest_file}")


if __name__ == "__main__":
    generate_audio()
