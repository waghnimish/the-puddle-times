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
RATE_LIMIT_DELAY = 21.0  # Free-tier TTS limit is 3 RPM (1 call every >= 20s)
MAX_TTS_ATTEMPTS = 6
BACKOFF_SCHEDULE_SEC = (25, 40, 60, 90, 120)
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
    return hashlib.sha256(f"{TTS_MODEL}:{TTS_VOICE}:{norm}".encode("utf-8")).hexdigest()


def _is_transient_tts_error(err: Exception) -> bool:
    msg = str(err).upper()
    return any(tok in msg for tok in TRANSIENT_ERROR_TOKENS)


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


def raw_pcm_to_wav(pcm_data: bytes, wav_path: Path, sample_rate: int = 24000):
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_data)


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
    made_api_call_prev = False

    logger.info(f"Synthesizing {len(stories)} daily stories with {TTS_MODEL} / {TTS_VOICE}...")

    for idx, story in enumerate(stories):
        wav_path = AUDIO_DIR / f"story_{story['index']:02d}.wav"
        hash_path = AUDIO_DIR / f"story_{story['index']:02d}.sha256"
        expected_hash = _vo_sha256(story["vo_text"])

        # Reuse cached WAV if resuming /stage3 with identical voiceover text (0 TTS calls)
        if (
            wav_path.exists()
            and wav_path.stat().st_size > 1000
            and hash_path.exists()
            and hash_path.read_text(encoding="utf-8").strip() == expected_hash
        ):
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

        if made_api_call_prev:
            time.sleep(RATE_LIMIT_DELAY)

        logger.info(f"Synthesizing [{story['index']}/{len(stories)}]: {story['headline'][:55]}...")

        try:
            resp = None
            for attempt in range(MAX_TTS_ATTEMPTS):
                try:
                    resp = client.models.generate_content(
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
                    break
                except Exception as api_err:
                    if _is_transient_tts_error(api_err) and attempt < MAX_TTS_ATTEMPTS - 1:
                        base_wait = BACKOFF_SCHEDULE_SEC[min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)]
                        wait_s = base_wait + random.uniform(1.0, 4.0)
                        logger.warning(
                            f"  ⏳ Transient TTS error on attempt {attempt + 1}/{MAX_TTS_ATTEMPTS} "
                            f"({api_err}); waiting {wait_s:.1f}s before retry..."
                        )
                        time.sleep(wait_s)
                    else:
                        raise

            audio_bytes = None
            for part in resp.candidates[0].content.parts:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    audio_bytes = part.inline_data.data
                    break

            if not audio_bytes:
                raise ValueError("No audio returned from Gemini TTS.")

            if audio_bytes[:4] == b"RIFF":
                wav_path.write_bytes(audio_bytes)
            else:
                raw_pcm_to_wav(audio_bytes, wav_path)
            hash_path.write_text(expected_hash, encoding="utf-8")
            made_api_call_prev = True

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
