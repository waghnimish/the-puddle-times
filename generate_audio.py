"""
generate_audio.py — The Puddle Times
Stage 3a: Daily Story Voice Synthesis (Nika via gemini-3.8-flash-tts)

Reads script.md (after Gate 2 review) and synthesizes strictly the 5 daily story
segments (5 API calls/day total). Intro and Closing Climate Vitals audio come from
permanent cached Nika + dotara assets in assets/branding/.

Usage:
    uv run python generate_audio.py
"""

import json
import logging
import os
import re
import sys
import time
import wave
from pathlib import Path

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
AUDIO_DIR = Path("assets/audio")
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Nika"
RATE_LIMIT_DELAY = 1.5  # gentle spacing between TTS calls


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
    for old_wav in AUDIO_DIR.glob("*.wav"):
        old_wav.unlink()

    stories = parse_script_stories(SCRIPT_FILE)
    if not stories:
        logger.error("Could not parse any story segments from script.md.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    manifest = []

    logger.info(f"Synthesizing {len(stories)} daily stories with {TTS_MODEL} / {TTS_VOICE}...")

    for idx, story in enumerate(stories):
        wav_path = AUDIO_DIR / f"story_{story['index']:02d}.wav"
        logger.info(f"Synthesizing [{story['index']}/{len(stories)}]: {story['headline'][:55]}...")

        try:
            resp = client.models.generate_content(
                model=TTS_MODEL,
                contents=story["vo_text"],
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=TTS_VOICE)
                        )
                    ),
                ),
            )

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

            logger.info(f"  ✓ Saved: {wav_path.name}")
            manifest.append({
                "index": story["index"],
                "headline": story["headline"],
                "timecode": story["timecode"],
                "vo_text": story["vo_text"],
                "audio_file": str(wav_path),
            })

            if idx < len(stories) - 1:
                time.sleep(RATE_LIMIT_DELAY)

        except Exception as e:
            logger.error(f"  ✗ Failed to synthesize Story {story['index']}: {e}")
            sys.exit(1)

    manifest_file = AUDIO_DIR / "audio_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"✅ Generated audio manifest: {manifest_file}")


if __name__ == "__main__":
    generate_audio()
