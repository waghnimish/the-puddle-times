"""
build_branding.py — The Puddle Times
Permanent Branding Asset Builder

1. Caches the fixed Intro & Outro voiceovers (Nika via gemini-3.8-flash-tts)
   only if not already present (zero wasted tokens on reruns).
2. Pre-renders the Escher puddle ripple cycle frames (956x892 matted) and the
   3A switchover pulse frames for instant daily video assembly.
3. Mixes intro_vo + intro_music and outro_vo + outro_music with clean ducking
   and builds permanent reference clips in assets/branding/:
   - intro.mp4      (~4.5s)
   - switchover.mp4 (~0.56s, paired with switchover_jaltarang.wav)
   - outro.mp4      (~9.2s, Closing Climate Vitals 4B sample + Nika CTA)

Usage:
    uv run python build_branding.py
"""

import logging
import os
import subprocess
import sys
import tempfile
import wave
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw

from design_system import (
    FPS,
    INNER_X,
    INNER_Y,
    apply_puddle_ripples,
    compose_closing_vitals_frame,
    compose_start_banner_frame,
    compose_story_frame,
    fit_puddle_art,
    render_puddle_matted_frame,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s %(message)s")
logger = logging.getLogger(__name__)

IMAGE_DIR = Path("assets/images")
BRANDING_DIR = Path("assets/branding")
RIPPLE_CACHE_DIR = BRANDING_DIR / "ripple_cycle"
SWITCH_CACHE_DIR = BRANDING_DIR / "switchover_frames"

TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Nika"

INTRO_TEXT = "Here is today's edition of The Puddle Times."
OUTRO_TEXT = "Like, share, and follow The Puddle Times for your daily climate digest."


def get_audio_duration(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def raw_pcm_to_wav(pcm_data: bytes, wav_path: Path, sample_rate: int = 24000):
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_data)


def save_tts_audio(text: str, client: genai.Client, output_wav: Path):
    """Synthesize text using Nika on gemini-3.8-flash-tts and save valid WAV."""
    if output_wav.exists() and output_wav.stat().st_size > 1000:
        logger.info(f"Using cached voiceover: {output_wav.name} (0 tokens)")
        return

    logger.info(f"Synthesizing [{TTS_MODEL} / {TTS_VOICE}]: \"{text}\"")
    resp = client.models.generate_content(
        model=TTS_MODEL,
        contents=text,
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
        raise ValueError("No audio data returned from Gemini TTS.")

    if audio_bytes[:4] == b"RIFF":
        output_wav.write_bytes(audio_bytes)
    else:
        raw_pcm_to_wav(audio_bytes, output_wav)
    logger.info(f"✓ Saved voiceover: {output_wav}")


def build_ripple_caches(puddle_path: Path):
    """Pre-render 50 matted puddle ripple frames (2s loop) + 14 switchover pulse frames."""
    puddle_art = Image.open(puddle_path).convert("RGB")
    art_resized = fit_puddle_art(puddle_art)

    # 1. Start Banner matted ripple cycle (50 frames = 2.0s @ 25fps)
    RIPPLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cycle_count = 50
    existing = list(RIPPLE_CACHE_DIR.glob("ripple_*.png"))
    if len(existing) < cycle_count:
        logger.info("Pre-rendering 50-frame puddle ripple cycle (0 tokens)...")
        for idx in range(cycle_count):
            rippled = apply_puddle_ripples(art_resized, phase=idx / cycle_count, num_rings=2, strength=9.5)
            mat = render_puddle_matted_frame(rippled)
            mat.save(RIPPLE_CACHE_DIR / f"ripple_{idx:03d}.png")
    else:
        logger.info("Using cached 50-frame Start Banner ripple cycle.")

    # 2. Switchover 3A pulse frames (14 frames = 0.56s @ 25fps)
    SWITCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    switch_count = 14
    existing_sw = list(SWITCH_CACHE_DIR.glob("switch_*.png"))
    if len(existing_sw) < switch_count:
        logger.info("Pre-rendering 14-frame 3A switchover pulse (0 tokens)...")
        for idx in range(switch_count):
            phase = 0.12 + 0.68 * (idx / max(1, switch_count - 1))
            rippled = apply_puddle_ripples(art_resized, phase=phase, num_rings=1, strength=14.0)
            mat = render_puddle_matted_frame(rippled)
            mat.save(SWITCH_CACHE_DIR / f"switch_{idx:03d}.png")
    else:
        logger.info("Using cached 14-frame switchover pulse.")


def mix_intro_audio(intro_music: Path, intro_vo: Path, out_wav: Path) -> float:
    """Mix dotara intro music with smooth sidechain ducking behind Nika's intro VO (~4.8s)."""
    vo_dur = get_audio_duration(intro_vo)
    total_dur = max(4.7, vo_dur + 1.15)  # ~0.45s lead + VO + ~0.70s smooth fade-out
    fade_start = max(0.5, total_dur - 0.95)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(intro_music),
        "-i", str(intro_vo),
        "-filter_complex",
        f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.52,"
        f"afade=t=out:st={fade_start:.2f}:d=0.95[m];"
        f"[1:a]aresample=44100,aformat=channel_layouts=stereo,adelay=450|450,volume=1.08,asplit=2[v_sc][v_mix];"
        f"[m][v_sc]sidechaincompress=threshold=0.015:ratio=6:attack=100:release=420[m_duck];"
        f"[m_duck][v_mix]amix=inputs=2:duration=longest:normalize=0,atrim=0:{total_dur:.2f}[out]",
        "-map", "[out]", "-c:a", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return total_dur


def mix_outro_audio(outro_music: Path, outro_vo: Path, out_wav: Path) -> float:
    """
    Mix dotara outro music (~2.6s instrumental lead to read the Climate Vitals card)
    with smooth sidechain ducking under Nika's closing CTA, resolving naturally.
    """
    music_dur = get_audio_duration(outro_music)
    vo_dur = get_audio_duration(outro_vo)
    vo_delay_ms = 2600
    vo_end = 2.6 + vo_dur
    total_dur = max(music_dur, vo_end + 1.4)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(outro_music),
        "-i", str(outro_vo),
        "-filter_complex",
        f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.58[m];"
        f"[1:a]aresample=44100,aformat=channel_layouts=stereo,adelay={vo_delay_ms}|{vo_delay_ms},volume=1.08,asplit=2[v_sc][v_mix];"
        f"[m][v_sc]sidechaincompress=threshold=0.015:ratio=6:attack=120:release=480[m_duck];"
        f"[m_duck][v_mix]amix=inputs=2:duration=longest:normalize=0,atrim=0:{total_dur:.2f}[out]",
        "-map", "[out]", "-c:a", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return total_dur


def render_intro_video(escher_path: Path, intro_audio: Path, duration: float, out_mp4: Path, date_label: str):
    escher_art = Image.open(escher_path).convert("RGB")
    # Build static outer Start Banner shell once, then composite cached ripple mats
    base_banner = compose_start_banner_frame(escher_art, date_label, phase=0.0)
    ripple_mats = sorted(RIPPLE_CACHE_DIR.glob("ripple_*.png"))
    total_frames = int(round(duration * FPS))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cached_full = []
        for r_path in ripple_mats:
            frame = base_banner.copy()
            frame.paste(Image.open(r_path), (INNER_X, INNER_Y))
            cached_full.append(frame)

        for idx in range(total_frames):
            cached_full[idx % len(cached_full)].save(tmp_dir / f"frame_{idx:05d}.jpg", quality=92)

        cmd = [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%05d.jpg"),
            "-i", str(intro_audio),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}",
            str(out_mp4),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def render_switchover_video(jaltarang_wav: Path, out_mp4: Path):
    switch_mats = sorted(SWITCH_CACHE_DIR.glob("switch_*.png"))
    duration = len(switch_mats) / FPS  # 0.56s

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, sw_path in enumerate(switch_mats):
            frame = compose_story_frame(
                Image.open(sw_path),
                story_idx=2,
                total_stories=5,
                source_name="NEXT STORY",
                headline="Puddle Ripple Switchover Preview",
                subtitle="",
                progress_frac=0.35,
            )
            frame.save(tmp_dir / f"frame_{idx:05d}.jpg", quality=92)

        cmd = [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%05d.jpg"),
            "-i", str(jaltarang_wav),
            "-af", f"aresample=44100,aformat=channel_layouts=stereo,afade=t=out:st={duration-0.12:.2f}:d=0.12",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}",
            str(out_mp4),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def render_outro_video(outro_audio: Path, duration: float, out_mp4: Path):
    """Render reference Closing Banner 4B MP4 (no subtitle for first 2.6s, then CTA subtitle)."""
    total_frames = int(round(duration * FPS))
    cta_start_frame = int(2.6 * FPS)

    frame_no_sub = compose_closing_vitals_frame(
        key_stat_num="4×",
        key_stat_desc="Projected surge in extreme hourly heat events globally, hitting low-income regions hardest.",
        key_stat_source="NATURE CLIMATE CHANGE",
        subtitle="",
    )
    frame_with_sub = compose_closing_vitals_frame(
        key_stat_num="4×",
        key_stat_desc="Projected surge in extreme hourly heat events globally, hitting low-income regions hardest.",
        key_stat_source="NATURE CLIMATE CHANGE",
        subtitle=OUTRO_TEXT,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx in range(total_frames):
            im = frame_no_sub if idx < cta_start_frame else frame_with_sub
            im.save(tmp_dir / f"frame_{idx:05d}.jpg", quality=92)

        cmd = [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%05d.jpg"),
            "-i", str(outro_audio),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}",
            str(out_mp4),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not found in .env")
        sys.exit(1)

    BRANDING_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)

    puddle_img = IMAGE_DIR / "puddle_motif.png"
    intro_music = BRANDING_DIR / "intro_music.wav"
    outro_music = BRANDING_DIR / "outro_music.wav"
    jaltarang_wav = BRANDING_DIR / "switchover_jaltarang.wav"

    for req in [puddle_img, intro_music, outro_music, jaltarang_wav]:
        if not req.exists():
            logger.error(f"Required branding asset missing: {req}")
            sys.exit(1)

    # 1. Voiceovers (intro_vo.wav & outro_vo.wav already cached; 0 tokens)
    intro_vo = BRANDING_DIR / "intro_vo.wav"
    outro_vo = BRANDING_DIR / "outro_vo.wav"
    save_tts_audio(INTRO_TEXT, client, intro_vo)
    save_tts_audio(OUTRO_TEXT, client, outro_vo)

    # 2. Pre-render puddle ripple & switchover pulse frames
    build_ripple_caches(puddle_img)

    # 3. Mix permanent Intro & Outro audio stems (music + Nika VO)
    intro_audio = BRANDING_DIR / "intro_audio.wav"
    outro_audio = BRANDING_DIR / "outro_audio.wav"
    intro_dur = mix_intro_audio(intro_music, intro_vo, intro_audio)
    outro_dur = mix_outro_audio(outro_music, outro_vo, outro_audio)

    # 4. Compile permanent preview/reference clips
    date_label = datetime.now().strftime("%A · %d %b %Y")
    intro_mp4 = BRANDING_DIR / "intro.mp4"
    switch_mp4 = BRANDING_DIR / "switchover.mp4"
    outro_mp4 = BRANDING_DIR / "outro.mp4"

    logger.info(f"Rendering Intro clip ({intro_dur:.2f}s)...")
    render_intro_video(puddle_img, intro_audio, intro_dur, intro_mp4, date_label)

    logger.info("Rendering Switchover clip (0.56s)...")
    render_switchover_video(jaltarang_wav, switch_mp4)

    logger.info(f"Rendering Outro clip ({outro_dur:.2f}s)...")
    render_outro_video(outro_audio, outro_dur, outro_mp4)

    print("\n" + "=" * 60)
    print("🎨 Permanent branding artefacts compiled successfully!")
    print(f"   Intro      : {intro_mp4.resolve()} ({intro_dur:.2f}s)")
    print(f"   Switchover : {switch_mp4.resolve()} (0.56s)")
    print(f"   Outro      : {outro_mp4.resolve()} ({outro_dur:.2f}s)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
