"""
build_video.py — The Puddle Times
Stage 3b: Final Vertical Video Assembly (E1-C Design System)

Assembles:
  - Dynamic-dated Start Banner (2A) using cached Escher ripple frames + intro_audio.wav
    (skipped cleanly when `--cold-open` is passed for ad/promo cuts)
  - 5 Story segments inside the locked 984x920 E1-C editorial frame with multi-image
    slideshows, Ken Burns motion inside the window, character-weighted subtitles,
    -16 LUFS voice loudness normalization, and progress bar
  - 4 Switchovers (3A puddle ripple pulse + switchover_jaltarang.wav) strictly between stories
  - Dynamic Closing Climate Vitals Banner (4B Hybrid) + cached outro_audio.wav

Usage:
    uv run python build_video.py
    uv run python build_video.py --cold-open
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from PIL import Image

from design_system import (
    FPS,
    INNER_H,
    INNER_W,
    INNER_X,
    INNER_Y,
    compose_closing_vitals_frame,
    compose_start_banner_frame,
    compose_story_frame,
    fit_media_to_locked_frame,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
INTRO_DURATION_SEC = float(os.environ.get("INTRO_DURATION_SEC", "1.8"))
AUDIO_DIR = Path("assets/audio")
IMAGE_DIR = Path("assets/images")
BRANDING_DIR = Path("assets/branding")
OUTPUT_DIR = Path("output")
RENDER_META_FILE = OUTPUT_DIR / "render_meta.json"
META_FILE = Path("script_meta.json")
SCRIPT_FILE = Path("script.md")
SHORTLIST_FILE = Path("shortlist.json")
ESCHER_PATH = IMAGE_DIR / "puddle_motif.png"

OUTRO_CTA_TEXT = "Like, share, and follow The Puddle Times for your daily climate digest."


def get_audio_duration(file_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(res.stdout.strip())
    except Exception as e:
        logger.error(f"Failed to probe {file_path}: {e}")
        return 0.0


def _is_video_url(url: str) -> bool:
    low = url.lower().split("?")[0]
    return low.endswith((".mp4", ".mov", ".webm"))


def download_valid_media(url: str, dest_base: Path) -> Path | None:
    """Download an image (>= 300x200) or video clip with retries and return its saved Path, or None."""
    import time
    for attempt in range(3):
        try:
            resp = requests.get(
                url,
                timeout=25,
                headers={"User-Agent": "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)"},
            )
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if _is_video_url(url) or "video/" in ctype:
                dest = dest_base.with_suffix(".mp4")
                dest.write_bytes(resp.content)
                if get_audio_duration(dest) > 0.5:
                    return dest
                return None
            dest = dest_base.with_suffix(".jpg")
            dest.write_bytes(resp.content)
            with Image.open(dest) as im:
                w, h = im.size
                if w < 300 or h < 200:
                    logger.info(f"  Skipping tiny image ({w}x{h}): {url[:60]}")
                    return None
            return dest
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            logger.warning(f"  Failed to download {url[:60]}: {e}")
    return None


def split_subtitle_chunks(text: str, words_per_chunk: int = 11) -> list[str]:
    """Split a voiceover paragraph into crisp, readable 2-line subtitle chunks."""
    words = text.split()
    if not words:
        return [""]
    chunks = []
    cur = []
    for w in words:
        cur.append(w)
        # Prefer natural sentence/clause breaks when chunk is near target size
        is_break = w.endswith((".", "!", "?", ";", ",")) and len(cur) >= 6
        if len(cur) >= words_per_chunk or is_break:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if chunks and len(cur) <= 3:
            chunks[-1] = chunks[-1] + " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def subtitle_chunk_weight(chunk: str) -> int:
    """
    Estimate spoken duration weight of a subtitle chunk using character length
    plus natural cadence pauses on commas/semicolons and sentence-ending stops.
    """
    clean = re.sub(r"\s+", "", chunk)
    char_count = max(1, len(clean))
    minor_pauses = sum(chunk.count(p) for p in (",", ";", ":", "—", "–"))
    major_pauses = sum(chunk.count(p) for p in (".", "!", "?"))
    return char_count + 6 * minor_pauses + 12 * major_pauses


def parse_gate2_vitals_overrides(script_path: Path, meta: dict) -> dict:
    """Allow manual Gate 2 edits in script.md to override Closing Climate Vitals fields."""
    vitals = dict(meta.get("key_stat", {}))
    if not script_path.exists():
        return vitals
    content = script_path.read_text(encoding="utf-8")
    m_num = re.search(r"-\s*\*\*Stat:\*\*\s*(.+)", content)
    m_desc = re.search(r"-\s*\*\*Description:\*\*\s*(.+)", content)
    m_src = re.search(r"-\s*\*\*Source:\*\*\s*(.+)", content)
    if m_num:
        vitals["number"] = m_num.group(1).strip()
    if m_desc:
        vitals["description"] = m_desc.group(1).strip()
    if m_src:
        vitals["source"] = m_src.group(1).strip()
    return vitals


def encode_frames_with_audio(
    frames_dir: Path,
    audio_path: Path,
    duration: float,
    out_mp4: Path,
    normalize_loudness: bool = False,
    fade_out_sec: float = 0.0,
):
    """
    Encode numbered frames + audio into uniform 1080x1920 25fps H.264/AAC MP4.
    Applies -16 LUFS broadcast loudness normalization strictly on daily TTS story
    segments while leaving pre-mixed intro/outro music ducking untouched.
    """
    af_chain = "aresample=44100,aformat=channel_layouts=stereo"
    if normalize_loudness:
        af_chain = f"loudnorm=I=-16:TP=-1.5:LRA=11,{af_chain}"
    if fade_out_sec > 0.0:
        fade_start = max(0.0, duration - fade_out_sec)
        af_chain = f"{af_chain},afade=t=out:st={fade_start:.2f}:d={fade_out_sec:.2f}"
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(FPS),
        "-i", str(frames_dir / "frame_%05d.jpg"),
        "-i", str(audio_path),
        "-af", af_chain,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{duration:.3f}",
        str(out_mp4),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def render_dynamic_intro(
    out_mp4: Path,
    intro_duration_sec: float | None = None,
    total_stories: int = 5,
) -> float:
    intro_audio = BRANDING_DIR / "intro_audio.wav"
    intro_music = BRANDING_DIR / "intro_music.wav"
    ripple_mats = sorted((BRANDING_DIR / "ripple_cycle").glob("ripple_*.png"))
    if not intro_audio.exists() or not ripple_mats:
        logger.error("Cached branding intro assets missing. Run build_branding.py first.")
        sys.exit(1)

    target_dur = INTRO_DURATION_SEC if intro_duration_sec is None else float(intro_duration_sec)
    duration = max(0.5, target_dur)
    is_short_intro = duration < 3.5
    chosen_audio = intro_music if (is_short_intro and intro_music.exists()) else intro_audio
    show_subtitle = not is_short_intro

    total_frames = max(1, int(round(duration * FPS)))
    date_label = datetime.now(IST).strftime("%A · %d %b %Y")
    escher_art = Image.open(ESCHER_PATH).convert("RGB")
    base_banner = compose_start_banner_frame(
        escher_art,
        date_label,
        phase=0.0,
        show_subtitle=show_subtitle,
        total_stories=total_stories,
    )

    cached_frames = []
    for r_path in ripple_mats:
        fr = base_banner.copy()
        fr.paste(Image.open(r_path), (INNER_X, INNER_Y))
        cached_frames.append(fr)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx in range(total_frames):
            cached_frames[idx % len(cached_frames)].save(tmp_dir / f"frame_{idx:05d}.jpg", quality=90)
        encode_frames_with_audio(
            tmp_dir,
            chosen_audio,
            duration,
            out_mp4,
            normalize_loudness=False,
            fade_out_sec=0.35,
        )
    return duration


def render_story_switchover(
    incoming_idx: int,
    total_stories: int,
    incoming_source: str,
    incoming_headline: str,
    progress_frac: float,
    out_mp4: Path,
) -> float:
    """Render 0.56s 3A Escher puddle ripple pulse + switchover_jaltarang.wav ticking to next story."""
    jaltarang_wav = BRANDING_DIR / "switchover_jaltarang.wav"
    switch_mats = sorted((BRANDING_DIR / "switchover_frames").glob("switch_*.png"))
    if not jaltarang_wav.exists() or not switch_mats:
        logger.error("Cached switchover assets missing. Run build_branding.py first.")
        sys.exit(1)

    duration = len(switch_mats) / FPS
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, sw_path in enumerate(switch_mats):
            frame = compose_story_frame(
                Image.open(sw_path),
                story_idx=incoming_idx,
                total_stories=total_stories,
                source_name=incoming_source,
                headline=incoming_headline,
                subtitle="",
                progress_frac=progress_frac,
            )
            frame.save(tmp_dir / f"frame_{idx:05d}.jpg", quality=90)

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
    return duration


def _extract_video_frames(
    mp4_path: Path,
    out_dir: Path,
    max_sec: float = 7.0,
    target_size: tuple[int, int] = (INNER_W, INNER_H),
) -> list[Image.Image]:
    """
    Decode exactly max_sec of an MP4 B-roll clip at FPS:
      - strips source audio (-an)
      - smoothly loops shorter clips (-stream_loop -1)
      - scales and center-crops to target_size
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tw, th = target_size
    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1",
        "-i", str(mp4_path),
        "-t", f"{max_sec:.2f}",
        "-an",
        "-vf", f"fps={FPS},scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th}",
        "-q:v", "3", str(out_dir / "v_%04d.jpg"),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    paths = sorted(out_dir.glob("v_*.jpg"))
    return [Image.open(p).convert("RGB") for p in paths]


def render_story_segment(
    story_idx: int,
    total_stories: int,
    source_name: str,
    headline: str,
    vo_text: str,
    image_paths: list[Path],
    audio_path: Path,
    base_progress: float,
    span_progress: float,
    out_mp4: Path,
) -> float:
    """Render one story byte with multi-cut images/video clips, Ken Burns zoom, and timed subtitles."""
    duration = get_audio_duration(audio_path)
    if duration <= 0:
        duration = 18.0
    total_frames = max(1, int(round(duration * FPS)))

    chunks = split_subtitle_chunks(vo_text)
    chunk_weights = [subtitle_chunk_weight(c) for c in chunks]
    total_weight = max(1, sum(chunk_weights))
    chunk_boundaries = []
    acc = 0
    for w in chunk_weights:
        acc += w
        chunk_boundaries.append(acc / total_weight)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        media_slots: list[tuple[str, object]] = []
        beat_dur = duration / max(1, len(image_paths))
        for slot_i, p in enumerate(image_paths):
            if p.suffix.lower() in (".mp4", ".mov", ".webm"):
                v_frames = _extract_video_frames(p, tmp_dir / f"vslot_{slot_i}", max_sec=beat_dur)
                if v_frames:
                    media_slots.append(("video", v_frames))
            else:
                media_slots.append(("image", fit_media_to_locked_frame(Image.open(p))))

        if not media_slots:
            media_slots = [("image", fit_media_to_locked_frame(Image.open(ESCHER_PATH)))]

        n_imgs = len(media_slots)
        for f_idx in range(total_frames):
            t_frac = f_idx / max(1, total_frames - 1)

            # Active slideshow / video slot
            img_slot = min(n_imgs - 1, int(t_frac * n_imgs))
            local_start = img_slot / n_imgs
            local_frac = (t_frac - local_start) * n_imgs
            kind, payload = media_slots[img_slot]

            if kind == "video":
                v_frames = payload
                slot_f = int(local_frac * len(v_frames)) % len(v_frames)
                window_img = v_frames[slot_f]
            else:
                # Subtle inner Ken Burns zoom (1.00 -> 1.06) inside locked 956x892 window
                scale = 1.0 + 0.06 * local_frac
                zw, zh = int(INNER_W * scale), int(INNER_H * scale)
                zoomed = payload.resize((zw, zh), Image.Resampling.BILINEAR)
                crop_x = (zw - INNER_W) // 2
                crop_y = (zh - INNER_H) // 2
                window_img = zoomed.crop((crop_x, crop_y, crop_x + INNER_W, crop_y + INNER_H))

            # Active subtitle chunk
            chunk_idx = 0
            for c_i, b in enumerate(chunk_boundaries):
                if t_frac <= b:
                    chunk_idx = c_i
                    break
            else:
                chunk_idx = len(chunks) - 1

            frame = compose_story_frame(
                window_img,
                story_idx=story_idx,
                total_stories=total_stories,
                source_name=source_name,
                headline=headline,
                subtitle=chunks[chunk_idx],
                progress_frac=base_progress + span_progress * t_frac,
            )
            frame.save(tmp_dir / f"frame_{f_idx:05d}.jpg", quality=90)

        encode_frames_with_audio(tmp_dir, audio_path, duration, out_mp4, normalize_loudness=True)
    return duration


def render_dynamic_outro(vitals: dict, baselines: dict, out_mp4: Path) -> float:
    outro_audio = BRANDING_DIR / "outro_audio.wav"
    if not outro_audio.exists():
        logger.error("Cached outro_audio.wav missing. Run build_branding.py first.")
        sys.exit(1)

    duration = get_audio_duration(outro_audio)
    total_frames = max(1, int(round(duration * FPS)))
    cta_start_frame = int(2.6 * FPS)

    common_kwargs = dict(
        key_stat_num=vitals.get("number", "426.8 ppm"),
        key_stat_desc=vitals.get("description", "Atmospheric carbon dioxide reaches a new seasonal baseline."),
        key_stat_source=vitals.get("source", "NOAA / COPERNICUS"),
        co2_ppm=baselines.get("co2_ppm", "431.3"),
        sea_ice_mkm2=baselines.get("sea_ice_mkm2", "10.53"),
        sea_level_mm=baselines.get("sea_level_mm", "+85.0"),
        ocean_temp_c=baselines.get("ocean_temp_c", "+1.12"),
    )
    frame_no_sub = compose_closing_vitals_frame(**common_kwargs, subtitle="")
    frame_with_sub = compose_closing_vitals_frame(**common_kwargs, subtitle=OUTRO_CTA_TEXT)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx in range(total_frames):
            im = frame_no_sub if idx < cta_start_frame else frame_with_sub
            im.save(tmp_dir / f"frame_{idx:05d}.jpg", quality=90)
        encode_frames_with_audio(tmp_dir, outro_audio, duration, out_mp4, normalize_loudness=False)
    return duration


def build_final_video(cold_open: bool = False):
    manifest_path = AUDIO_DIR / "audio_manifest.json"
    if not manifest_path.exists():
        logger.error("audio_manifest.json not found. Run generate_audio.py first.")
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads(META_FILE.read_text(encoding="utf-8")) if META_FILE.exists() else {}
    shortlist = json.loads(SHORTLIST_FILE.read_text(encoding="utf-8")) if SHORTLIST_FILE.exists() else []

    vitals = parse_gate2_vitals_overrides(SCRIPT_FILE, meta)
    baselines = meta.get("baselines", {
        "co2_ppm": "431.3",
        "sea_ice_mkm2": "10.53",
        "sea_level_mm": "+85.0",
        "ocean_temp_c": "+1.12",
    })
    meta_stories = meta.get("stories", [])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    downloaded_temps: list[Path] = []
    total_duration = 0.0

    # 1. Start Banner (2A) — skipped completely when `--cold-open` is active
    total_stories = len(manifest)
    intro_dur = 0.0
    if cold_open:
        logger.info("⚡ Cold-open mode active: skipping Start Banner so Story 1 opens at 0:00.")
    else:
        intro_clip = OUTPUT_DIR / "temp_00_intro.mp4"
        logger.info(f"🎬 Rendering Start Banner (2A, {INTRO_DURATION_SEC:.2f}s)...")
        intro_dur = render_dynamic_intro(intro_clip, total_stories=total_stories)
        total_duration += intro_dur
        clips.append(intro_clip)

    # 2. Stories + Switchovers strictly between stories
    prog_start = 0.0 if cold_open else 0.05
    prog_span = 0.90 if cold_open else 0.85
    story_durations: list[float] = []
    switchover_dur = 0.0

    for idx, seg in enumerate(manifest):
        s_num = idx + 1
        meta_s = meta_stories[idx] if idx < len(meta_stories) else {}
        short_s = shortlist[idx] if idx < len(shortlist) else {}

        source_name = meta_s.get("source_name") or short_s.get("source_name") or "CLIMATE NEWS"
        headline = seg.get("headline") or meta_s.get("headline") or short_s.get("title") or f"Story {s_num}"
        audio_file = Path(seg["audio_file"])

        # Switchover 3A before stories 2..5
        if idx > 0:
            sw_clip = OUTPUT_DIR / f"temp_sw_{s_num:02d}.mp4"
            logger.info(f"💧 Rendering 3A Switchover → Story {s_num}...")
            sw_d = render_story_switchover(
                incoming_idx=s_num,
                total_stories=total_stories,
                incoming_source=source_name,
                incoming_headline=headline,
                progress_frac=prog_start + prog_span * (idx / total_stories),
                out_mp4=sw_clip,
            )
            switchover_dur = sw_d
            total_duration += sw_d
            clips.append(sw_clip)

        # Gather up to 3 valid visuals (images or MP4 B-roll) for this story
        urls = list(meta_s.get("image_urls") or short_s.get("image_urls") or [])
        if not urls and short_s.get("image_url"):
            urls = [short_s["image_url"]]

        story_img_paths: list[Path] = []
        for u_idx, url in enumerate(urls):
            if len(story_img_paths) >= 3:
                break
            dest_base = OUTPUT_DIR / f"temp_dl_{s_num:02d}_{u_idx}"
            saved = download_valid_media(url, dest_base)
            if saved is not None:
                story_img_paths.append(saved)
                downloaded_temps.append(saved)

        if not story_img_paths:
            # Last-resort Wikimedia Commons lookup before falling back to Escher motif
            try:
                from research_script import _fetch_wikimedia_images
                b_queries = meta_s.get("broll_queries") or []
                wiki_query = (b_queries[0] if b_queries else "") or meta_s.get("broll_query") or headline
                for w_idx, w_url in enumerate(
                    _fetch_wikimedia_images(
                        wiki_query,
                        positive_prompt=f"News photograph of {headline}",
                        max_items=3,
                    )
                ):
                    dest_base = OUTPUT_DIR / f"temp_wiki_{s_num:02d}_{w_idx}"
                    saved = download_valid_media(w_url, dest_base)
                    if saved is not None:
                        story_img_paths.append(saved)
                        downloaded_temps.append(saved)
            except Exception as we:
                logger.warning(f"  Wikimedia fallback failed for Story {s_num}: {we}")

        if not story_img_paths:
            # Final fallback to local puddle_motif.png
            story_img_paths = [ESCHER_PATH]

        story_clip = OUTPUT_DIR / f"temp_story_{s_num:02d}.mp4"
        logger.info(f"📰 Rendering Story {s_num}/{total_stories} ({len(story_img_paths)} visual(s)): {headline[:45]}...")
        seg_dur = render_story_segment(
            story_idx=s_num,
            total_stories=total_stories,
            source_name=source_name,
            headline=headline,
            vo_text=seg["vo_text"],
            image_paths=story_img_paths,
            audio_path=audio_file,
            base_progress=prog_start + prog_span * (idx / total_stories),
            span_progress=prog_span / total_stories,
            out_mp4=story_clip,
        )
        story_durations.append(round(seg_dur, 3))
        total_duration += seg_dur
        clips.append(story_clip)

    # 3. Closing Climate Vitals Banner (4B Hybrid)
    outro_clip = OUTPUT_DIR / "temp_99_outro.mp4"
    logger.info("📊 Rendering Closing Climate Vitals Banner (4B)...")
    total_duration += render_dynamic_outro(vitals, baselines, outro_clip)
    clips.append(outro_clip)

    # 4. Concatenate all segments
    concat_list = OUTPUT_DIR / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{c.name}'" for c in clips), encoding="utf-8")
    final_output = OUTPUT_DIR / "daily_digest.mp4"

    concat_cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(final_output),
    ]
    logger.info("🎬 Stitching final vertical video...")
    subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    # Cleanup temp files
    for c in clips:
        c.unlink(missing_ok=True)
    for d in downloaded_temps:
        d.unlink(missing_ok=True)
    concat_list.unlink(missing_ok=True)

    final_dur = get_audio_duration(final_output)
    thumb_offset_ms = 1000 if cold_open else int(round((intro_dur + 1.2) * 1000))
    RENDER_META_FILE.write_text(
        json.dumps(
            {
                "cold_open": cold_open,
                "thumb_offset_ms": thumb_offset_ms,
                "intro_duration_sec": round(intro_dur, 3),
                "switchover_duration_sec": round(switchover_dur, 3),
                "story_durations_sec": story_durations,
                "duration_sec": round(final_dur, 2),
                "rendered_at": datetime.now(IST).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(f"🎉 Final video assembled: {final_output} ({final_dur:.2f}s)")
    if final_dur > 120.0:
        logger.warning(f"⚠️ Video duration ({final_dur:.2f}s) exceeds 120s! Trim script.md VO word count slightly.")

    print("\n" + "=" * 60)
    print(f"🎬 Daily digest assembled : {final_output.resolve()}")
    print(f"⚡ Mode                   : {'Cold-Open (0:00 Story 1)' if cold_open else 'Standard (with Start Banner)'}")
    print(f"⏱️  Total Duration        : {final_dur:.2f}s / 120.0s limit")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="The Puddle Times — Stage 3b Video Builder")
    parser.add_argument(
        "--cold-open",
        action="store_true",
        help="Skip Start Banner so Story 1 opens immediately at 0:00 (ideal for boosted cuts)",
    )
    args = parser.parse_args()
    build_final_video(cold_open=args.cold_open)


if __name__ == "__main__":
    main()
