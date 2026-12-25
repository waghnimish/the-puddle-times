import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import build_video
import design_system
import generate_audio
import publish
import research_script
import scraper


class TestPreflightHardening(unittest.TestCase):
    def test_short_intro_uses_music_no_subtitle_and_fade_out_while_full_intro_keeps_speech(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bdir = tmp / "branding"
            rdir = bdir / "ripple_cycle"
            rdir.mkdir(parents=True)
            (bdir / "intro_audio.wav").write_bytes(b"audio")
            (bdir / "intro_music.wav").write_bytes(b"music")
            escher = tmp / "puddle.png"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(escher)
            Image.new("RGB", (design_system.INNER_W, design_system.INNER_H)).save(rdir / "ripple_00.png")

            with (
                patch.object(build_video, "BRANDING_DIR", bdir),
                patch.object(build_video, "ESCHER_PATH", escher),
                patch("build_video.compose_start_banner_frame", return_value=Image.new("RGB", (design_system.CANVAS_W, design_system.CANVAS_H))) as mock_banner,
                patch("build_video.encode_frames_with_audio") as mock_enc,
            ):
                dur_short = build_video.render_dynamic_intro(tmp / "short.mp4", intro_duration_sec=1.8, total_stories=4)
                self.assertAlmostEqual(dur_short, 1.8, places=2)
                self.assertEqual(mock_banner.call_args.kwargs["show_subtitle"], False)
                self.assertEqual(mock_banner.call_args.kwargs["total_stories"], 4)
                self.assertEqual(mock_enc.call_args.args[1], bdir / "intro_music.wav")
                self.assertAlmostEqual(mock_enc.call_args.kwargs["fade_out_sec"], 0.35, places=2)

                dur_full = build_video.render_dynamic_intro(tmp / "full.mp4", intro_duration_sec=4.7, total_stories=5)
                self.assertAlmostEqual(dur_full, 4.7, places=2)
                self.assertEqual(mock_banner.call_args.kwargs["show_subtitle"], True)
                self.assertEqual(mock_banner.call_args.kwargs["total_stories"], 5)
                self.assertEqual(mock_enc.call_args.args[1], bdir / "intro_audio.wav")
                self.assertAlmostEqual(mock_enc.call_args.kwargs["fade_out_sec"], 0.35, places=2)

        # Verify afade filter string emitted by encode_frames_with_audio
        with patch("build_video.subprocess.run") as mock_run:
            build_video.encode_frames_with_audio(
                Path("frames"), Path("intro_music.wav"), 1.8, Path("out.mp4"), fade_out_sec=0.35
            )
        cmd_str = " ".join(mock_run.call_args.args[0])
        self.assertIn("afade=t=out:st=1.45:d=0.35", cmd_str)

    def test_riff_wav_boundary_pause_matches_raw_pcm_and_hash_includes_pause(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x01\x00" * 2400)  # 100ms
        riff_bytes = buf.getvalue()

        padded_riff = generate_audio.append_boundary_pause_riff(riff_bytes, pause_ms=400)
        with wave.open(io.BytesIO(padded_riff), "rb") as r:
            self.assertEqual(r.getframerate(), 24000)
            self.assertEqual(r.getnframes(), 2400 + 9600)

        with patch.object(generate_audio, "STORY_BOUNDARY_PAUSE_MS", 400):
            h400 = generate_audio._vo_sha256("Hello world")
        with patch.object(generate_audio, "STORY_BOUNDARY_PAUSE_MS", 250):
            h250 = generate_audio._vo_sha256("Hello world")
        self.assertNotEqual(h400, h250)

    def test_cold_open_chapters_omit_duplicate_intro_and_measured_durations_skip_extra_pause(self):
        stories = [{"headline": "Lead Story"}, {"headline": "Second Story"}]
        cold = publish.build_chapter_lines(
            stories,
            intro_duration_sec=0.0,
            story_durations_sec=[18.0, 17.0],
            switchover_duration_sec=0.56,
            boundary_pause_ms=400,
        )
        self.assertEqual(cold[0], "0:00 Lead Story")
        self.assertEqual(cold[1], "0:19 Second Story")
        self.assertFalse(any("0:00 Intro" in line for line in cold))

        est = publish.build_chapter_lines(
            stories,
            intro_duration_sec=1.8,
            story_durations_sec=None,
            switchover_duration_sec=0.56,
            boundary_pause_ms=400,
            default_story_sec=18.0,
        )
        # Estimate mode includes pause_sec: 1.8 + 18.0 + 0.4 + 0.56 = 20.76 -> 0:21
        self.assertEqual(est[0], "0:00 Intro")
        self.assertEqual(est[2], "0:21 Second Story")

    def test_hydrate_stub_prefers_html_images_over_rss_thumbnails(self):
        from datetime import datetime, timezone

        now = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
        stub = {
            "title": "Climate Flood Displaces Coastal Towns",
            "url": "https://example.com/flood",
            "summary": "Summary",
            "rss_images": ["https://rss.example/tiny1.jpg", "https://rss.example/tiny2.jpg"],
            "published_at": now.isoformat(),
            "source_name": "Example",
            "beat": "climate",
            "is_discovery": False,
        }
        body = "Flooding displaced coastal residents across the delta after record rainfall. " * 4
        with patch(
            "scraper.fetch_article_data",
            return_value=(
                "https://example.com/flood",
                body,
                ["https://cdn.example/hero_fullres.jpg", "https://cdn.example/fig2.jpg"],
                now,
            ),
        ):
            art = scraper._hydrate_stub(stub, {}, now_utc=now)
        self.assertEqual(art["image_urls"][0], "https://cdn.example/hero_fullres.jpg")
        self.assertEqual(art["image_urls"][1], "https://cdn.example/fig2.jpg")
        self.assertEqual(art["image_urls"][2], "https://rss.example/tiny1.jpg")

    def test_nasa_media_type_safety_no_unscored_fallback_and_refresh_updates_visual_beats(self):
        nasa_resp = MagicMock(ok=True)
        nasa_resp.json.return_value = {
            "collection": {
                "items": [{
                    "data": [{
                        "title": "Flood Video Entry",
                        "description": "Satellite flood clip",
                        "keywords": ["flood"],
                        "media_type": "video",
                    }],
                    "links": [{"href": "https://images-assets.nasa.gov/preview.jpg"}],
                }]
            }
        }
        with patch("research_script.requests.get", return_value=nasa_resp) as mock_get:
            cands = research_script._collect_nasa_candidates("flood")
        self.assertEqual(mock_get.call_args.kwargs["params"]["media_type"], "image")
        self.assertEqual(cands[0].media_type, "image")

        # When all thumbnails fail, _score_and_rank_candidates must return [] (no unscored fallback)
        cand = research_script.MediaCandidate(url="https://broken.example/a.jpg", thumb_url="https://broken.example/a.jpg")
        with patch("research_script._download_thumb", return_value=None):
            self.assertEqual(
                research_script._score_and_rank_candidates([cand], "prompt", set()),
                [],
            )

        # refresh_story_broll replaces stale visual_beats and persists distinct_visual_count
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sp = tmp / "script.md"
            mp = tmp / "script_meta.json"
            sp.write_text("## [0:02 - 0:20] Story 1: Flood\n*Source: NPR  |  Visuals: 1  |  B-Roll: old*\n\nBody.\n", encoding="utf-8")
            mp.write_text(json.dumps({
                "stories": [{
                    "index": 1,
                    "headline": "Flood",
                    "source_name": "NPR",
                    "vo_text": "Flood hit.",
                    "visual_beats": [{"scene_description": "stale old scene", "search_query": "stale"}],
                    "broll_queries": ["stale"],
                    "image_urls": ["https://old.jpg"],
                }]
            }), encoding="utf-8")
            with patch("research_script.enrich_story_images", return_value=[["https://new1.jpg", "https://new1.jpg", "https://new1.jpg"]]) as mock_enr:
                norm_qs, new_urls, distinct_count = research_script.refresh_story_broll(
                    1, ["flooded mountain highway rain", "river bridge surge", "rescue boat town"],
                    script_path=sp, meta_path=mp,
                )
            passed_story = mock_enr.call_args.args[0][0]
            self.assertEqual(passed_story["visual_beats"][0]["search_query"], "flooded mountain highway rain")
            self.assertEqual(distinct_count, 1)
            self.assertEqual(len(new_urls), 3)
            self.assertEqual(norm_qs[0], "flooded mountain highway rain")
            saved_meta = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["stories"][0]["visual_beats"][0]["search_query"], "flooded mountain highway rain")
            self.assertEqual(saved_meta["stories"][0]["distinct_visual_count"], 1)


if __name__ == "__main__":
    unittest.main()
