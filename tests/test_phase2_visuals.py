import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import build_video
import generate_audio
import research_script
import scraper
import text_embedder


class TestPhase2VisualAudioHarmony(unittest.TestCase):
    def test_stage2_schema_uses_paired_visual_beats(self):
        story_props = research_script.SCRIPT_RESPONSE_SCHEMA.properties["stories"].items.properties
        self.assertIn("visual_beats", story_props)
        beat_schema = story_props["visual_beats"].items
        self.assertEqual(list(beat_schema.property_ordering), ["scene_description", "search_query"])
        self.assertIn("scene_description", beat_schema.properties)
        self.assertIn("search_query", beat_schema.properties)

    def test_srcset_extracts_largest_figure_variant(self):
        html = (
            '<html><body><figure>'
            '<img srcset="/img/small.jpg 400w, /img/large.jpg 1600w, /img/med.jpg 900w" src="/img/small.jpg" />'
            '</figure></body></html>'
        )
        imgs = scraper._extract_html_images(html, "https://news.example.com/story")
        self.assertEqual(imgs[0], "https://news.example.com/img/large.jpg")

    def test_media_candidate_adapters_preserve_metadata_and_coverr_skips_gracefully(self):
        # Wikimedia preserves title, description, categories, and location_matched
        wiki_resp = MagicMock(ok=True)
        wiki_resp.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Ecuador_landslide_2026.jpg",
                        "imageinfo": [{
                            "mime": "image/jpeg",
                            "width": 1200,
                            "height": 800,
                            "thumburl": "https://wiki.example/ecuador.jpg",
                            "extmetadata": {
                                "ImageDescription": {"value": "<p>Mudslide blocking highway in Ecuador</p>"},
                                "Categories": {"value": "Landslides|Ecuador"},
                            },
                        }],
                    }
                }
            }
        }
        with patch("research_script.requests.get", return_value=wiki_resp):
            w_cands = research_script._collect_wikimedia_candidates("Ecuador landslide", location_matched=True)
        self.assertEqual(len(w_cands), 1)
        self.assertIsInstance(w_cands[0], research_script.MediaCandidate)
        self.assertTrue(w_cands[0].location_matched)
        self.assertIn("Mudslide blocking highway", w_cands[0].description)
        self.assertIn("Ecuador", w_cands[0].tags)

        # NASA Images & Video API adapter
        nasa_resp = MagicMock(ok=True)
        nasa_resp.json.return_value = {
            "collection": {
                "items": [{
                    "data": [{
                        "title": "Andes Flood Satellite View",
                        "description": "Heavy rainfall in Ecuador Andes",
                        "keywords": ["Ecuador", "flood"],
                        "media_type": "image",
                    }],
                    "links": [{"href": "https://images-assets.nasa.gov/ecuador.jpg"}],
                }]
            }
        }
        with patch("research_script.requests.get", return_value=nasa_resp):
            n_cands = research_script._collect_nasa_candidates("flood", location="Ecuador")
        self.assertEqual(len(n_cands), 1)
        self.assertEqual(n_cands[0].source_name, "nasa")
        self.assertTrue(n_cands[0].location_matched)

        # Openverse API adapter
        ov_resp = MagicMock(ok=True)
        ov_resp.json.return_value = {
            "results": [{
                "url": "https://ov.example/andes.jpg",
                "thumbnail": "https://ov.example/andes_thumb.jpg",
                "title": "Wet mountain road in Ecuador",
                "tags": [{"name": "andes"}, {"name": "rain"}],
            }]
        }
        with patch("research_script.requests.get", return_value=ov_resp):
            o_cands = research_script._collect_openverse_candidates("mountain road", location="Ecuador")
        self.assertEqual(len(o_cands), 1)
        self.assertEqual(o_cands[0].source_name, "openverse")
        self.assertIn("andes", o_cands[0].tags)

        # Pixabay Video (Tier 2) and Pixabay Photo (Tier 3)
        pv_resp = MagicMock(ok=True)
        pv_resp.json.return_value = {
            "hits": [{
                "tags": "rain, road, storm",
                "videos": {"medium": {"url": "https://pix.example/rain.mp4", "thumbnail": "https://pix.example/rain.jpg"}},
            }]
        }
        with patch("research_script.requests.get", return_value=pv_resp):
            pv = research_script._collect_pixabay_candidates("rain road", "key", set())
        self.assertEqual(pv[0].source_tier, 2)
        self.assertEqual(pv[0].media_type, "video")
        self.assertEqual(pv[0].tags, "rain, road, storm")

        pp_resp = MagicMock(ok=True)
        pp_resp.json.return_value = {
            "hits": [{"largeImageURL": "https://pix.example/photo.jpg", "previewURL": "https://pix.example/p_t.jpg", "tags": "mud, road"}]
        }
        with patch("research_script.requests.get", return_value=pp_resp):
            pp = research_script._collect_pixabay_photo_candidates("mud road", "key", set())
        self.assertEqual(pp[0].source_tier, 3)
        self.assertEqual(pp[0].tags, "mud, road")

        # Coverr gracefully skips when COVERR_API_KEY is unset
        with patch.dict("os.environ", {"COVERR_API_KEY": ""}, clear=False):
            self.assertEqual(research_script._collect_coverr_candidates("rain road"), [])

    def test_siglip2_direct_scoring_removes_negative_vector(self):
        fake_imgs = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
        with (
            patch("text_embedder.encode_images_with_siglip", return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            patch("text_embedder.encode_text_with_siglip", return_value=np.array([[1.0, 0.0]], dtype=np.float32)),
        ):
            scores, embs = text_embedder.score_images_with_siglip(fake_imgs, "Muddy landslide blocking wet mountain road")
        self.assertAlmostEqual(scores[0], 1.0, places=4)
        self.assertAlmostEqual(scores[1], 0.0, places=4)
        self.assertEqual(embs.shape, (2, 2))
        self.assertEqual(text_embedder.score_images_with_clip([], "prompt"), [])

    def test_location_matched_photo_beats_generic_video_on_near_tie_and_zero_bandwidth_video(self):
        wiki_doc = research_script.MediaCandidate(
            url="https://wiki.example/ecuador_flood.jpg",
            thumb_url="https://wiki.example/ecuador_flood_thumb.jpg",
            source_tier=2,
            source_name="wikimedia",
            media_type="image",
            title="Ecuador mountain road landslide",
            description="Muddy debris blocking highway in Ecuador under rain clouds",
            tags="Ecuador, landslide, road",
            location_matched=True,
        )
        generic_vid = research_script.MediaCandidate(
            url="https://pix.example/generic_rain.mp4",
            thumb_url="https://pix.example/generic_rain_thumb.jpg",
            source_tier=2,
            source_name="pixabay_video",
            media_type="video",
            title="rain drops window",
            tags="rain, generic",
            location_matched=False,
        )
        fetched_urls = []
        dummy_img = Image.new("RGB", (800, 600))

        def fake_thumb(url):
            fetched_urls.append(url)
            return dummy_img

        # Near-tie image similarity: generic_vid slightly higher raw image score, but wiki_doc has location + metadata
        with (
            patch("research_script._download_thumb", side_effect=fake_thumb),
            patch(
                "research_script.score_images_with_siglip",
                return_value=([0.24, 0.25], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            ),
        ):
            ranked = research_script._score_and_rank_candidates(
                [wiki_doc, generic_vid],
                positive_prompt="Muddy landslide blocking a wet Andean mountain highway",
                exclude_urls=set(),
                max_items=1,
                location="Ecuador",
                story_text="Severe landslide blocked highway in Ecuador under heavy rain.",
            )
        self.assertEqual(ranked[0][0].url, "https://wiki.example/ecuador_flood.jpg")
        # Zero-bandwidth video scoring: only preview thumbnail was fetched, never the .mp4
        self.assertIn("https://pix.example/generic_rain_thumb.jpg", fetched_urls)
        self.assertNotIn("https://pix.example/generic_rain.mp4", fetched_urls)

    def test_intra_story_visual_mmr_penalizes_duplicate_looking_beats(self):
        c1 = research_script.MediaCandidate(url="https://a.com/dup.jpg", thumb_url="https://a.com/dup.jpg")
        c2 = research_script.MediaCandidate(url="https://a.com/distinct.jpg", thumb_url="https://a.com/distinct.jpg")
        scored = [
            (c1, 0.90, np.array([1.0, 0.0], dtype=np.float32)),  # identical to Beat 1
            (c2, 0.80, np.array([0.0, 1.0], dtype=np.float32)),  # visually distinct
        ]
        picked = research_script._pick_with_visual_mmr(
            scored,
            selected_embs=[np.array([1.0, 0.0], dtype=np.float32)],
            max_items=1,
            w_mmr=0.35,
        )
        self.assertEqual(picked[0][0].url, "https://a.com/distinct.jpg")

    def test_tier1_graceful_degradation_and_preverified_3beat_lock(self):
        story = {
            "headline": "Landslide Blocks Highway in Ecuador",
            "location": "Ecuador",
            "vo_text": "Heavy rains triggered a landslide in Ecuador. Debris blocked the mountain highway. Crews are clearing the road.",
            "image_urls": ["https://news.example/tiny_logo.jpg"],
            "visual_beats": [
                {"scene_description": "Landslide debris on wet road", "search_query": "landslide mountain road"},
                {"scene_description": "Heavy rain clouds over Andes", "search_query": "andes rain clouds"},
                {"scene_description": "Excavator clearing muddy highway", "search_query": "excavator clearing road"},
            ],
        }
        tiny_img = Image.new("RGB", (200, 150))  # fails >= 600px short-side gate
        valid_cand = research_script.MediaCandidate(
            url="https://wiki.example/verified_1.jpg",
            thumb_url="https://wiki.example/verified_1.jpg",
            source_tier=2,
            source_name="wikimedia",
            media_type="image",
        )
        call_count = {"n": 0}

        def fake_pool(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return [(valid_cand, np.array([1.0, 0.0], dtype=np.float32))]
            return []

        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": ""}),
            patch("research_script._download_thumb", return_value=tiny_img),
            patch("research_script._pool_and_rank_beat", side_effect=fake_pool),
            patch("research_script._verify_media_asset", return_value=True),
        ):
            out = research_script.enrich_story_images([story], verify_assets=True)
        # Degraded cleanly from Tier 1 -> Tier 2, locked 3 slots via verified reuse, honest distinct count = 1
        self.assertEqual(len(out[0]), 3)
        self.assertEqual(out[0], ["https://wiki.example/verified_1.jpg"] * 3)
        self.assertEqual(story["distinct_visual_count"], 1)

    def test_video_beat_ffmpeg_flags_and_sonic_boundary_pause(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("build_video.subprocess.run") as mock_run:
                build_video._extract_video_frames(tmp / "clip.mp4", tmp / "frames", max_sec=5.5)
            cmd = mock_run.call_args.args[0]
            self.assertIn("-an", cmd)
            self.assertIn("-stream_loop", cmd)
            self.assertIn("5.50", cmd)

            # Audio boundary pause appends exact 400ms silence at 24kHz mono 16-bit
            wav_path = tmp / "story_01.wav"
            base_pcm = b"\x01\x00" * 2400  # 100ms
            generate_audio.raw_pcm_to_wav(base_pcm, wav_path, sample_rate=24000, pause_ms=400)
            with wave.open(str(wav_path), "rb") as w:
                n_frames = w.getnframes()
                rate = w.getframerate()
            self.assertEqual(rate, 24000)
            self.assertEqual(n_frames, 2400 + 9600)  # 100ms + 400ms = 500ms


if __name__ == "__main__":
    unittest.main()
