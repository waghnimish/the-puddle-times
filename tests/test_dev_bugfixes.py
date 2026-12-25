import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import publish
import research_script
import scraper
import text_embedder


class TestDevBugFixes(unittest.TestCase):
    def test_publish_privacy_routing_and_url_retirement(self):
        fake_meta = {
            "title": "Test | 25 Dec",
            "description": "Desc",
            "ig_caption": "IG",
            "fb_caption": "FB",
            "tags": ["a"],
            "duration": 90.0,
            "thumb_offset_ms": 3000,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "daily_digest.mp4"
            vid.write_bytes(b"mp4-bytes")

            for privacy, expect_retire in (("private", False), ("unlisted", True), ("public", True)):
                rec_path = tmp / f"receipt_{privacy}.json"
                with (
                    patch.object(publish, "VIDEO_FILE", vid),
                    patch.object(publish, "RECEIPT_FILE", rec_path),
                    patch("publish.build_metadata", return_value=fake_meta),
                    patch("publish.upload_youtube", return_value="https://youtube.com/shorts/y1") as mock_yt,
                    patch("publish.upload_instagram", return_value="https://instagram.com/reel/i1") as mock_ig,
                    patch("publish.upload_facebook", return_value="https://facebook.com/reel/f1") as mock_fb,
                    patch("publish.upload_file_to_r2", return_value="https://cdn.dev/v.mp4") as mock_r2,
                    patch("publish.cleanup_daily"),
                    patch("publish.notify_publish_links"),
                    patch("publish.retire_reviewed_urls") as mock_retire,
                    patch("sys.argv", ["publish.py", "--target", "all", "--privacy", privacy]),
                ):
                    publish.main()
                    mock_yt.assert_called_once()
                    if privacy == "public":
                        mock_ig.assert_called_once()
                        mock_fb.assert_called_once()
                        mock_r2.assert_called_once()
                    else:
                        mock_ig.assert_not_called()
                        mock_fb.assert_not_called()
                        mock_r2.assert_not_called()
                    if expect_retire:
                        mock_retire.assert_called_once()
                    else:
                        mock_retire.assert_not_called()

    def test_siglip2_unwraps_model_output_and_ranker_fails_fast(self):
        fake_tensor = MagicMock()
        fake_tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([[1.0, 2.0]], dtype=np.float32)
        model_output = SimpleNamespace(pooler_output=fake_tensor)
        arr = text_embedder._to_numpy(model_output)
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_allclose(arr, np.array([[1.0, 2.0]], dtype=np.float32))

        cand = research_script.MediaCandidate(url="https://ex.com/a.jpg", thumb_url="https://ex.com/a.jpg")
        with (
            patch("research_script._download_thumb", return_value=Image.new("RGB", (800, 600))),
            patch("research_script.score_images_with_siglip", side_effect=TypeError("boom")),
        ):
            with self.assertRaises(TypeError):
                research_script._score_and_rank_candidates([cand], "prompt", set())

    def test_archive_freshness_rejects_updated_and_old_url_slugs(self):
        # og:updated_time alone must NOT satisfy freshness
        html_upd_only = '<meta property="og:updated_time" content="2026-12-25T05:00:00Z" />'
        self.assertIsNone(scraper.extract_published_datetime(html_upd_only))

        # RSS updated/updated_parsed alone must NOT satisfy freshness
        entry_upd_only = SimpleNamespace(updated="2026-12-25T05:00:00Z", updated_parsed=(2026, 12, 25, 5, 0, 0))
        self.assertIsNone(scraper._parse_entry_dt(entry_upd_only))

        now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
        body = "Climate flooding displaced coastal residents across the region this week. " * 4
        stub = {
            "title": "Flood Displaces Residents",
            "url": "https://example.com/news/2025/04/07/old-flood",
            "summary": "Summary",
            "rss_images": [],
            "published_at": now.isoformat(),
            "source_name": "Example",
            "beat": "climate",
            "is_discovery": False,
        }
        # Stale /YYYY/MM/DD/ slug rejected even with fresh HTML timestamp
        with patch("scraper.fetch_article_data", return_value=("https://example.com/news/2025/04/07/old-flood", body, [], now)):
            self.assertIsNone(scraper._hydrate_stub(stub, {}, now_utc=now, max_age_hours=72.0))

        # Stale /YYYY/MM/ slug rejected even with fresh HTML timestamp
        with patch("scraper.fetch_article_data", return_value=("https://example.com/2025/09/archive-story", body, [], now)):
            self.assertIsNone(scraper._hydrate_stub(stub, {}, now_utc=now, max_age_hours=72.0))

        # Current-month /YYYY/MM/ URL within 72h is allowed
        recent_dt = now - timedelta(hours=12)
        with patch("scraper.fetch_article_data", return_value=("https://example.com/2026/12/fresh-story", body, [], recent_dt)):
            hydrated = scraper._hydrate_stub(stub, {}, now_utc=now, max_age_hours=72.0)
        self.assertIsNotNone(hydrated)
        self.assertEqual(hydrated["published_at_utc"], "2026-12-25")

    def test_multiplicative_boost_rewards_location_on_near_tie_without_overpowering_pixels(self):
        loc_photo = research_script.MediaCandidate(
            url="https://wiki.example/loc.jpg",
            thumb_url="https://wiki.example/loc.jpg",
            media_type="image",
            title="Ecuador landslide road",
            tags="Ecuador landslide",
            location_matched=True,
        )
        generic_vid = research_script.MediaCandidate(
            url="https://pix.example/vid.mp4",
            thumb_url="https://pix.example/vid.jpg",
            media_type="video",
            title="rain drops",
            tags="rain",
            location_matched=False,
        )
        dummy_img = Image.new("RGB", (800, 600))

        # Near-tie img_sc: location-matched documentary photo beats generic stock video
        with (
            patch("research_script._download_thumb", return_value=dummy_img),
            patch(
                "research_script.score_images_with_siglip",
                return_value=([0.20, 0.21], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            ),
        ):
            ranked = research_script._score_and_rank_candidates(
                [loc_photo, generic_vid],
                positive_prompt="Landslide blocking mountain road",
                exclude_urls=set(),
                max_items=1,
                location="Ecuador",
                story_text="Landslide blocked mountain road in Ecuador.",
            )
        self.assertEqual(ranked[0][0].url, "https://wiki.example/loc.jpg")

        # Very low img_sc (0.09) with location_matched=True must NOT beat strong img_sc (0.30) without location
        strong_img = research_script.MediaCandidate(
            url="https://wiki.example/strong.jpg",
            thumb_url="https://wiki.example/strong.jpg",
            media_type="image",
            title="mudslide highway debris",
            tags="landslide",
            location_matched=False,
        )
        with (
            patch("research_script._download_thumb", return_value=dummy_img),
            patch(
                "research_script.score_images_with_siglip",
                return_value=([0.09, 0.30], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            ),
        ):
            ranked_strong = research_script._score_and_rank_candidates(
                [loc_photo, strong_img],
                positive_prompt="Landslide blocking mountain road",
                exclude_urls=set(),
                max_items=1,
                location="Ecuador",
                story_text="Landslide blocked mountain road in Ecuador.",
            )
        self.assertEqual(ranked_strong[0][0].url, "https://wiki.example/strong.jpg")


if __name__ == "__main__":
    unittest.main()
