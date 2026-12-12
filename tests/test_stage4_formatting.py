import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import publish
import r2_sync
from design_system import load_font


class TestStage4Formatting(unittest.TestCase):
    def test_build_metadata_formats_youtube_and_ig_captions(self):
        sample_meta = {
            "stories": [
                {
                    "index": 1,
                    "headline": "Scientists Publish Arctic Report Card Despite Federal Funding Cut Across Polar Research Stations",
                    "source_name": "NPR - Climate",
                    "url": "https://www.npr.org/2026/12/08/arctic-report?utm_source=rss",
                },
                {
                    "index": 2,
                    "headline": "India Faces Triple Humid Heat Wave Days Under High Emissions",
                    "source_name": "Mongabay",
                    "url": "https://news.mongabay.com/short-article/2026/12/india-heat",
                },
            ],
            "key_stat": {
                "number": "228 Gt",
                "description": "Ice lost by Greenland in 2026",
                "source": "2026 Arctic Report Card",
            },
            "baselines": {
                "co2_ppm": "431.3",
                "sea_ice_mkm2": "10.53",
                "sea_level_mm": "+85.0",
                "ocean_temp_c": "+1.12",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "script_meta.json"
            video_path = tmp / "daily_digest.mp4"
            meta_path.write_text(json.dumps(sample_meta), encoding="utf-8")
            video_path.write_bytes(b"fake-mp4")

            with patch("publish.probe_video_duration", return_value=114.31):
                info = publish.build_metadata(meta_path=meta_path, video_path=video_path)

        self.assertTrue(info["title"].endswith(" #Shorts"))
        self.assertLessEqual(len(info["title"]), 72)

        desc = info["description"]
        self.assertIn("https://www.npr.org/2026/12/08/arctic-report", desc)
        self.assertNotIn("utm_source", desc)
        self.assertIn("228 Gt", desc)
        self.assertIn("CO2 431.3 ppm", desc)
        self.assertIn("M.C. Escher", desc)
        self.assertIn("Saseendran", desc)

        ig_caption = info["ig_caption"]
        self.assertIn("first comment", ig_caption)
        self.assertNotIn("https://", ig_caption)

        fb_caption = info["fb_caption"]
        self.assertIn("first comment", fb_caption)
        self.assertNotIn("https://", fb_caption)
        self.assertIn("thumb_offset_ms", info)

    def test_r2_sync_upload_and_cleanup_with_mocked_client(self):
        mock_client = MagicMock()
        mock_client.generate_presigned_url.return_value = "https://presigned.example.com/put"
        paginator = MagicMock()
        paginator.paginate.return_value = [{"Contents": [{"Key": "daily/old.mp4"}]}]
        mock_client.get_paginator.return_value = paginator

        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "video.mp4"
            f.write_bytes(b"123")
            with (
                patch("r2_sync._get_r2_client", return_value=(mock_client, "my-bucket", "https://cdn.example.com")),
                patch("r2_sync.requests.put") as mock_put,
            ):
                mock_put.return_value.raise_for_status.return_value = None
                url = r2_sync.upload_file_to_r2(f, "daily/video.mp4", content_type="video/mp4")
                self.assertEqual(url, "https://cdn.example.com/daily/video.mp4")

                deleted = r2_sync.cleanup_daily()
                self.assertEqual(deleted, 1)
                mock_client.delete_objects.assert_called_once()

    def test_upload_facebook_posts_native_reel_and_first_comment(self):
        meta_info = {
            "title": "Test Title #Shorts",
            "description": "Full bibliography",
            "fb_caption": "Short FB caption",
        }
        accounts_resp = MagicMock()
        accounts_resp.json.return_value = {
            "data": [{"id": "page123", "name": "The Puddle Times", "access_token": "ptok"}]
        }
        start_resp = MagicMock()
        start_resp.json.return_value = {
            "video_id": "vid456",
            "upload_url": "https://rupload.facebook.com/video-upload/v21.0/vid456",
        }
        rupload_resp = MagicMock()
        finish_resp = MagicMock()
        finish_resp.json.return_value = {"success": True}
        comment_resp = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "digest.mp4"
            vid.write_bytes(b"mp4")
            with (
                patch.dict("os.environ", {"META_ACCESS_TOKEN": "tok"}),
                patch("publish.requests.get", return_value=accounts_resp),
                patch(
                    "publish.requests.post",
                    side_effect=[start_resp, rupload_resp, finish_resp, comment_resp],
                ) as mock_post,
            ):
                fb_id = publish.upload_facebook(vid, meta_info, video_url="https://cdn.example.com/digest.mp4")
                self.assertEqual(fb_id, "vid456")
                self.assertEqual(mock_post.call_count, 4)
                self.assertIn("/video_reels", mock_post.call_args_list[0].args[0])
                self.assertEqual(
                    mock_post.call_args_list[1].kwargs["headers"]["file_url"],
                    "https://cdn.example.com/digest.mp4",
                )

    def test_r2_sync_state_and_branding_with_mocks(self):
        mock_client = MagicMock()
        paginator = MagicMock()
        paginator.paginate.return_value = [{"Contents": [{"Key": "branding/intro.mp4"}]}]
        mock_client.get_paginator.return_value = paginator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bdir = tmp / "branding"
            bdir.mkdir()
            (bdir / "intro.mp4").write_bytes(b"mp4")
            state_file = tmp / "feedback.json"
            state_file.write_text("{}", encoding="utf-8")

            with (
                patch.object(r2_sync, "BRANDING_DIR", bdir),
                patch.object(r2_sync, "STATE_FILES", [str(state_file)]),
                patch("r2_sync._get_r2_client", return_value=(mock_client, "bkt", "https://cdn.dev")),
                patch("r2_sync.upload_file_to_r2", return_value="https://cdn.dev/x") as mock_up,
            ):
                self.assertEqual(r2_sync.push_branding(), 1)
                self.assertEqual(r2_sync.pull_branding(), 1)
                self.assertEqual(r2_sync.push_state(), 1)
                self.assertEqual(r2_sync.pull_state(), 1)
                self.assertEqual(mock_up.call_count, 2)

    def test_upload_instagram_with_mocks_and_thumb_offset(self):
        meta_info = {
            "ig_caption": "Short IG caption",
            "description": "Full bibliography",
            "thumb_offset_ms": 6000,
        }
        accounts_resp = MagicMock()
        accounts_resp.json.return_value = {"data": [{"id": "p1", "instagram_business_account": {"id": "ig1"}}]}
        container_resp = MagicMock()
        container_resp.json.return_value = {"id": "c1"}
        status_resp = MagicMock()
        status_resp.json.return_value = {"status_code": "FINISHED"}
        pub_resp = MagicMock()
        pub_resp.json.return_value = {"id": "ig_media_99"}
        comment_resp = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "digest.mp4"
            vid.write_bytes(b"mp4")
            with (
                patch.dict("os.environ", {"META_ACCESS_TOKEN": "tok"}),
                patch("publish.upload_file_to_r2", return_value="https://cdn.dev/digest.mp4") as mock_r2,
                patch("publish.requests.get", side_effect=[accounts_resp, status_resp]),
                patch("publish.requests.post", side_effect=[container_resp, pub_resp, comment_resp]) as mock_post,
            ):
                media_id = publish.upload_instagram(vid, meta_info, video_url="https://cdn.dev/shared.mp4")
                self.assertEqual(media_id, "ig_media_99")
                mock_r2.assert_not_called()
                self.assertEqual(mock_post.call_args_list[0].kwargs["data"]["thumb_offset"], "6000")

    def test_retire_reviewed_urls_marks_all_candidates_and_published(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cand_path = tmp / "candidates.json"
            meta_path = tmp / "script_meta.json"
            cand_path.write_text(
                json.dumps({"candidates": [{"url": "https://a.com/1"}, {"url": "https://a.com/2"}]}),
                encoding="utf-8",
            )
            meta_path.write_text(
                json.dumps({"stories": [{"url": "https://a.com/2"}, {"url": "https://a.com/3"}]}),
                encoding="utf-8",
            )
            with (
                patch("publish.load_seen_urls", return_value={}),
                patch("publish.save_seen_urls") as mock_save,
            ):
                retired = publish.retire_reviewed_urls(candidates_path=cand_path, meta_path=meta_path)
                self.assertEqual(retired, 3)
                mock_save.assert_called_once()
                saved_list = mock_save.call_args.args[1]
                self.assertEqual(saved_list, ["https://a.com/1", "https://a.com/2", "https://a.com/3"])

    def test_design_system_load_font_prefers_bundled_r2_fonts(self):
        font_file = Path("assets/branding/fonts/Charter.ttc")
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dir = Path(tmpdir) / "assets" / "branding" / "fonts"
            fake_dir.mkdir(parents=True)
            if font_file.exists():
                (fake_dir / "Charter.ttc").write_bytes(font_file.read_bytes())
                loaded = load_font("/nonexistent/Charter.ttc", 32, index=1)
                self.assertEqual(loaded.size, 32)
            fallback = load_font("/nonexistent/MissingFont.ttc", 24)
            self.assertIsNotNone(fallback)

    def test_r2_sync_draft_checkpoint_helpers_with_mocks(self):
        mock_client = MagicMock()
        paginator = MagicMock()
        paginator.paginate.return_value = [{"Contents": [{"Key": "draft/script.md"}, {"Key": "draft/audio/01.wav"}]}]
        mock_client.get_paginator.return_value = paginator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_file = tmp / "script.md"
            script_file.write_text("# Draft", encoding="utf-8")
            audio_dir = tmp / "audio"
            audio_dir.mkdir()
            (audio_dir / "01.wav").write_bytes(b"wav")
            (audio_dir / "01.sha256").write_text("abc", encoding="utf-8")

            with (
                patch.object(r2_sync, "DRAFT_FILES", [str(script_file)]),
                patch.object(r2_sync, "AUDIO_DIR", audio_dir),
                patch("r2_sync._get_r2_client", return_value=(mock_client, "bkt", "https://cdn.dev")),
                patch("r2_sync.upload_file_to_r2", return_value="https://cdn.dev/x") as mock_up,
            ):
                self.assertEqual(r2_sync.push_draft(), 3)
                self.assertEqual(mock_up.call_count, 3)
                self.assertEqual(r2_sync.pull_draft(), 2)
                self.assertEqual(r2_sync.cleanup_draft_media(), 4)


if __name__ == "__main__":
    unittest.main()
