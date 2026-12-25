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

        self.assertNotIn("#Shorts", info["title"])
        self.assertNotIn("The Puddle Times", info["title"])
        self.assertLessEqual(len(info["title"]), 70)
        self.assertIn(" | ", info["title"])

        desc = info["description"]
        self.assertIn("0:00 Intro", desc)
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

        permalink_resp = MagicMock()
        permalink_resp.json.return_value = {"permalink_url": "/reel/vid456/"}

        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "digest.mp4"
            vid.write_bytes(b"mp4")
            with (
                patch.dict("os.environ", {"META_ACCESS_TOKEN": "tok"}),
                patch("publish.requests.get", side_effect=[accounts_resp, permalink_resp]),
                patch(
                    "publish.requests.post",
                    side_effect=[start_resp, rupload_resp, finish_resp, comment_resp],
                ) as mock_post,
            ):
                fb_url = publish.upload_facebook(vid, meta_info, video_url="https://cdn.example.com/digest.mp4")
                self.assertEqual(fb_url, "https://www.facebook.com/reel/vid456/")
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

        permalink_resp = MagicMock()
        permalink_resp.json.return_value = {"permalink": "https://www.instagram.com/reel/Cxyz99/"}

        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "digest.mp4"
            vid.write_bytes(b"mp4")
            with (
                patch.dict("os.environ", {"META_ACCESS_TOKEN": "tok"}),
                patch("publish.upload_file_to_r2", return_value="https://cdn.dev/digest.mp4") as mock_r2,
                patch("publish.requests.get", side_effect=[accounts_resp, status_resp, permalink_resp]),
                patch("publish.requests.post", side_effect=[container_resp, pub_resp, comment_resp]) as mock_post,
            ):
                ig_url = publish.upload_instagram(vid, meta_info, video_url="https://cdn.dev/shared.mp4")
                self.assertEqual(ig_url, "https://www.instagram.com/reel/Cxyz99/")
                mock_r2.assert_not_called()
                self.assertEqual(mock_post.call_args_list[0].kwargs["data"]["thumb_offset"], "6000")

    def test_retire_reviewed_urls_marks_published_and_bad_fit_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cand_path = tmp / "candidates.json"
            meta_path = tmp / "script_meta.json"
            fb_path = tmp / "feedback.json"
            cand_path.write_text(
                json.dumps({"candidates": [{"url": "https://a.com/runner-up"}, {"url": "https://a.com/2"}]}),
                encoding="utf-8",
            )
            meta_path.write_text(
                json.dumps({"stories": [{"url": "https://a.com/2"}, {"url": "https://a.com/3"}]}),
                encoding="utf-8",
            )
            fb_path.write_text(
                json.dumps({
                    "feedback": [
                        {"url": "https://a.com/bad", "decision": "x"},
                        {"url": "https://a.com/runner-up", "decision": "n"},
                    ]
                }),
                encoding="utf-8",
            )
            with (
                patch("publish.load_seen_urls", return_value={}),
                patch("publish.save_seen_urls") as mock_save,
            ):
                retired = publish.retire_reviewed_urls(
                    candidates_path=cand_path, meta_path=meta_path, feedback_path=fb_path
                )
                self.assertEqual(retired, 3)
                mock_save.assert_called_once()
                saved_list = mock_save.call_args.args[1]
                self.assertEqual(saved_list, ["https://a.com/2", "https://a.com/3", "https://a.com/bad"])
                self.assertNotIn("https://a.com/runner-up", saved_list)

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


    def test_cleanup_draft_and_r2_sync_cli_main_flags(self):
        mock_client = MagicMock()
        paginator = MagicMock()
        paginator.paginate.return_value = [
            {"Contents": [{"Key": "draft/candidates.json"}, {"Key": "draft/audio/story_01.wav"}]}
        ]
        mock_client.get_paginator.return_value = paginator

        with patch("r2_sync._get_r2_client", return_value=(mock_client, "bkt", "https://cdn.dev")):
            deleted = r2_sync.cleanup_draft()
            self.assertEqual(deleted, 2)
            mock_client.delete_objects.assert_called_once_with(
                Bucket="bkt",
                Delete={"Objects": [{"Key": "draft/candidates.json"}, {"Key": "draft/audio/story_01.wav"}]},
            )

        with patch("r2_sync.cleanup_draft", return_value=2) as mock_cd:
            r2_sync.main(["--cleanup-draft"])
            mock_cd.assert_called_once()

    def test_ig_non_shortcode_fallbacks_and_legacy_receipt_normalization(self):
        # 1. IG fallback when permalink missing but username present -> profile /reels/ URL
        user_only_resp = MagicMock()
        user_only_resp.json.return_value = {"username": "thepuddletimes"}
        with patch("publish.requests.get", return_value=user_only_resp):
            self.assertEqual(
                publish._resolve_ig_permalink("180123456", "tok"),
                "https://www.instagram.com/thepuddletimes/reels/",
            )

        # 2. IG fallback when API errors on both attempts -> clean non-URL label (never fake /reel/{numeric_id}/)
        with (
            patch("publish.time.sleep"),
            patch("publish.requests.get", side_effect=RuntimeError("graph timeout")),
        ):
            ig_fb = publish._resolve_ig_permalink("180123456", "tok")
            self.assertEqual(ig_fb, "Published (media_id=180123456)")
            self.assertNotIn("/reel/180123456", ig_fb)
            self.assertEqual(publish._resolve_fb_permalink("2399100", "ptok"), "https://www.facebook.com/reel/2399100")

        # 3. Legacy receipt compatibility (raw numeric IDs & video IDs)
        with patch.dict("os.environ", {"META_ACCESS_TOKEN": ""}, clear=False):
            self.assertEqual(publish._format_receipt_entry("youtube", "abcXYZ"), "https://youtube.com/shorts/abcXYZ")
            self.assertEqual(publish._format_receipt_entry("facebook", "2399100890"), "https://www.facebook.com/reel/2399100890")
            self.assertEqual(publish._format_receipt_entry("instagram", "179882716"), "Published (media_id=179882716)")
            self.assertEqual(publish._format_receipt_entry("other", "custom_ref"), "custom_ref")

    def test_main_attempts_all_remaining_platforms_on_middle_failure_and_resumes(self):
        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}, clear=False):
            self.assertFalse(publish.notify_publish_links({"youtube": "https://youtube.com/shorts/1"}))

        links = {
            "youtube": "https://youtube.com/shorts/yt1",
            "instagram": "https://www.instagram.com/reel/Cxyz1/",
            "facebook": "2399100890",
        }
        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "bot123", "TELEGRAM_CHAT_ID": "999"}),
            patch("publish.requests.post") as mock_post,
        ):
            mock_post.return_value.raise_for_status.return_value = None
            self.assertTrue(publish.notify_publish_links(links, date_str="13 Dec"))
            msg = mock_post.call_args.kwargs["data"]["text"]
            self.assertIn("https://youtube.com/shorts/yt1", msg)
            self.assertIn("https://www.instagram.com/reel/Cxyz1/", msg)
            self.assertIn("https://www.facebook.com/reel/2399100890", msg)

            mock_post.side_effect = RuntimeError("tg down")
            self.assertFalse(publish.notify_publish_links(links, date_str="13 Dec", failed_platforms=["Instagram"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "daily_digest.mp4"
            vid.write_bytes(b"mp4-content")
            rec_path = tmp / "receipt.json"
            fake_meta = {
                "title": "T #Shorts",
                "description": "D",
                "ig_caption": "IG",
                "fb_caption": "FB",
                "tags": ["a"],
                "duration": 95.0,
                "thumb_offset_ms": 6000,
            }
            # Run 1: Instagram fails in the middle, but Facebook MUST still be attempted & saved in receipt!
            with (
                patch.object(publish, "VIDEO_FILE", vid),
                patch.object(publish, "RECEIPT_FILE", rec_path),
                patch("publish.build_metadata", return_value=fake_meta),
                patch("publish.upload_file_to_r2", return_value="https://cdn.dev/shared.mp4") as mock_r2,
                patch("publish.upload_youtube", return_value="https://youtube.com/shorts/y1"),
                patch("publish.upload_instagram", side_effect=RuntimeError("ig transient 500")),
                patch("publish.upload_facebook", return_value="https://www.facebook.com/reel/f1") as mock_fb1,
                patch("publish.cleanup_daily") as mock_clean1,
                patch("publish.retire_reviewed_urls") as mock_retire1,
                patch("publish.notify_publish_links") as mock_notify1,
                patch("sys.argv", ["publish.py", "--target", "all", "--privacy", "public"]),
            ):
                with self.assertRaises(SystemExit) as cm:
                    publish.main()
                self.assertEqual(cm.exception.code, 1)
                mock_r2.assert_called_once()
                mock_fb1.assert_called_once()
                mock_clean1.assert_called_once()
                mock_retire1.assert_not_called()
                self.assertEqual(mock_notify1.call_args.kwargs["failed_platforms"], ["Instagram"])

            saved_rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertIn("youtube", saved_rec["platforms"])
            self.assertIn("facebook", saved_rec["platforms"])
            self.assertNotIn("instagram", saved_rec["platforms"])

            # Run 2: Resume skips YT & FB, publishes only Instagram, retires URLs, and sends full success card!
            with (
                patch.object(publish, "VIDEO_FILE", vid),
                patch.object(publish, "RECEIPT_FILE", rec_path),
                patch("publish.build_metadata", return_value=fake_meta),
                patch("publish.upload_file_to_r2", return_value="https://cdn.dev/shared2.mp4"),
                patch("publish.upload_youtube") as mock_yt2,
                patch("publish.upload_instagram", return_value="https://www.instagram.com/reel/i1/") as mock_ig2,
                patch("publish.upload_facebook") as mock_fb2,
                patch("publish.cleanup_daily", side_effect=RuntimeError("non-fatal r2 cleanup")),
                patch("publish.retire_reviewed_urls") as mock_retire2,
                patch("publish.notify_publish_links") as mock_notify2,
                patch("sys.argv", ["publish.py", "--target", "all", "--privacy", "public"]),
            ):
                publish.main()
                mock_yt2.assert_not_called()
                mock_fb2.assert_not_called()
                mock_ig2.assert_called_once()
                mock_retire2.assert_called_once()
                mock_notify2.assert_called_once()


if __name__ == "__main__":
    unittest.main()
