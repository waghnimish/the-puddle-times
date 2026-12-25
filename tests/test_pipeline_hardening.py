import json
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import build_video
import gate1
import generate_audio
import research_script
import scraper
import telegram_gate


class TestPipelineHardening(unittest.TestCase):
    def test_extract_html_images_ignores_sidebar_outside_figure_and_article(self):
        html = """
        <html>
          <head>
            <meta property="og:image" content="https://news.example.com/hero.jpg" />
          </head>
          <body>
            <div class="sidebar">
              <img src="https://news.example.com/unrelated_most_read.jpg" />
            </div>
            <article>
              <figure><img src="/photos/in_story_1.jpg" /></figure>
              <aside><img src="/photos/related_aside.jpg" /></aside>
            </article>
            <footer><img src="/photos/footer_promo.jpg" /></footer>
          </body>
        </html>
        """
        imgs = scraper._extract_html_images(html, "https://news.example.com/story")
        self.assertEqual(
            imgs,
            [
                "https://news.example.com/hero.jpg",
                "https://news.example.com/photos/in_story_1.jpg",
            ],
        )

    def test_normalize_beat_queries_enforces_three_two_word_queries(self):
        story = {
            "headline": "Antarctic Krill Trawlers Surge Near Melting Peninsula",
            "broll_queries": ["industrial fishing trawler", "antarctica sea ice", "penguin"],
        }
        qs = research_script._normalize_beat_queries(story)
        self.assertEqual(qs, ["industrial fishing trawler", "antarctica sea ice", "penguin"])

        fallback_story = {"headline": "Super El Nino Deluges Southwest Highways"}
        f_qs = research_script._normalize_beat_queries(fallback_story)
        self.assertEqual(len(f_qs), 3)
        for q in f_qs:
            self.assertLessEqual(len(q.split()), 2)

    def test_tts_transient_error_classifier_catches_429_and_503(self):
        self.assertTrue(generate_audio._is_transient_tts_error(RuntimeError("429 Too Many Requests")))
        self.assertTrue(generate_audio._is_transient_tts_error(RuntimeError("503 UNAVAILABLE: high demand")))
        self.assertFalse(generate_audio._is_transient_tts_error(ValueError("Invalid API key")))

    def test_subtitle_chunk_weight_accounts_for_length_and_punctuation(self):
        short_plain = build_video.subtitle_chunk_weight("in a new")
        long_paused = build_video.subtitle_chunk_weight("accountability, litigation.")
        self.assertGreater(long_paused, short_plain * 2)

    def test_save_feedback_store_caps_history_without_touching_bandit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_file = Path(tmpdir) / "feedback.json"
            store = {
                "feedback": [{"id": i} for i in range(620)],
                "approved_sessions": [{"s": i} for i in range(130)],
                "bandit": {"n_decisions": 620},
                "prototypes": {"pos": [1], "neg": [2]},
            }
            with patch.object(gate1, "FEEDBACK_FILE", fb_file):
                gate1.save_feedback_store(store)
            saved = json.loads(fb_file.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["feedback"]), gate1.MAX_FEEDBACK_HISTORY)
            self.assertEqual(saved["feedback"][0]["id"], 120)
            self.assertEqual(len(saved["approved_sessions"]), gate1.MAX_SESSION_HISTORY)
            self.assertEqual(saved["bandit"]["n_decisions"], 620)

    def test_gate2_regen_handles_called_process_error_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "script.md"
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: Title\n*Source: NPR*\n\nDraft text.\n\n---\n",
                encoding="utf-8",
            )
            with (
                patch.object(telegram_gate, "SCRIPT_FILE", script_path),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text") as mock_send,
                patch(
                    "telegram_gate.subprocess.run",
                    side_effect=subprocess.CalledProcessError(returncode=1, cmd="research_script.py"),
                ),
                patch("telegram_gate.poll_reply", side_effect=[("regen", 1), ("ok", 2)]),
            ):
                telegram_gate.run_gate2_telegram("tok", "123", 1)
                self.assertTrue(
                    any("temporary error" in str(call) for call in mock_send.call_args_list)
                )


    def test_clip_floor_rejects_low_scoring_pixabay_and_falls_through_to_wikimedia(self):
        import numpy as np
        from PIL import Image
        dummy_img = Image.new("RGB", (800, 600), (100, 120, 140))

        # Direct floor filtering check (SigLIP 2, MIN_CLIP_SCORE = 0.08)
        with (
            patch("research_script._download_thumb", return_value=dummy_img),
            patch(
                "research_script.score_images_with_siglip",
                return_value=([0.04, 0.21, 0.05], np.eye(3, dtype=np.float32)),
            ),
        ):
            kept = research_script._rank_candidates_with_clip(
                [
                    ("https://cdn.example.com/bathroom_sink.mp4", "https://cdn.example.com/t1.jpg"),
                    ("https://cdn.example.com/peatland_bog.mp4", "https://cdn.example.com/t2.jpg"),
                    ("https://cdn.example.com/neon_rain.mp4", "https://cdn.example.com/t3.jpg"),
                ],
                positive_prompt="Peatland wetland bog landscape",
                exclude_urls=set(),
                max_items=2,
            )
            self.assertEqual(kept, ["https://cdn.example.com/peatland_bog.mp4"])

        # End-to-end Pixabay (< floor) -> Wikimedia (>= floor) fallthrough check
        story = {
            "title": "Peatland Carbon Sink Collapse Accelerates",
            "headline": "Peatland Carbon Sink Collapse Accelerates",
            "vo_text": "Northern peatlands are releasing stored carbon. Permafrost thaw drives emissions. Scientists urge wetland protection.",
            "broll_queries": ["carbon sink", "permafrost thaw", "wetland marsh"],
            "image_urls": [],
        }
        pix_json = {
            "hits": [
                {"tags": "carbon, sink, kitchen", "videos": {"medium": {"url": "https://pix.example/sink.mp4", "thumbnail": "https://pix.example/sink.jpg"}}}
            ]
        }
        wiki_json = {
            "query": {
                "pages": {
                    "1": {"title": "File:Peatland.jpg", "imageinfo": [{"mime": "image/jpeg", "width": 1200, "height": 800, "thumburl": "https://wiki.example/peatland.jpg"}]}
                }
            }
        }

        def fake_get(url, **kwargs):
            resp = unittest.mock.MagicMock()
            resp.ok = True
            if "pixabay.com" in url:
                resp.json.return_value = pix_json
            elif "wikimedia.org" in url:
                resp.json.return_value = wiki_json
            else:
                resp.json.return_value = {}
            return resp

        def fake_siglip(imgs, positive_prompt=""):
            if len(imgs) == 2:
                return [0.22, 0.04], np.eye(2, dtype=np.float32)
            return [0.03] * len(imgs), np.eye(max(1, len(imgs)), dtype=np.float32)[: len(imgs)]

        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": "fake_key"}),
            patch("research_script.requests.get", side_effect=fake_get),
            patch("research_script._download_thumb", return_value=dummy_img),
            patch("research_script.score_images_with_siglip", side_effect=fake_siglip),
            patch("research_script._verify_media_asset", return_value=True),
        ):
            enriched = research_script.enrich_story_images([story], verify_assets=True)
            self.assertEqual(enriched[0], ["https://wiki.example/peatland.jpg"] * 3)

    def test_score_images_with_clip_applies_negative_prompt_weight(self):
        import numpy as np
        from PIL import Image
        import text_embedder

        imgs = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
        with (
            patch("text_embedder.encode_images_with_siglip", return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
            patch("text_embedder.encode_text_with_siglip", return_value=np.array([[1.0, 0.0]], dtype=np.float32)),
        ):
            scores = text_embedder.score_images_with_clip(imgs, "flooded street")
        self.assertAlmostEqual(scores[0], 1.0, places=4)
        self.assertAlmostEqual(scores[1], 0.0, places=4)
        self.assertEqual(text_embedder.score_images_with_clip([], "flooded street"), [])

    def test_publish_receipt_and_thumb_offset_helpers(self):
        import json
        import tempfile
        from pathlib import Path
        import publish

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "digest.mp4"
            vid.write_bytes(b"video-bytes")
            sha = publish._file_sha256(vid)
            self.assertEqual(len(sha), 64)

            rec_path = tmp / "receipt.json"
            rec = publish._load_publish_receipt(sha, receipt_path=rec_path)
            self.assertEqual(rec["platforms"], {})
            rec["platforms"]["youtube"] = {"id": "yt1"}
            publish._save_publish_receipt(rec, receipt_path=rec_path)
            loaded = publish._load_publish_receipt(sha, receipt_path=rec_path)
            self.assertEqual(loaded["platforms"]["youtube"]["id"], "yt1")

            rm_path = tmp / "render_meta.json"
            self.assertEqual(publish._resolve_thumb_offset_ms(rm_path), 6000)
            rm_path.write_text(json.dumps({"cold_open": True}), encoding="utf-8")
            self.assertEqual(publish._resolve_thumb_offset_ms(rm_path), 1000)
            rm_path.write_text(json.dumps({"thumb_offset_ms": 4200}), encoding="utf-8")
            self.assertEqual(publish._resolve_thumb_offset_ms(rm_path), 4200)

    def test_generate_audio_vo_sha256_and_telegram_alert(self):
        import generate_audio

        h1 = generate_audio._vo_sha256("Hello   world")
        h2 = generate_audio._vo_sha256("Hello world")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}),
            patch("generate_audio.requests.post") as mock_post,
        ):
            generate_audio._notify_telegram_failure("TTS failed")
            mock_post.assert_called_once()

    def test_publish_main_dry_run_and_receipt_skip(self):
        import json
        import tempfile
        from pathlib import Path
        import publish

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "daily_digest.mp4"
            vid.write_bytes(b"mp4-bytes")
            rec_path = tmp / "receipt.json"
            sha = publish._file_sha256(vid)
            rec_path.write_text(
                json.dumps({"video_sha256": sha, "platforms": {"youtube": "yt1", "instagram": "ig1", "facebook": "fb1"}}),
                encoding="utf-8",
            )
            fake_meta = {
                "title": "T #Shorts",
                "description": "D",
                "ig_caption": "IG",
                "fb_caption": "FB",
                "tags": ["a"],
                "duration": 90.0,
                "thumb_offset_ms": 6000,
            }
            with (
                patch.object(publish, "VIDEO_FILE", vid),
                patch.object(publish, "RECEIPT_FILE", rec_path),
                patch("publish.build_metadata", return_value=fake_meta),
                patch("publish.cleanup_daily"),
                patch("publish.retire_reviewed_urls") as mock_retire,
                patch("sys.argv", ["publish.py", "--dry-run"]),
            ):
                publish.main()
                mock_retire.assert_not_called()

            with (
                patch.object(publish, "VIDEO_FILE", vid),
                patch.object(publish, "RECEIPT_FILE", rec_path),
                patch("publish.build_metadata", return_value=fake_meta),
                patch("publish.upload_youtube") as mock_yt,
                patch("publish.upload_instagram") as mock_ig,
                patch("publish.upload_facebook") as mock_fb,
                patch("publish.upload_file_to_r2") as mock_r2,
                patch("publish.cleanup_daily"),
                patch("publish.retire_reviewed_urls") as mock_retire,
                patch("sys.argv", ["publish.py", "--target", "all", "--privacy", "public"]),
            ):
                publish.main()
                mock_yt.assert_not_called()
                mock_ig.assert_not_called()
                mock_fb.assert_not_called()
                mock_r2.assert_not_called()
                mock_retire.assert_called_once()

    def test_build_video_helpers_and_scraper_ssrf_guard(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock
        from PIL import Image
        import build_video
        import scraper

        self.assertTrue(scraper._is_safe_http_url("https://example.com/news"))
        self.assertFalse(scraper._is_safe_http_url("http://127.0.0.1/admin"))
        self.assertFalse(scraper._is_safe_http_url("file:///etc/passwd"))

        chunks = build_video.split_subtitle_chunks("One two three four five six, seven eight nine ten eleven twelve.")
        self.assertGreaterEqual(len(chunks), 2)

        buf = io.BytesIO()
        Image.new("RGB", (400, 300)).save(buf, format="JPEG")
        fake_resp = MagicMock()
        fake_resp.headers = {"content-type": "image/jpeg"}
        fake_resp.content = buf.getvalue()
        fake_resp.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir:
            dest_base = Path(tmpdir) / "img"
            with patch("build_video.requests.get", return_value=fake_resp):
                saved = build_video.download_valid_media("https://example.com/pic.jpg", dest_base)
            self.assertIsNotNone(saved)
            self.assertTrue(saved.exists())

    def test_generate_audio_uses_sha256_cache(self):
        import tempfile
        from pathlib import Path
        import generate_audio

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_path = tmp / "script.md"
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: Title\n*Source: NPR*\n\nCached narration text.\n\n---\n",
                encoding="utf-8",
            )
            audio_dir = tmp / "audio"
            audio_dir.mkdir()
            wav_path = audio_dir / "story_01.wav"
            wav_path.write_bytes(b"RIFF" + b"\x00" * 1200)
            (audio_dir / "story_01.sha256").write_text(
                generate_audio._vo_sha256("Cached narration text."),
                encoding="utf-8",
            )
            with (
                patch.dict("os.environ", {"GEMINI_API_KEY": "fake"}),
                patch.object(generate_audio, "SCRIPT_FILE", script_path),
                patch.object(generate_audio, "META_FILE", tmp / "missing_meta.json"),
                patch.object(generate_audio, "AUDIO_DIR", audio_dir),
                patch("generate_audio.genai.Client") as mock_client,
            ):
                generate_audio.generate_audio()
                mock_client.return_value.models.generate_content.assert_not_called()
                self.assertTrue((audio_dir / "audio_manifest.json").exists())

    def test_research_script_thumb_and_build_video_vitals_override(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock
        from PIL import Image
        import build_video
        import research_script

        self.assertEqual(research_script.now_ist().tzinfo.key, "Asia/Kolkata")
        self.assertEqual(
            research_script._normalize_beat_queries({"broll_queries": "flood street, dry river"}),
            ["flood street", "dry river", "earth climate"],
        )

        buf = io.BytesIO()
        Image.new("RGB", (200, 150)).save(buf, format="JPEG")
        ok_resp = MagicMock(ok=True, content=buf.getvalue())
        with patch("research_script.requests.get", return_value=ok_resp):
            im = research_script._download_thumb("https://img.example/ok.jpg")
            self.assertIsNotNone(im)
        self.assertIsNone(research_script._download_thumb(""))

        with tempfile.TemporaryDirectory() as tmpdir:
            sp = Path(tmpdir) / "script.md"
            sp.write_text(
                "- **Stat:** 4.2x\n- **Description:** Updated desc\n- **Source:** NOAA\n",
                encoding="utf-8",
            )
            ov = build_video.parse_gate2_vitals_overrides(sp, {"key_stat": {"number": "1x"}})
            self.assertEqual(ov["number"], "4.2x")
            self.assertEqual(ov["description"], "Updated desc")
            self.assertEqual(ov["source"], "NOAA")

    def test_generate_audio_synthesizes_with_retry_and_writes_sha256(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock
        import generate_audio

        import io
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * 120)
        part = MagicMock()
        part.inline_data.data = buf.getvalue()
        resp = MagicMock()
        resp.candidates = [MagicMock(content=MagicMock(parts=[part]))]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_path = tmp / "script.md"
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: Title\n*Source: NPR*\n\nFresh narration.\n\n---\n",
                encoding="utf-8",
            )
            audio_dir = tmp / "audio"
            with (
                patch.dict("os.environ", {"GEMINI_API_KEY": "fake"}),
                patch.object(generate_audio, "SCRIPT_FILE", script_path),
                patch.object(generate_audio, "META_FILE", tmp / "missing_meta.json"),
                patch.object(generate_audio, "AUDIO_DIR", audio_dir),
                patch("generate_audio.time.sleep") as mock_sleep,
                patch("generate_audio.genai.Client") as mock_client,
            ):
                mock_client.return_value.models.generate_content.side_effect = [
                    RuntimeError("429 RESOURCE_EXHAUSTED"),
                    resp,
                ]
                generate_audio.generate_audio()
                mock_sleep.assert_called_once()
                self.assertTrue((audio_dir / "story_01.wav").exists())
                self.assertTrue((audio_dir / "story_01.sha256").exists())

    def test_enrich_story_images_scrapes_article_and_ranks_with_clip(self):
        import numpy as np
        from PIL import Image
        import research_script

        story = {
            "headline": "Glacier Melt Accelerates",
            "url": "https://news.example/glacier",
            "broll_queries": ["glacier ice", "ocean wave", "polar coast"],
            "vo_text": "Glacier melt speeds up. Sea levels rise. Coastal towns adapt.",
        }
        dummy_img = Image.new("RGB", (800, 600))
        wiki_cand = research_script.MediaCandidate(
            url="https://wiki.example/c.jpg",
            thumb_url="https://wiki.example/c.jpg",
            source_tier=2,
            source_name="wikimedia",
            media_type="image",
        )
        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": ""}),
            patch("research_script.fetch_article_data", return_value=(story["url"], "text", ["https://img.example/a.jpg", "https://img.example/b.jpg"], None)),
            patch("research_script._download_thumb", return_value=dummy_img),
            patch(
                "research_script.score_images_with_siglip",
                side_effect=[
                    ([0.18, 0.25], np.eye(2, dtype=np.float32)),
                    ([0.22], np.array([[1.0, 0.0]], dtype=np.float32)),
                ],
            ),
            patch("research_script._collect_wikimedia_candidates", return_value=[wiki_cand]),
            patch("research_script._collect_nasa_candidates", return_value=[]),
            patch("research_script._collect_openverse_candidates", return_value=[]),
            patch("research_script._verify_media_asset", return_value=True),
        ):
            enriched = research_script.enrich_story_images([story], verify_assets=True)
        self.assertEqual(
            enriched[0],
            ["https://img.example/b.jpg", "https://img.example/a.jpg", "https://wiki.example/c.jpg"],
        )

    def test_encode_frames_loudnorm_and_cold_open_cli(self):
        from pathlib import Path
        import build_video

        with patch("build_video.subprocess.run") as mock_run:
            build_video.encode_frames_with_audio(
                Path("frames"), Path("a.wav"), 5.0, Path("out.mp4"), normalize_loudness=True
            )
            cmd_loud = mock_run.call_args[0][0]
            self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", " ".join(cmd_loud))

            build_video.encode_frames_with_audio(
                Path("frames"), Path("a.wav"), 5.0, Path("out.mp4"), normalize_loudness=False
            )
            cmd_plain = mock_run.call_args[0][0]
            self.assertNotIn("loudnorm", " ".join(cmd_plain))

        with (
            patch("build_video.build_final_video") as mock_bfv,
            patch("sys.argv", ["build_video.py", "--cold-open"]),
        ):
            build_video.main()
            mock_bfv.assert_called_once_with(cold_open=True)

    def test_pixabay_thumb_url_and_bad_tags_filtering(self):
        from unittest.mock import MagicMock
        import research_script

        self.assertEqual(
            research_script._pixabay_thumb_url({"picture_id": "abc"}, {}),
            "https://i.vimeocdn.com/video/abc_640x360.jpg",
        )
        self.assertEqual(
            research_script._pixabay_thumb_url({"videos": {"small": {"thumbnail": "https://t.jpg"}}}, {}),
            "https://t.jpg",
        )

        pix_resp = MagicMock(ok=True)
        pix_resp.json.return_value = {
            "hits": [
                {"tags": "kitchen pot steam", "videos": {"medium": {"url": "https://cdn.pixabay.com/pot.mp4"}}},
                {"tags": "monsoon rain", "picture_id": "xyz", "videos": {"medium": {"url": "https://cdn.pixabay.com/rain.mp4"}}},
            ]
        }
        with (
            patch("research_script.requests.get", return_value=pix_resp),
            patch("research_script._rank_candidates_with_clip", side_effect=lambda cands, *a, **kw: [c.url for c in cands][:1]) as mock_rank,
        ):
            picked = research_script._fetch_pixabay_broll("monsoon rain", "key", "rain street", set())
            self.assertEqual(picked, ["https://cdn.pixabay.com/pot.mp4"])
            mock_rank.assert_called_once()

    def test_fetch_wikimedia_images_parses_pages_and_filters_excluded(self):
        from unittest.mock import MagicMock
        import research_script

        wiki_resp = MagicMock(ok=True)
        wiki_resp.json.return_value = {
            "query": {
                "pages": {
                    "1": {"imageinfo": [{"url": "https://wiki.example/a.jpg", "thumburl": "https://wiki.example/a_t.jpg", "mime": "image/jpeg", "width": 800, "height": 600}]},
                    "2": {"imageinfo": [{"url": "https://wiki.example/b.jpg", "thumburl": "https://wiki.example/b_t.jpg", "mime": "image/jpeg", "width": 800, "height": 600}]},
                }
            }
        }
        with (
            patch("research_script.requests.get", return_value=wiki_resp),
            patch("research_script._rank_candidates_with_clip", side_effect=lambda cands, *a, **kw: [c.url for c in cands]),
        ):
            picked = research_script._fetch_wikimedia_images("flood", "flood", exclude_urls={"https://wiki.example/a_t.jpg"})
            self.assertEqual(picked, ["https://wiki.example/b_t.jpg"])
            self.assertEqual(research_script._fetch_wikimedia_images("", ""), [])

    def test_get_clip_embedder_and_private_ip_ssrf_checks(self):
        from unittest.mock import MagicMock
        import scraper
        import text_embedder

        self.assertFalse(scraper._is_safe_http_url("http://localhost:8080/a"))
        self.assertFalse(scraper._is_safe_http_url("http://10.0.0.5/a"))
        self.assertFalse(scraper._is_safe_http_url("http://192.168.1.1/a"))

        fake_model = MagicMock()
        text_embedder._SIGLIP_MODEL = None
        text_embedder._SIGLIP_PROCESSOR = None
        with (
            patch("transformers.AutoProcessor.from_pretrained", side_effect=[OSError("offline miss"), "FAKE_PROC"]) as mock_ap,
            patch("transformers.AutoModel.from_pretrained", return_value=fake_model),
        ):
            m1, p1 = text_embedder.get_clip_embedder()
            m2, p2 = text_embedder.get_clip_embedder()
            self.assertIs(m1, fake_model)
            self.assertIs(m2, fake_model)
            self.assertEqual(p1, "FAKE_PROC")
            self.assertEqual(p2, "FAKE_PROC")
            self.assertEqual(mock_ap.call_count, 2)
        text_embedder._SIGLIP_MODEL = None
        text_embedder._SIGLIP_PROCESSOR = None

    def test_build_research_prompt_uses_actual_story_count(self):
        import research_script

        stories = [
            {"title": f"Climate Story {i}", "source_name": "Grist", "url": f"https://ex.com/{i}", "content": "Text"}
            for i in range(1, 5)
        ]
        prompt = research_script.build_research_prompt(stories, [])
        self.assertIn("APPROVED 4 STORIES:", prompt)
        self.assertNotIn("APPROVED 5 STORIES:", prompt)

    def test_clip_prompt_decoupled_from_bquery_tiebreaker_and_headline_fallback(self):
        import numpy as np
        from PIL import Image
        import research_script

        dummy_img = Image.new("RGB", (800, 600))
        # Near-tie with no location advantage: MP4 (0.20 * 1.012 = 0.2024) beats JPG (0.201)
        with (
            patch("research_script._download_thumb", return_value=dummy_img),
            patch(
                "research_script.score_images_with_siglip",
                return_value=([0.201, 0.20], np.eye(2, dtype=np.float32)),
            ),
        ):
            tie_win = research_script._rank_candidates_with_clip(
                [("https://wiki.example/a.jpg", "https://wiki.example/a.jpg"), ("https://pix.example/b.mp4", "https://pix.example/b.jpg")],
                positive_prompt="Heatwave streets in bright midday sun",
                exclude_urls=set(),
                max_items=1,
            )
            self.assertEqual(tie_win, ["https://pix.example/b.mp4"])

        # Decoupled prompt + headline fallback when beat query returns empty
        story = {
            "headline": "Glacier Melt Accelerates In Greenland",
            "vo_text": "Ice loss accelerates. Coastal tides rise. Towns adapt.",
            "broll_queries": ["thermometer reading", "empty shelf", "satellite dish"],
            "image_urls": [],
        }
        seen_prompts = []

        def fake_pool(query, pix_key, clip_prompt, seen_urls, location="", **kwargs):
            seen_prompts.append((query, clip_prompt))
            if query == "thermometer reading":
                return []  # Triggers headline fallback!
            u = f"https://wiki.example/{query.replace(' ', '_')}.jpg"
            return [(research_script.MediaCandidate(url=u, thumb_url=u, source_tier=2, source_name="wikimedia"), None)]

        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": "k"}),
            patch("research_script._pool_and_rank_beat", side_effect=fake_pool),
            patch("research_script._verify_media_asset", return_value=True),
        ):
            enriched = research_script.enrich_story_images([story], verify_assets=True)

        self.assertEqual(len(enriched[0]), 3)
        expected_fallback = research_script._fallback_beat_queries(story["headline"])[0]
        self.assertTrue(any(q == expected_fallback for q, _ in seen_prompts))
        for bq, cp in seen_prompts:
            self.assertIn("Glacier Melt Accelerates In Greenland", cp)
            if bq in story["broll_queries"]:
                self.assertNotIn(bq, cp)

    def test_patch_script_broll_and_refresh_story_broll(self):
        import json
        import tempfile
        from pathlib import Path
        import research_script

        sample_md = (
            "## [0:05 - 0:24] Story 1: Glacier Melt\n"
            "*Source: Grist  |  Visuals: 2  |  B-Roll: old one · old two*\n\n"
            "Narration text.\n\n---\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sp = tmp / "script.md"
            mp = tmp / "script_meta.json"
            sp.write_text(sample_md, encoding="utf-8")
            mp.write_text(
                json.dumps({
                    "stories": [
                        {
                            "index": 1,
                            "headline": "Glacier Melt",
                            "source_name": "Grist",
                            "vo_text": "Ice melts.",
                            "broll_queries": ["old one", "old two"],
                            "image_urls": ["https://old.jpg"],
                        }
                    ]
                }),
                encoding="utf-8",
            )
            with patch("research_script.enrich_story_images", return_value=[["https://new1.jpg", "https://new2.mp4", "https://new3.jpg"]]):
                norm_qs, new_urls, distinct_count = research_script.refresh_story_broll(
                    1, ["ice shelf", "arctic sea", "glacier cliff"], script_path=sp, meta_path=mp
                )
            self.assertEqual(norm_qs, ["ice shelf", "arctic sea", "glacier cliff"])
            self.assertEqual(len(new_urls), 3)
            self.assertEqual(distinct_count, 3)
            self.assertIn("Visuals: 3  |  B-Roll: ice shelf · arctic sea · glacier cliff*", sp.read_text(encoding="utf-8"))
            updated_meta = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(updated_meta["stories"][0]["image_urls"], new_urls)

            with self.assertRaises(ValueError):
                research_script.refresh_story_broll(9, ["ice shelf"], script_path=sp, meta_path=mp)

    def test_download_valid_media_uses_wikimedia_compliant_user_agent(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock
        from PIL import Image
        import build_video

        buf = io.BytesIO()
        Image.new("RGB", (400, 300)).save(buf, format="JPEG")
        fake_resp = MagicMock()
        fake_resp.headers = {"content-type": "image/jpeg"}
        fake_resp.content = buf.getvalue()
        fake_resp.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("build_video.requests.get", return_value=fake_resp) as mock_get:
                saved = build_video.download_valid_media("https://upload.wikimedia.org/pic.jpg", Path(tmpdir) / "w")
            self.assertIsNotNone(saved)
            ua = mock_get.call_args.kwargs["headers"]["User-Agent"]
            self.assertEqual(ua, "ThePuddleTimes/1.0 (+https://github.com/waghnimish/the-puddle-times)")

    def test_pixabay_photos_three_way_pool_location_and_episode_dedup(self):
        from unittest.mock import MagicMock
        import research_script

        # Missing key / empty query / non-OK checks for _collect_pixabay_photo_candidates
        self.assertEqual(research_script._collect_pixabay_photo_candidates("forest", "", set()), [])
        self.assertEqual(research_script._collect_pixabay_photo_candidates("", "key", set()), [])

        photo_resp = MagicMock(ok=True)
        photo_resp.json.return_value = {
            "hits": [
                {"largeImageURL": "https://pix.example/photo1.jpg", "previewURL": "https://pix.example/p1_s.jpg"},
                {"webformatURL": "https://pix.example/photo2.jpg"},
            ]
        }
        with patch("research_script.requests.get", return_value=photo_resp):
            cands = research_script._collect_pixabay_photo_candidates(
                "wildfire smoke", "key", {"https://pix.example/photo2.jpg"}
            )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].url, "https://pix.example/photo1.jpg")
        self.assertEqual(cands[0].thumb_url, "https://pix.example/p1_s.jpg")

        # Tier 2 pooling + location-anchored Wikimedia (with fallback to b_query when empty)
        wiki_calls = []

        def fake_wiki(q, excl, location_matched=False):
            wiki_calls.append(q)
            if q == "Amazon Peru wildfire smoke":
                return []  # triggers fallback to clean b_query
            return [research_script.MediaCandidate(url="https://wiki.example/amazon.jpg", thumb_url="https://wiki.example/amazon.jpg", source_tier=2, source_name="wikimedia")]

        with (
            patch("research_script._collect_pixabay_candidates", return_value=[research_script.MediaCandidate(url="https://pix.example/v.mp4", thumb_url="t1", source_tier=2, source_name="pixabay_video", media_type="video")]) as mock_pv,
            patch("research_script._collect_wikimedia_candidates", side_effect=fake_wiki),
            patch("research_script._collect_nasa_candidates", return_value=[]),
            patch("research_script._collect_openverse_candidates", return_value=[]),
            patch("research_script._collect_coverr_candidates", return_value=[]),
            patch("research_script._score_and_rank_candidates", side_effect=lambda c, *a, **kw: [(c[0], None)]) as mock_rank,
        ):
            picked = research_script._pool_and_rank_beat(
                "wildfire smoke", "key", "Smoke rising above rainforest trees", set(), location="Amazon Peru", tier=2
            )
        self.assertEqual(picked[0][0].url, "https://wiki.example/amazon.jpg")
        mock_pv.assert_called_once_with("wildfire smoke", "key", set())
        self.assertEqual(wiki_calls, ["Amazon Peru wildfire smoke", "wildfire smoke"])
        pooled = mock_rank.call_args.args[0]
        self.assertEqual(len(pooled), 2)

        # Episode-wide deduplication prevents Story 2 from reusing Story 1's visual
        s1 = {"headline": "Story 1", "vo_text": "A. B. C.", "broll_queries": ["q1 a", "q1 b", "q1 c"], "image_urls": []}
        s2 = {"headline": "Story 2", "vo_text": "D. E. F.", "broll_queries": ["q2 a", "q2 b", "q2 c"], "image_urls": []}

        def fake_pool_dedup(q, pk, cp, seen, location="", **kwargs):
            for u in ["https://shared.example/1.jpg", "https://unique.example/2.jpg", "https://unique.example/3.jpg",
                      "https://unique.example/4.jpg", "https://unique.example/5.jpg", "https://unique.example/6.jpg"]:
                if u not in seen:
                    return [(research_script.MediaCandidate(url=u, thumb_url=u, source_tier=2), None)]
            return []

        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": "k"}),
            patch("research_script._pool_and_rank_beat", side_effect=fake_pool_dedup),
            patch("research_script._verify_media_asset", return_value=True),
        ):
            res = research_script.enrich_story_images([s1, s2], verify_assets=True)
        self.assertEqual(len(set(res[0] + res[1])), 6)

    def test_synthesize_script_json_skips_search_by_default_and_falls_back_model(self):
        from unittest.mock import MagicMock
        import research_script

        ok_resp = MagicMock(text='{"stories": [], "key_stat": {"number": "1x"}}')
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = [
            RuntimeError("503 UNAVAILABLE"),
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            MagicMock(text="{bad json"),
            ok_resp,
        ]

        with (
            patch.dict("os.environ", {"ENABLE_SEARCH_GROUNDING": "false"}),
            patch("time.sleep"),
        ):
            data, urls = research_script._synthesize_script_json(fake_client, "prompt")
        self.assertEqual(data["key_stat"]["number"], "1x")
        self.assertEqual(urls, [])
        self.assertEqual(fake_client.models.generate_content.call_count, 4)
        self.assertEqual(
            fake_client.models.generate_content.call_args_list[2].kwargs["model"],
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(
            fake_client.models.generate_content.call_args_list[0].kwargs["config"].response_mime_type,
            "application/json",
        )

    def test_tts_pacing_waits_min_interval_between_sequential_calls(self):
        from unittest.mock import MagicMock

        with patch.object(generate_audio, "TTS_MIN_INTERVAL_SEC", 21.0):
            with (
                patch("generate_audio.time.monotonic", return_value=105.0),
                patch("generate_audio.time.sleep") as mock_sleep,
            ):
                generate_audio._pace_tts_request(100.0)
            mock_sleep.assert_called_once_with(16.0)

            with (
                patch("generate_audio.time.monotonic", return_value=125.0),
                patch("generate_audio.time.sleep") as mock_sleep_done,
            ):
                generate_audio._pace_tts_request(100.0)
            mock_sleep_done.assert_not_called()

        with patch.object(generate_audio, "TTS_MIN_INTERVAL_SEC", 0.0):
            with patch("generate_audio.time.sleep") as mock_sleep_zero:
                generate_audio._pace_tts_request(100.0)
            mock_sleep_zero.assert_not_called()

        # Sequential 2-story run paces before Story 2
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_path = tmp / "script.md"
            audio_dir = tmp / "audio"
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: One\n*Source: Grist*\n\nHello one.\n\n---\n"
                "## [0:25 - 0:44] Story 2: Two\n*Source: BBC*\n\nHello two.\n\n---\n",
                encoding="utf-8",
            )
            import io
            import wave
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(b"\x00\x00" * 1200)
            fake_part = MagicMock()
            fake_part.inline_data.data = buf.getvalue()
            fake_resp = MagicMock()
            fake_resp.candidates = [MagicMock(content=MagicMock(parts=[fake_part]))]
            fake_client = MagicMock()
            fake_client.models.generate_content.return_value = fake_resp

            with (
                patch.object(generate_audio, "SCRIPT_FILE", script_path),
                patch.object(generate_audio, "AUDIO_DIR", audio_dir),
                patch.object(generate_audio, "TTS_MIN_INTERVAL_SEC", 21.0),
                patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
                patch("generate_audio.capture_script_feedback"),
                patch("generate_audio.genai.Client", return_value=fake_client),
                patch("generate_audio.time.monotonic", side_effect=[100.0, 105.0, 126.0]),
                patch("generate_audio.time.sleep") as mock_sleep_seq,
            ):
                generate_audio.generate_audio()

            self.assertEqual(fake_client.models.generate_content.call_count, 2)
            mock_sleep_seq.assert_called_once_with(16.0)

    def test_generate_audio_reuses_existing_valid_wav_without_sha256_sidecar(self):
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_path = tmp / "script.md"
            audio_dir = tmp / "audio"
            audio_dir.mkdir()
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: One\n*Source: Grist*\n\nExisting narration.\n\n---\n",
                encoding="utf-8",
            )
            wav_path = audio_dir / "story_01.wav"
            wav_path.write_bytes(b"RIFF" + b"\x00" * 2048)

            fake_client = MagicMock()
            with (
                patch.object(generate_audio, "SCRIPT_FILE", script_path),
                patch.object(generate_audio, "AUDIO_DIR", audio_dir),
                patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
                patch("generate_audio.capture_script_feedback"),
                patch("generate_audio.genai.Client", return_value=fake_client),
            ):
                generate_audio.generate_audio()

            fake_client.models.generate_content.assert_not_called()
            manifest = json.loads((audio_dir / "audio_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest), 1)

            # Mismatched .sha256 triggers re-synthesis
            (audio_dir / "story_01.sha256").write_text("stale-hash", encoding="utf-8")
            self.assertFalse(
                generate_audio._has_reusable_audio(
                    wav_path, audio_dir / "story_01.sha256", generate_audio._vo_sha256("Existing narration.")
                )
            )

    def test_tts_smart_429_retry_backoff_and_daily_quota_fail_fast(self):
        from unittest.mock import MagicMock

        # Daily RPD error fails fast without sleeping or retrying
        daily_err = RuntimeError(
            "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier limit exceeded (RPD)"
        )
        self.assertTrue(generate_audio._is_daily_quota_error(daily_err))

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = daily_err
        with patch("generate_audio.time.sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                generate_audio._synthesize_story_with_retry(fake_client, {"vo_text": "hello"})
        self.assertEqual(fake_client.models.generate_content.call_count, 1)
        mock_sleep.assert_not_called()

        # Transient 429 parses explicit Retry in Xs and otherwise uses bounded (25, 45, 65)
        self.assertEqual(
            generate_audio._parse_retry_delay_sec(RuntimeError("429 Please retry in 33.5s.")),
            33.5,
        )
        self.assertEqual(
            generate_audio._compute_retry_wait_sec(RuntimeError("429 RESOURCE_EXHAUSTED"), 0),
            25.0,
        )
        self.assertEqual(
            generate_audio._compute_retry_wait_sec(RuntimeError("429 RESOURCE_EXHAUSTED"), 1),
            45.0,
        )
        self.assertEqual(
            generate_audio._compute_retry_wait_sec(RuntimeError("429 RESOURCE_EXHAUSTED"), 2),
            65.0,
        )

        ok_resp = MagicMock()
        transient_client = MagicMock()
        transient_client.models.generate_content.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED: retry in 12s"),
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            ok_resp,
        ]
        with patch("generate_audio.time.sleep") as mock_retry_sleep:
            res = generate_audio._synthesize_story_with_retry(transient_client, {"vo_text": "hello"})
        self.assertIs(res, ok_resp)
        self.assertEqual(transient_client.models.generate_content.call_count, 3)
        self.assertEqual([c.args[0] for c in mock_retry_sleep.call_args_list], [12.0, 45.0])


if __name__ == "__main__":
    unittest.main()
