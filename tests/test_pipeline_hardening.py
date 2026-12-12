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
        self.assertEqual(qs, ["industrial fishing", "antarctica sea", "penguin"])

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
        from PIL import Image
        dummy_img = Image.new("RGB", (200, 150), (100, 120, 140))

        # Direct floor filtering check
        with (
            patch("research_script._download_thumb", return_value=dummy_img),
            patch("research_script.score_images_with_clip", return_value=[0.08, 0.21, 0.11]),
        ):
            kept = research_script._rank_candidates_with_clip(
                [
                    ("https://cdn.example.com/bathroom_sink.mp4", "https://cdn.example.com/t1.jpg"),
                    ("https://cdn.example.com/peatland_bog.mp4", "https://cdn.example.com/t2.jpg"),
                    ("https://cdn.example.com/neon_rain.mp4", "https://cdn.example.com/t3.jpg"),
                ],
                positive_prompt="Documentary news footage of carbon sink",
                exclude_urls=set(),
                max_items=2,
            )
            self.assertEqual(kept, ["https://cdn.example.com/peatland_bog.mp4"])

        # End-to-end Pixabay (< 0.13) -> Wikimedia (>= 0.13) fallthrough check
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
                    "1": {"imageinfo": [{"mime": "image/jpeg", "width": 1200, "height": 800, "thumburl": "https://wiki.example/peatland.jpg"}]}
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
            return resp

        # Pixabay candidate scores 0.07 (< 0.13 -> rejected), Wikimedia candidate scores 0.22 (>= 0.13 -> accepted)
        score_seq = [[0.07], [0.22], [0.06], [0.24], [0.05], [0.20]]
        with (
            patch.dict("os.environ", {"PIXABAY_API_KEY": "fake_key"}),
            patch("research_script.requests.get", side_effect=fake_get),
            patch("research_script._download_thumb", return_value=dummy_img),
            patch("research_script.score_images_with_clip", side_effect=score_seq),
        ):
            enriched = research_script.enrich_story_images([story])
            self.assertEqual(enriched[0], ["https://wiki.example/peatland.jpg"])

    def test_score_images_with_clip_applies_negative_prompt_weight(self):
        from unittest.mock import MagicMock
        import numpy as np
        from PIL import Image
        import text_embedder

        fake_model = MagicMock()
        # 2 image embeddings + 2 prompt embeddings (pos, neg)
        fake_model.encode.side_effect = [
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        ]
        imgs = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
        with patch("text_embedder.get_clip_embedder", return_value=fake_model):
            scores = text_embedder.score_images_with_clip(imgs, "flooded street", "neon cyberpunk", neg_weight=0.35)
        self.assertAlmostEqual(scores[0], 1.0, places=4)
        self.assertAlmostEqual(scores[1], -0.35, places=4)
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


if __name__ == "__main__":
    unittest.main()
