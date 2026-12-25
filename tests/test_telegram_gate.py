import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import telegram_gate


class TestTelegramGate(unittest.TestCase):
    def test_format_gate1_slate_includes_candidates_and_commands(self):
        candidates = [
            {
                "score": 88,
                "title": "Arctic Report Card Released",
                "source_name": "NPR",
                "pillar_label": "Earth Science",
            },
            {
                "score": 76,
                "title": "India Humid Heat Wave Projection",
                "source_name": "Mongabay",
                "pillar_label": "Frontline",
            },
        ]
        msg = telegram_gate.format_gate1_slate(candidates, n_decisions=12, bad_fits={2: "too narrow"})
        self.assertIn("1. [88/100] Arctic Report Card Released", msg)
        self.assertIn("2. [76/100] [BAD FIT] India Humid Heat Wave Projection", msg)
        self.assertIn("RL decisions: 12", msg)
        self.assertIn("1 3 5 6 8", msg)

    def test_patch_script_story_replaces_target_story_only(self):
        sample = (
            "## [0:05 - 0:24] Story 1: Title One\n"
            "*Source: NPR*\n\n"
            "Old story one narration.\n\n"
            "## [0:25 - 0:44] Story 2: Title Two\n"
            "*Source: BBC*\n\n"
            "Old story two narration.\n\n"
            "---\n"
        )
        updated, ok = telegram_gate.patch_script_story(sample, 1, "New story one narration.")
        self.assertTrue(ok)
        self.assertIn("New story one narration.", updated)
        self.assertNotIn("Old story one narration.", updated)
        self.assertIn("Old story two narration.", updated)

        _, missing = telegram_gate.patch_script_story(sample, 9, "Nope")
        self.assertFalse(missing)

    def test_send_text_splits_long_messages_and_webhook_helpers(self):
        long_msg = ("Line of text\n" * 400)
        with patch("telegram_gate._tg_call", return_value={"ok": True, "result": [{"update_id": 9}]}) as mock_call:
            telegram_gate.send_text("tok", "123", long_msg)
            self.assertGreaterEqual(mock_call.call_count, 2)

            offset = telegram_gate.disable_webhook_for_polling("tok")
            self.assertEqual(offset, 10)

            with patch.dict("os.environ", {"TELEGRAM_WEBHOOK_SECRET": "sec"}):
                telegram_gate.restore_webhook("tok", "https://worker.example.dev")

    def test_poll_reply_filters_chat_id(self):
        resp = {
            "ok": True,
            "result": [
                {"update_id": 1, "message": {"chat": {"id": 999}, "text": "wrong chat"}},
                {"update_id": 2, "message": {"chat": {"id": 123}, "text": "ok"}},
            ],
        }
        with patch("telegram_gate._tg_call", return_value=resp):
            text, next_offset = telegram_gate.poll_reply("tok", "123", 0, timeout_minutes=1)
        self.assertEqual(text, "ok")
        self.assertEqual(next_offset, 3)

    def test_gate2_and_gate3_flows_with_mocks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script_path = tmp / "script.md"
            script_path.write_text(
                "## [0:05 - 0:24] Story 1: Title\n*Source: NPR*\n\nInitial text.\n\n---\n",
                encoding="utf-8",
            )
            video_path = tmp / "daily_digest.mp4"
            video_path.write_bytes(b"mp4")
            mode_path = tmp / "publish_privacy.txt"

            with (
                patch.object(telegram_gate, "SCRIPT_FILE", script_path),
                patch.object(telegram_gate, "VIDEO_FILE", video_path),
                patch.object(telegram_gate, "PUBLISH_MODE_FILE", mode_path),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text"),
                patch("telegram_gate.send_video"),
                patch(
                    "telegram_gate.poll_reply",
                    side_effect=[("edit 1: Edited text.", 1), ("ok", 2), ("publish", 3)],
                ),
            ):
                telegram_gate.run_gate2_telegram("tok", "123", 1)
                self.assertIn("Edited text.", script_path.read_text(encoding="utf-8"))

                telegram_gate.run_gate3_telegram("tok", "123", 1)
                self.assertEqual(mode_path.read_text(encoding="utf-8"), "public")

    def test_gate1_flow_with_mocks(self):
        candidates = {
            "candidates": [
                {
                    "title": "Story One",
                    "url": "https://example.com/1",
                    "source_name": "NPR",
                    "pillar_label": "Earth",
                    "score": 85,
                    "bandit_features": [1.0] * 8,
                },
                {
                    "title": "Story Two",
                    "url": "https://example.com/2",
                    "source_name": "BBC",
                    "pillar_label": "Frontline",
                    "score": 70,
                    "bandit_features": [0.5] * 8,
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cand_path = tmp / "candidates.json"
            cand_path.write_text(json.dumps(candidates), encoding="utf-8")
            shortlist_path = tmp / "shortlist.json"
            with (
                patch.object(telegram_gate, "CANDIDATES_FILE", cand_path),
                patch("telegram_gate.load_feedback_store", return_value={"feedback": [], "approved_sessions": [], "bandit": {"n_decisions": 0}, "prototypes": {}}),
                patch("telegram_gate.save_feedback_store"),
                patch("telegram_gate.append_feedback"),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text"),
                patch("telegram_gate.poll_reply", side_effect=[("x 2: noise", 1), ("1", 2)]),
                patch("telegram_gate.Path", side_effect=lambda p: shortlist_path if p == "shortlist.json" else Path(p)),
            ):
                telegram_gate.run_gate1_telegram("tok", "123", 1)
            saved = json.loads(shortlist_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["title"], "Story One")

    def test_tg_helpers_and_main_dispatch(self):
        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123", "TELEGRAM_WEBHOOK_URL": "https://w.dev"}),
            patch("telegram_gate.requests.post") as mock_post,
        ):
            mock_post.return_value.json.return_value = {"ok": True, "result": {}}
            mock_post.return_value.raise_for_status.return_value = None
            tok, cid, wh = telegram_gate._tg_config()
            self.assertEqual((tok, cid, wh), ("tok", "123", "https://w.dev"))

            with tempfile.TemporaryDirectory() as tmpdir:
                vp = Path(tmpdir) / "v.mp4"
                vp.write_bytes(b"mp4")
                telegram_gate.send_video(tok, cid, vp, "cap")
            self.assertEqual(mock_post.call_count, 1)

        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123", "TELEGRAM_WEBHOOK_URL": "https://w.dev"}),
            patch("telegram_gate.restore_webhook") as mock_rw,
            patch("sys.argv", ["telegram_gate.py", "--restore-webhook"]),
        ):
            telegram_gate.main()
            mock_rw.assert_called_once()

        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}),
            patch("telegram_gate.run_gate1_telegram", side_effect=TimeoutError("timed out")),
            patch("telegram_gate.send_text") as mock_send,
            patch("sys.argv", ["telegram_gate.py", "--gate", "1"]),
        ):
            with self.assertRaises(SystemExit):
                telegram_gate.main()
            mock_send.assert_called_once()

    def test_send_video_compresses_oversized_preview_and_falls_back_to_r2(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            master = tmp / "daily_digest.mp4"
            master.write_bytes(b"master")
            preview = tmp / "tg_preview.mp4"
            preview.write_bytes(b"small")

            fake_stat = type("S", (), {"st_size": 55 * 1024 * 1024})()
            with (
                patch.object(Path, "stat", return_value=fake_stat),
                patch("telegram_gate._make_telegram_preview", return_value=preview) as mock_comp,
                patch("telegram_gate._tg_call") as mock_tg,
            ):
                telegram_gate.send_video("tok", "123", master, "Gate 3")
                mock_comp.assert_called_once_with(master)
                mock_tg.assert_called_once()

            preview.write_bytes(b"small")
            with (
                patch.object(Path, "stat", return_value=fake_stat),
                patch("telegram_gate._make_telegram_preview", return_value=preview),
                patch("telegram_gate._tg_call", side_effect=RuntimeError("413")),
                patch("r2_sync.upload_file_to_r2", return_value="https://r2.dev/tg_preview.mp4"),
                patch("telegram_gate.send_text") as mock_txt,
            ):
                telegram_gate.send_video("tok", "123", master, "Gate 3")
                mock_txt.assert_called_once()
                self.assertIn("https://r2.dev/tg_preview.mp4", mock_txt.call_args.args[2])

    def test_gate1_v_and_gate2_regen_and_cancel_paths(self):
        candidates = {
            "candidates": [
                {"title": "Story One", "url": "https://example.com/1", "source_name": "NPR", "pillar_label": "Earth", "score": 85, "content": "Body text"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cand_path = tmp / "candidates.json"
            cand_path.write_text(json.dumps(candidates), encoding="utf-8")
            script_path = tmp / "script.md"
            script_path.write_text("## [0:05 - 0:24] Story 1: T\n*Source: NPR*\n\nOld.\n\n---\n", encoding="utf-8")
            with (
                patch.object(telegram_gate, "CANDIDATES_FILE", cand_path),
                patch.object(telegram_gate, "SCRIPT_FILE", script_path),
                patch("telegram_gate.load_feedback_store", return_value={"feedback": [], "approved_sessions": [], "bandit": {"n_decisions": 0}, "prototypes": {}}),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text") as mock_send,
                patch("telegram_gate.poll_reply", side_effect=[("v 1", 1), ("q", 2)]),
            ):
                with self.assertRaises(SystemExit):
                    telegram_gate.run_gate1_telegram("tok", "123", 1)
                self.assertTrue(any("Body text" in str(c) for c in mock_send.call_args_list))

            with (
                patch.object(telegram_gate, "SCRIPT_FILE", script_path),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text"),
                patch("telegram_gate.subprocess.run") as mock_sub,
                patch("telegram_gate.poll_reply", side_effect=[("regen", 1), ("q", 2)]),
            ):
                with self.assertRaises(SystemExit):
                    telegram_gate.run_gate2_telegram("tok", "123", 1)
                mock_sub.assert_called_once()

    def test_gate2_broll_override_valid_and_invalid_story(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "script.md"
            script_path.write_text("## [0:05 - 0:24] Story 1: T\n*Source: NPR*\n\nBody.\n\n---\n", encoding="utf-8")
            with (
                patch.object(telegram_gate, "SCRIPT_FILE", script_path),
                patch("telegram_gate.disable_webhook_for_polling", return_value=0),
                patch("telegram_gate.send_text") as mock_send,
                patch(
                    "telegram_gate.refresh_story_broll",
                    side_effect=[
                        (["old forest", "tree canopy", "peat bog"], ["https://1.jpg", "https://2.jpg", "https://3.jpg"]),
                        ValueError("Story 9 not found"),
                    ],
                ) as mock_ref,
                patch(
                    "telegram_gate.poll_reply",
                    side_effect=[
                        ("broll 1: old forest, tree canopy, peat bog", 1),
                        ("broll 9: invalid story", 2),
                        ("ok", 3),
                    ],
                ),
            ):
                telegram_gate.run_gate2_telegram("tok", "123", 1)
                self.assertEqual(mock_ref.call_count, 2)
                sent_msgs = [c.args[2] for c in mock_send.call_args_list]
                self.assertTrue(any("Updated Story 1 B-Roll (3 distinct visual(s)): old forest · tree canopy · peat bog" in m for m in sent_msgs))
                self.assertTrue(any("Could not update Story 9 B-Roll" in m for m in sent_msgs))


if __name__ == "__main__":
    unittest.main()
