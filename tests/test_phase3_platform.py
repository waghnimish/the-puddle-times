import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_video
import publish
import research_script
import telegram_gate


class TestPhase3PlatformPolishes(unittest.TestCase):
    def test_episode_title_in_stage2_schema_and_formatting_rules(self):
        schema_props = research_script.SCRIPT_RESPONSE_SCHEMA.properties
        self.assertIn("episode_title", schema_props)
        self.assertIn("episode_title", list(research_script.SCRIPT_RESPONSE_SCHEMA.required))

        # Exact format: Headline | DD Mon (no brand prefix, no #Shorts)
        meta = {
            "episode_title": "Great Barrier Reef Faces Severe Bleaching Risk",
            "stories": [{"headline": "Fallback Headline"}],
        }
        title = publish.format_youtube_title(meta, date_str="22 Dec")
        self.assertEqual(title, "Great Barrier Reef Faces Severe Bleaching Risk | 22 Dec")
        self.assertNotIn("#Shorts", title)
        self.assertNotIn("The Puddle Times", title)
        self.assertLessEqual(len(title), 70)

        # Fallback to Story 1 headline when episode_title is missing
        legacy_meta = {"stories": [{"headline": "Court Blocks Coastal Oil Drilling"}]}
        self.assertEqual(
            publish.format_youtube_title(legacy_meta, date_str="24 Dec"),
            "Court Blocks Coastal Oil Drilling | 24 Dec",
        )

        # Word-boundary truncation keeps total <= 70 chars
        long_meta = {
            "episode_title": (
                "Global Climate Tribunal Issues Sweeping Enforcement Mandate Requiring "
                "Immediate Methane Monitoring Across Every Offshore Platform"
            ),
            "stories": [],
        }
        long_title = publish.format_youtube_title(long_meta, date_str="25 Dec")
        self.assertLessEqual(len(long_title), 70)
        self.assertTrue(long_title.endswith(" | 25 Dec"))

    def test_intro_duration_default_and_chapter_timestamp_propagation(self):
        self.assertAlmostEqual(build_video.INTRO_DURATION_SEC, 1.8, places=2)
        stories = [
            {"headline": "Story One"},
            {"headline": "Story Two"},
            {"headline": "Story Three"},
        ]
        # Default 1.8s intro + measured [18.0, 20.0, 17.0] stories (already include pause) + 0.56s switchover
        chapters = publish.build_chapter_lines(
            stories,
            intro_duration_sec=1.8,
            story_durations_sec=[18.0, 20.0, 17.0],
            switchover_duration_sec=0.56,
            boundary_pause_ms=400,
        )
        self.assertEqual(chapters[0], "0:00 Intro")
        self.assertEqual(chapters[1], "0:02 Story One")
        # 1.8 + 18.0 + 0.56 = 20.36 -> 0:20 (no double-counted 400ms pause)
        self.assertEqual(chapters[2], "0:20 Story Two")
        # 20.36 + 20.0 + 0.56 = 40.92 -> 0:41
        self.assertEqual(chapters[3], "0:41 Story Three")

        # Env override propagation into _load_render_timing when render_meta.json is absent
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_rm = Path(tmpdir) / "missing_render_meta.json"
            with patch.dict("os.environ", {"INTRO_DURATION_SEC": "1.5"}):
                intro_sec, _, _ = publish._load_render_timing(missing_rm)
            self.assertAlmostEqual(intro_sec, 1.5, places=2)

    def test_structured_description_chapters_canonical_urls_and_bottom_hashtags(self):
        sample_meta = {
            "episode_title": "Andean Landslides Block Major Coastal Highway",
            "stories": [
                {
                    "index": 1,
                    "headline": "Andean Landslides Block Major Coastal Highway",
                    "source_name": "Google News",
                    "canonical_url": "https://www.reuters.com/world/ecuador-landslide?utm_source=x",
                    "url": "https://news.google.com/rss/articles/CBMiWrapper",
                },
                {
                    "index": 2,
                    "headline": "Court Orders Methane Monitoring Upgrade",
                    "source_name": "The Guardian",
                    "url": "https://news.google.com/rss/articles/CBMiStillWrapped",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "script_meta.json"
            video_path = tmp / "daily_digest.mp4"
            rm_path = tmp / "render_meta.json"
            meta_path.write_text(json.dumps(sample_meta), encoding="utf-8")
            video_path.write_bytes(b"mp4")
            rm_path.write_text(
                json.dumps({
                    "intro_duration_sec": 1.8,
                    "switchover_duration_sec": 0.56,
                    "story_durations_sec": [19.0, 18.0],
                }),
                encoding="utf-8",
            )
            with patch("publish.probe_video_duration", return_value=41.0):
                info = publish.build_metadata(meta_path=meta_path, video_path=video_path, render_meta_path=rm_path)

        desc = info["description"]
        self.assertIn("0:00 Intro", desc)
        self.assertIn("0:02 Andean Landslides Block Major Coastal Highway", desc)
        self.assertIn("reuters.com — https://www.reuters.com/world/ecuador-landslide", desc)
        self.assertNotIn("news.google.com", desc)
        self.assertNotIn("utm_source", desc)
        last_line = desc.splitlines()[-1]
        self.assertTrue(last_line.startswith("#ClimateNews"))
        self.assertLessEqual(len(last_line.split()), 5)

    def test_gate2_telegram_preview_displays_hook_first_title(self):
        md = (
            "## [0:05 - 0:24] Story 1: Floods Hit Ecuador\n"
            "*Source: reuters.com  |  Visuals: 3*\n"
            '> 📄 "Floods displaced 14,000 residents."\n\n'
            "Heavy rain hit Ecuador.\n\n---\n"
        )
        meta = {
            "episode_title": "Floods Displace 14,000 Across Western Ecuador",
            "stories": [{"index": 1, "headline": "Floods Hit Ecuador"}],
        }
        with patch("publish.now_ist") as mock_now:
            mock_now.return_value.strftime.return_value = "25 Dec"
            preview = telegram_gate.format_gate2_preview(md, meta=meta)
        self.assertIn("Title: Floods Displace 14,000 Across Western Ecuador | 25 Dec", preview)


if __name__ == "__main__":
    unittest.main()
