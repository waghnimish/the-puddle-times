import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import publish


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


if __name__ == "__main__":
    unittest.main()
