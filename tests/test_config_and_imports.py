import importlib
from pathlib import Path
import unittest

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

MODULES = [
    "scraper",
    "deduplicator",
    "scorer",
    "gate1",
    "ingest",
    "research_script",
    "generate_audio",
    "design_system",
    "build_video",
    "r2_sync",
    "publish",
    "telegram_gate",
]


class TestConfigAndImports(unittest.TestCase):
    def test_feeds_yaml_valid(self):
        feeds_path = REPO_ROOT / "feeds.yaml"
        self.assertTrue(feeds_path.exists(), "feeds.yaml must exist")
        data = yaml.safe_load(feeds_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        feeds = (data.get("anchor_feeds") or []) + (data.get("discovery_feeds") or [])
        self.assertIsInstance(data.get("anchor_feeds"), list)
        self.assertGreater(len(feeds), 0, "feeds.yaml must contain at least one feed")

        seen_urls = set()
        for entry in feeds:
            self.assertIn("name", entry)
            self.assertIn("url", entry)
            self.assertTrue(entry["name"].strip())
            self.assertTrue(entry["url"].startswith(("http://", "https://")))
            self.assertNotIn(entry["url"], seen_urls, f"Duplicate feed URL: {entry['url']}")
            seen_urls.add(entry["url"])

    def test_core_modules_import(self):
        for mod_name in MODULES:
            with self.subTest(module=mod_name):
                mod = importlib.import_module(mod_name)
                self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
