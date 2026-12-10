import unittest

from scorer import PILLAR_ANCHORS, select_top_slate
from scraper import canonicalize_url, clean_html_text


class TestStage1Pipeline(unittest.TestCase):
    def test_canonicalize_url_strips_tracking_params(self):
        raw = "https://Example.com/news/story-1/?utm_source=x&utm_medium=social&fbclid=123&id=42#top"
        cleaned = canonicalize_url(raw)
        self.assertEqual(cleaned, "https://example.com/news/story-1?id=42")

    def test_canonicalize_url_empty(self):
        self.assertEqual(canonicalize_url(""), "")

    def test_clean_html_text(self):
        self.assertEqual(
            clean_html_text("<p>Arctic &amp; <b>Antarctic</b> ice</p>"),
            "Arctic & Antarctic ice",
        )

    def test_select_top_slate_enforces_outlet_cap_and_core_merit_floor(self):
        pillars = list(PILLAR_ANCHORS.keys())
        articles = [
            # 3 high-scoring articles from the same outlet -> max 2 should be picked
            {
                "url": "https://a.com/1",
                "source_name": "OutletA",
                "pillar": pillars[0],
                "score": 90,
                "score_breakdown": {"core_merit": 50.0},
            },
            {
                "url": "https://a.com/2",
                "source_name": "OutletA",
                "pillar": pillars[1],
                "score": 88,
                "score_breakdown": {"core_merit": 48.0},
            },
            {
                "url": "https://a.com/3",
                "source_name": "OutletA",
                "pillar": pillars[2],
                "score": 85,
                "score_breakdown": {"core_merit": 45.0},
            },
            # Low core_merit should be excluded even if score is high
            {
                "url": "https://b.com/low",
                "source_name": "OutletB",
                "pillar": pillars[3],
                "score": 60,
                "score_breakdown": {"core_merit": 10.0},
            },
            {
                "url": "https://b.com/valid",
                "source_name": "OutletB",
                "pillar": pillars[3],
                "score": 70,
                "score_breakdown": {"core_merit": 35.0},
            },
        ]

        slate = select_top_slate(articles, top_n=10, min_pillar_floor=38, max_per_outlet=2)
        urls = [a["url"] for a in slate]
        self.assertIn("https://a.com/1", urls)
        self.assertIn("https://a.com/2", urls)
        self.assertNotIn("https://a.com/3", urls)
        self.assertNotIn("https://b.com/low", urls)
        self.assertIn("https://b.com/valid", urls)


if __name__ == "__main__":
    unittest.main()
