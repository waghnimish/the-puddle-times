import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import generate_audio
import research_script
import scorer
import scraper
import telegram_gate


class TestPhase1EditorialArchitecture(unittest.TestCase):
    def test_canonical_url_unwraps_google_news_and_cleans_publisher(self):
        wrapper = "https://news.google.com/rss/articles/CBMiTestWrapper?oc=5"
        html_canonical = (
            '<html><head>'
            '<link rel="canonical" href="https://www.reuters.com/world/climate-flood-2026/?utm_source=gn&amp;fbclid=9" />'
            '<meta property="og:url" content="https://www.reuters.com/world/og-fallback/" />'
            '</head></html>'
        )
        self.assertTrue(scraper.is_wrapper_url(wrapper))
        self.assertEqual(
            scraper.extract_canonical_url(html_canonical, wrapper),
            "https://www.reuters.com/world/climate-flood-2026",
        )

        html_og_only = (
            '<html><head>'
            '<meta content="https://www.theguardian.com/environment/2026/dec/24/river" property="og:url" />'
            '</head></html>'
        )
        self.assertEqual(
            scraper.extract_canonical_url(html_og_only, wrapper),
            "https://www.theguardian.com/environment/2026/dec/24/river",
        )
        self.assertEqual(
            scraper.clean_publisher_name("Google News", "https://www.reuters.com/world/x"),
            "reuters.com",
        )
        self.assertEqual(
            scraper.clean_publisher_name("Mongabay", "https://news.mongabay.com/story"),
            "Mongabay",
        )

    def test_timestamp_extraction_priority_and_freshness_gate(self):
        now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
        html_all = (
            '<html><head>'
            '<meta property="article:published_time" content="2026-12-23T08:30:00Z" />'
            '<meta property="og:updated_time" content="2026-12-24T10:00:00Z" />'
            '<script type="application/ld+json">{"datePublished":"2025-01-01T00:00:00Z"}</script>'
            '</head><body><time datetime="2024-06-01T00:00:00Z">Old</time></body></html>'
        )
        dt = scraper.extract_published_datetime(html_all)
        self.assertEqual(dt, datetime(2026, 12, 23, 8, 30, tzinfo=timezone.utc))

        html_jsonld = (
            '<script type="application/ld+json">{"@graph":[{"dateCreated":"2023-05-10T00:00:00Z",'
            '"datePublished":"2026-12-22T15:00:00+00:00"}]}</script>'
        )
        self.assertEqual(
            scraper.extract_published_datetime(html_jsonld),
            datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc),
        )

        self.assertFalse(scraper.is_article_fresh(None, now_utc=now))
        self.assertFalse(scraper.is_article_fresh(datetime(2023, 5, 10, tzinfo=timezone.utc), now_utc=now))
        self.assertFalse(scraper.is_article_fresh(now + timedelta(hours=5), now_utc=now))
        self.assertTrue(scraper.is_article_fresh(now - timedelta(hours=48), now_utc=now, max_age_hours=72.0))

    def test_hydrate_stub_rejects_stale_wrapped_article_and_persists_provenance(self):
        now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
        long_body = "Climate flooding displaced thousands of coastal residents across western Ecuador this week. " * 4
        stale_stub = {
            "title": "Old Archive Climate Study",
            "url": "https://news.google.com/rss/articles/stale",
            "summary": "Summary text",
            "rss_images": [],
            "published_at": now.isoformat(),  # fake fresh RSS pubDate
            "source_name": "Google News",
            "beat": "climate",
            "is_discovery": True,
        }
        fresh_stub = dict(stale_stub, title="Fresh Flood Event", url="https://news.google.com/rss/articles/fresh")

        with patch(
            "scraper.fetch_article_data",
            return_value=("https://example.org/2023-archive", long_body, [], datetime(2023, 4, 1, tzinfo=timezone.utc)),
        ):
            self.assertIsNone(scraper._hydrate_stub(stale_stub, {}, now_utc=now, max_age_hours=72.0))

        fresh_dt = now - timedelta(hours=6)
        with patch(
            "scraper.fetch_article_data",
            return_value=("https://www.reuters.com/world/flood-ecuador", long_body, [], fresh_dt),
        ):
            hydrated = scraper._hydrate_stub(fresh_stub, {}, now_utc=now, max_age_hours=72.0)
        self.assertIsNotNone(hydrated)
        self.assertEqual(hydrated["canonical_url"], "https://www.reuters.com/world/flood-ecuador")
        self.assertEqual(hydrated["published_at_utc"], "2026-12-24")
        self.assertEqual(hydrated["source_name"], "reuters.com")

    def test_mmr_demotes_duplicate_topic_duplicate_outlet_and_recent_history(self):
        candidates = [
            {
                "url": "https://reuters.com/1",
                "title": "Severe Cyclone Flooding Hits Bay of Bengal Coast",
                "lead_summary": "Storm surges flooded villages and displaced families in coastal Odisha.",
                "source_name": "Reuters",
                "pillar": "p1_frontline",
                "scale_mode": "acute_mass_toll",
                "score": 90,
                "score_breakdown": {"core_merit": 50.0, "eco_grounding": 0.6},
            },
            {
                "url": "https://reuters.com/2",
                "title": "Cyclone Flooding Evacuations Expand Along Bay of Bengal",
                "lead_summary": "Storm surges flooded more coastal Odisha villages and displaced residents.",
                "source_name": "Reuters",
                "pillar": "p1_frontline",
                "scale_mode": "acute_mass_toll",
                "score": 88,
                "score_breakdown": {"core_merit": 48.0, "eco_grounding": 0.6},
            },
            {
                "url": "https://guardian.com/3",
                "title": "Supreme Court Orders Fossil Fuel Emissions Disclosure",
                "lead_summary": "Landmark tribunal ruling forces oil companies to publish verified methane data.",
                "source_name": "The Guardian",
                "pillar": "p3_accountability",
                "scale_mode": "structural_precedent",
                "score": 80,
                "score_breakdown": {"core_merit": 44.0, "eco_grounding": 0.55},
            },
            {
                "url": "https://weak.com/4",
                "title": "Local Coral Reef Restoration Nursery Opens",
                "lead_summary": "Small coral reef conservation project adds new fragments.",
                "source_name": "LocalBlog",
                "pillar": "p2_earth_science",
                "scale_mode": "planetary_ripple",
                "score": 30,
                "score_breakdown": {"core_merit": 20.0, "eco_grounding": 0.4},
            },
        ]
        # Duplicate cyclone + same outlet (88) must be demoted behind distinct court ruling (80)
        slate = scorer.select_top_slate(candidates, top_n=3, max_per_outlet=2, recent_history=[])
        urls = [a["url"] for a in slate]
        self.assertEqual(urls[0], "https://reuters.com/1")
        self.assertEqual(urls[1], "https://guardian.com/3")

        # Soft desk bonus must NOT let a weak 30-pt story override a much higher 88-pt story
        self.assertEqual(urls[2], "https://reuters.com/2")

        # Recent 7-day history penalty demotes cross-day repeat of cyclone story
        history = [{"title": "Cyclone Flooding Hits Bay of Bengal Coast Odisha", "lead_summary": "Storm surges flooded coastal villages"}]
        slate_with_hist = scorer.select_top_slate(candidates, top_n=3, max_per_outlet=2, recent_history=history)
        self.assertEqual(slate_with_hist[0]["url"], "https://guardian.com/3")

    def test_load_recent_history_filters_by_days_and_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.json"
            self.assertEqual(scorer.load_recent_history(feedback_path=missing), [])

            fb = Path(tmpdir) / "feedback.json"
            now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
            fb.write_text(json.dumps({
                "feedback": [
                    {"title": "Recent Approved", "decision": "y", "reviewed_at": (now - timedelta(days=2)).isoformat()},
                    {"title": "Old Approved", "decision": "y", "reviewed_at": (now - timedelta(days=12)).isoformat()},
                    {"title": "Rejected Item", "decision": "x", "reviewed_at": (now - timedelta(days=1)).isoformat()},
                ],
                "approved_sessions": [],
            }), encoding="utf-8")
            hist = scorer.load_recent_history(days=7, feedback_path=fb, now_utc=now)
            self.assertEqual([h["title"] for h in hist], ["Recent Approved"])

    def test_lead_story_immediacy_ordering_respects_custom_permutation(self):
        abstract_story = {
            "title": "Researchers publishing in Nature model global soil carbon loops",
            "lead_summary": "A new modeling study estimates soil carbon fluxes using satellite data.",
            "editorial_desk": "earth_science",
            "gate1_index": 1,
        }
        event_story = {
            "title": "Supreme Court blocks coastal oil drilling permit after flood ruling",
            "lead_summary": "Judges ruled against the permit after severe flooding displaced residents.",
            "editorial_desk": "accountability_agency",
            "scale_mode": "structural_precedent",
            "gate1_index": 2,
        }
        ecosystem_story = {
            "title": "Coral bleaching spreads across reef sanctuaries",
            "lead_summary": "Marine parks report rising reef stress.",
            "editorial_desk": "ecosystems",
            "gate1_index": 3,
        }

        # Default ascending picks -> concrete event promoted to Story 1
        auto_ordered = research_script.order_stories_for_lead_immediacy(
            [abstract_story, event_story, ecosystem_story]
        )
        self.assertEqual(auto_ordered[0]["title"], event_story["title"])

        # Explicit custom non-ascending permutation -> preserved verbatim
        custom = [
            dict(ecosystem_story, gate1_index=4),
            dict(abstract_story, gate1_index=1),
            dict(event_story, gate1_index=2),
        ]
        preserved = research_script.order_stories_for_lead_immediacy(custom)
        self.assertEqual([s["gate1_index"] for s in preserved], [4, 1, 2])

    def test_stage2_schema_order_quote_overlap_gate2_preview_and_tts_exclusion(self):
        # 1. Schema ordering: source_quote immediately precedes narration
        story_schema = research_script.SCRIPT_RESPONSE_SCHEMA.properties["stories"].items
        order = list(story_schema.property_ordering)
        self.assertEqual(order.index("source_quote") + 1, order.index("narration"))

        # 2. Temporal provenance in prompt
        prompt = research_script.build_research_prompt(
            [{"title": "Grid Study", "source_name": "Carbon Brief", "published_at_utc": "2026-12-23", "url": "https://cb.org/g", "content": "Text"}],
            [],
            run_date_utc="2026-12-24",
        )
        self.assertIn("TODAY'S RUN DATE (UTC): 2026-12-24", prompt)
        self.assertIn("Published (UTC): 2026-12-23", prompt)

        # 3. Non-blocking source_quote overlap check
        ok, ratio = research_script.check_source_quote_overlap(
            "Floods displaced 14,000 residents across western Ecuador.",
            "Heavy rain struck overnight. Floods displaced 14,000 residents across western Ecuador, officials said.",
        )
        self.assertTrue(ok)
        self.assertEqual(ratio, 1.0)
        bad_ok, bad_ratio = research_script.check_source_quote_overlap(
            "Billions of flying turtles vanished instantly yesterday.",
            "Heavy rain struck overnight across western Ecuador.",
        )
        self.assertFalse(bad_ok)
        self.assertLess(bad_ratio, 0.7)

        # 4. Gate 2 preview renders source_quote blockquote and patch preserves it
        raw_md = (
            "## [0:05 - 0:24] Story 1: Floods Hit Ecuador\n"
            "*Source: reuters.com  |  Visuals: 3  |  B-Roll: flood street · river bank · shelter tent*\n\n"
            "Heavy rains hit western Ecuador.\n\n---\n"
        )
        meta = {"stories": [{"index": 1, "source_quote": "Floods displaced 14,000 residents across western Ecuador."}]}
        preview = telegram_gate.format_gate2_preview(raw_md, meta=meta)
        self.assertIn('> 📄 "Floods displaced 14,000 residents across western Ecuador."', preview)

        md_with_quote = (
            "## [0:05 - 0:24] Story 1: Floods Hit Ecuador\n"
            "*Source: reuters.com  |  Visuals: 3  |  B-Roll: flood street · river bank · shelter tent*\n"
            '> 📄 "Floods displaced 14,000 residents across western Ecuador."\n\n'
            "Heavy rains hit western Ecuador.\n\n---\n"
        )
        patched, ok_patch = telegram_gate.patch_script_story(md_with_quote, 1, "Updated narration line.")
        self.assertTrue(ok_patch)
        self.assertIn('> 📄 "Floods displaced 14,000 residents across western Ecuador."', patched)
        self.assertIn("Updated narration line.", patched)

        # 5. TTS parser strictly excludes source_quote blockquote
        with tempfile.TemporaryDirectory() as tmpdir:
            sp = Path(tmpdir) / "script.md"
            sp.write_text(md_with_quote, encoding="utf-8")
            parsed = generate_audio.parse_script_stories(sp)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["vo_text"], "Heavy rains hit western Ecuador.")
        self.assertNotIn("14,000", parsed[0]["vo_text"])


if __name__ == "__main__":
    unittest.main()
