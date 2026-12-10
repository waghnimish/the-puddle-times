import unittest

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


if __name__ == "__main__":
    unittest.main()
