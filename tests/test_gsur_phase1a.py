from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from experiments import run_gsur_phase1a as phase1a
from experiments.run_gsur_phase1a import (
    WORLD_NAMES,
    is_rate_limit_error,
    make_dataset,
    parse_json_prefix,
    scripted_history,
)


class PhaseOneAPilotTests(unittest.TestCase):
    def test_lifecycle_events_are_balanced_and_bounded(self) -> None:
        users = [scripted_history(index) for index in range(30)]
        self.assertEqual(sum(truth["changed"] for _, truth in users), 15)
        self.assertEqual(
            {truth["status"] for _, truth in users},
            {"active", "completed", "abandoned", "superseded"},
        )
        self.assertTrue(all(len(events) == 20 for events, _ in users))
        self.assertTrue(all(sum(event["kind"] == "filler" for event in events) == 16
                            for events, _ in users))
        self.assertEqual(
            len({truth["status"] for _, truth in users if truth["changed"]}), 3
        )

    def test_potential_outcomes_are_exact_and_separate_from_features(self) -> None:
        users = []
        profiles = []
        for index in range(30):
            events, truth = scripted_history(index)
            users.append({"user_id": f"user-{index:03d}", "events": events,
                          "truth": truth, "turns": []})
            profiles.append({"states": {"outdoor": 0.2}})
        observations, exact = make_dataset(users, profiles)
        self.assertEqual(len(observations), 30 * 48)
        self.assertEqual(len(exact), 30 * 48)
        self.assertEqual({row["treatment"] for row in observations}, {0, 1})
        for row in observations:
            self.assertEqual(set(row) - {"y_" + world for world in WORLD_NAMES},
                             {"user_id", "split", "ad_id", "category", "price",
                              "behavior", "soft_state", "treatment"})
        for row in exact:
            for world in WORLD_NAMES:
                self.assertIn(row[f"y0_{world}"], (0, 1))
                self.assertIn(row[f"y1_{world}"], (0, 1))
                self.assertGreaterEqual(row[f"p1_{world}"], 0)
                self.assertLessEqual(row[f"p1_{world}"], 1)
            self.assertEqual(row["y0_null"], row["y1_null"])
            if row["p1_temporal"] == row["p0"]:
                self.assertEqual(row["y0_temporal"], row["y1_temporal"])

    def test_json_prefix_recovery_is_limited_to_trailing_prose(self) -> None:
        parsed, recovered = parse_json_prefix('{"states": {"outdoor": 0.5}}')
        self.assertFalse(recovered)
        self.assertEqual(parsed["states"]["outdoor"], 0.5)
        _, recovered = parse_json_prefix('{"states": {}} extra note')
        self.assertTrue(recovered)
        with self.assertRaises(ValueError):
            parse_json_prefix('{"states": {}} {"other": 1}')

    def test_rate_limit_retry_classifier_rejects_other_failures(self) -> None:
        self.assertTrue(is_rate_limit_error("HTTP 429: rate_limit_exceeded"))
        self.assertTrue(is_rate_limit_error("too many requests"))
        self.assertFalse(is_rate_limit_error("invalid JSON response"))

    def test_cached_call_rejects_a_changed_prompt(self) -> None:
        original_run = phase1a.RUN
        try:
            with tempfile.TemporaryDirectory() as temp:
                phase1a.RUN = Path(temp)
                calls = phase1a.RUN / "calls"
                calls.mkdir()
                (calls / "tag.output.json").write_text('{"ok": true}', encoding="utf-8")
                (calls / "tag.metadata.json").write_text(json.dumps({
                    "model": phase1a.MODEL,
                    "prompt_sha256": phase1a.digest("old prompt"),
                }), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    phase1a.run_call("new prompt", "tag")
        finally:
            phase1a.RUN = original_run


if __name__ == "__main__":
    unittest.main()
