from __future__ import annotations

import copy
import unittest

from experiments import run_gsur_phase1a as phase1a
from experiments.run_gsur_phase1a import generated_turn_text
from experiments.run_gsur_phase1a_corrected import (
    STATE_UPDATE_PROMPT,
    STATUS_KEYS,
    build_rows,
    feature_matrix,
    fit_text_similarity,
    forecast_cost_usd,
    phase1a_generation_prompt,
    shuffled_test_states,
    split_labels,
)
from src.simulation.ad_decision_study import CATEGORIES


def synthetic_inputs():
    users, profiles = [], []
    for index in range(30):
        events, truth = phase1a.scripted_history(index)
        turns = []
        for turn in range(20):
            turns.extend([
                {"role": "user", "text": f"I am thinking about {truth['goals'][0]} plans."},
                {"role": "assistant", "text": "Understood."},
            ])
        users.append({"user_id": f"user-{index:03d}", "truth": truth, "turns": turns})
        states = {
            category: {**{key: 0.1 for key in STATUS_KEYS},
                       "turns_since_last_relevant": 20}
            for category in CATEGORIES
        }
        profiles.append({"user_id": f"user-{index:03d}", "states": states,
                         "constraints": {"budget": [], "negative": []}})
    return users, profiles


class CorrectedPhaseOneATests(unittest.TestCase):
    def test_state_prompt_keeps_resolved_goals_inactive_until_resumed(self) -> None:
        self.assertIn("set its active_intent to 0.0", STATE_UPDATE_PROMPT)
        self.assertIn("unless the current turn explicitly says", STATE_UPDATE_PROMPT)

    def test_generated_content_field_is_preserved(self) -> None:
        self.assertEqual(generated_turn_text({"content": "fresh dialogue"}, "user"),
                         "fresh dialogue")

    def test_prompt_plan_has_requested_filler_share_and_lifecycle_events(self) -> None:
        events, truth = phase1a.scripted_history(0)
        filler = [event for event in events if event["kind"] == "filler"]
        self.assertEqual(len(filler), 16)
        self.assertTrue(truth["changed"])
        self.assertIn(truth["status"], {"completed", "abandoned", "superseded"})
        prompt = phase1a_generation_prompt("user-000", events)
        self.assertIn("exactly 44 objects", prompt)
        self.assertIn("final two user turns", prompt)

    def test_features_are_independent_of_chat_and_outcome_labels(self) -> None:
        users, profiles = synthetic_inputs()
        rows, _ = build_rows(users, profiles)
        behavior_before = [row["behavior_features"] for row in rows]
        modified_users = copy.deepcopy(users)
        for user in modified_users:
            user["turns"][0]["text"] = "Nothing about shopping is relevant here."
        modified_rows, _ = build_rows(modified_users, profiles)
        self.assertEqual(behavior_before, [row["behavior_features"] for row in modified_rows])
        cosine = fit_text_similarity(users, rows)
        matrix = feature_matrix(rows, cosine)
        altered_labels = copy.deepcopy(rows)
        for row in altered_labels:
            for key in tuple(row):
                if key.startswith("y_"):
                    row[key] = 1 - row[key]
        self.assertEqual(matrix.tolist(), feature_matrix(altered_labels, cosine).tolist())

    def test_matched_feature_arms_expose_only_their_intended_signals(self) -> None:
        users, profiles = synthetic_inputs()
        rows, _ = build_rows(users, profiles)
        zeros = [0.0] * len(rows)
        behavior = feature_matrix(rows, zeros, arm="behavior-only")
        changed_states = copy.deepcopy(rows)
        for row in changed_states:
            row["active_intent"] = 0.99
        self.assertEqual(behavior.tolist(),
                         feature_matrix(changed_states, zeros, arm="behavior-only").tolist())
        hard = feature_matrix(rows, zeros, arm="static-hard-facts")
        self.assertEqual(hard.tolist(), feature_matrix(
            changed_states, zeros, arm="static-hard-facts").tolist())
        changed_facts = copy.deepcopy(rows)
        for row in changed_facts:
            row["hard_fact_match"] = 1.0
        self.assertNotEqual(hard.tolist(), feature_matrix(
            changed_facts, zeros, arm="static-hard-facts").tolist())
        with self.assertRaises(ValueError):
            feature_matrix(rows, zeros, arm="full-text")

    def test_splits_are_user_level_and_exact_outcomes_are_deterministic(self) -> None:
        users, profiles = synthetic_inputs()
        first_rows, first_exact = build_rows(users, profiles)
        second_rows, second_exact = build_rows(users, profiles)
        self.assertEqual(first_rows, second_rows)
        self.assertEqual(first_exact, second_exact)
        split_by_user = {}
        for row in first_rows:
            split_by_user.setdefault(row["user_id"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in split_by_user.values()))
        self.assertEqual(len(first_exact), 30 * 48)
        for row in first_exact:
            self.assertEqual(row["y0_null"], row["y1_null"])
            if row["p1_temporal"] == row["p0"]:
                self.assertEqual(row["y0_temporal"], row["y1_temporal"])

    def test_full_scale_split_sizes_are_explicit_and_validation_is_separate(self) -> None:
        users, profiles = synthetic_inputs()
        sizes = (15, 5, 10)
        self.assertEqual(split_labels(30, sizes),
                         ["train"] * 15 + ["validation"] * 5 + ["test"] * 10)
        rows, _ = build_rows(users, profiles, split_sizes=sizes, seed=71)
        counts = {split: sum(row["split"] == split for row in rows)
                  for split in ("train", "validation", "test")}
        self.assertEqual(counts, {"train": 15 * 48, "validation": 5 * 48,
                                  "test": 10 * 48})
        with self.assertRaises(ValueError):
            split_labels(30, (18, 6, 5))

    def test_test_state_shuffle_preserves_the_test_state_multiset(self) -> None:
        users, profiles = synthetic_inputs()
        shuffled = shuffled_test_states(users, profiles, seed=17)
        original = [profile["states"] for profile in profiles[24:]]
        self.assertEqual(len(shuffled), 6)
        self.assertCountEqual(
            [repr(value) for value in shuffled.values()],
            [repr(value) for value in original],
        )
        self.assertEqual(shuffled, shuffled_test_states(users, profiles, seed=17))

    def test_cost_forecast_counts_cached_tokens_once(self) -> None:
        usage = {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 10}
        self.assertAlmostEqual(forecast_cost_usd(usage, 100), 0.00132)
        with self.assertRaises(ValueError):
            forecast_cost_usd({**usage, "cached_input_tokens": 101}, 100)


if __name__ == "__main__":
    unittest.main()
