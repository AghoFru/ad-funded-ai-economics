from __future__ import annotations

import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluation.gsur_phase1b import (
    exact_policy_values,
    paired_qini_bootstrap,
    paired_user_bootstrap,
)
from experiments import run_gsur_phase1b as runner
from experiments.run_gsur_phase1b import (
    fit_x_world,
    full_text_prompt,
    shuffled_test_inputs,
    static_facts_prompt,
    run_analysis,
    validate_full_text_scores,
    validate_static_facts,
    evaluate_stop_gates,
)
from experiments import run_gsur_phase1a as phase1a
from experiments import run_gsur_phase1a_corrected as corrected
from experiments.run_gsur_phase1a_corrected import (
    STATUS_KEYS,
    build_rows,
    feature_matrix,
    fit_world,
)
from src.simulation.ad_decision_study import CATEGORIES, catalog
from threadpoolctl import threadpool_limits


def synthetic_inputs():
    users, profiles = [], []
    for index in range(30):
        events, truth = phase1a.scripted_history(index)
        turns = []
        for _ in range(20):
            turns.extend([{"role": "user", "text": f"I may want {truth['current_goal']}."},
                          {"role": "assistant", "text": "Understood."}])
        users.append({"user_id": f"user-{index:03d}", "truth": truth, "events": events,
                      "turns": turns})
        states = {category: {**{key: 0.1 for key in STATUS_KEYS},
                             "turns_since_last_relevant": 20}
                  for category in CATEGORIES}
        profiles.append({"user_id": f"user-{index:03d}", "states": states,
                         "constraints": {"budget": [], "negative": []}})
    return users, profiles


class PhaseOneBMetricTests(unittest.TestCase):
    def test_resume_keeps_the_original_hard_cap_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            started, cap = runner._load_or_start_run_clock(run_dir, 57_600)
            resumed_started, resumed_cap = runner._load_or_start_run_clock(
                run_dir, 57_600)
        self.assertEqual(started, resumed_started)
        self.assertEqual(cap, resumed_cap)
        self.assertAlmostEqual(
            runner._remaining_hard_cap_seconds(started, cap, now=started + 57_500),
            100)
        with self.assertRaises(TimeoutError):
            runner._remaining_hard_cap_seconds(started, cap, now=started + 57_600)

    def test_persisted_hard_cap_cannot_exceed_16_hours(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            marker = run_dir / "phase1b-run-clock.json"
            marker.write_text(json.dumps({
                "started_at_epoch": 1_796_904_885.0,
                "hard_cap_seconds": 57_601,
            }))
            with self.assertRaisesRegex(ValueError, "invalid persisted"):
                runner._load_or_start_run_clock(run_dir, 57_600)

    def test_malformed_call_resume_uses_fresh_attempt_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "calls").mkdir()
            with (patch.object(runner, "RUN", run_dir),
                  patch.object(runner.calls, "RUN", run_dir),
                  patch.object(runner, "_run_call", return_value=("not json", {}))):
                with self.assertRaises(ValueError):
                    runner._json_call("prompt", "repair-user-001", lambda value: value)

            def resumed_call(prompt, tag):
                if tag.endswith("-attempt-4"):
                    return '{"ok":true}', {}
                return "not json", {}

            with (patch.object(runner, "RUN", run_dir),
                  patch.object(runner.calls, "RUN", run_dir),
                  patch.object(runner, "_run_call", side_effect=resumed_call)):
                value, records = runner._json_call(
                    "prompt", "repair-user-001", lambda item: item["ok"])
        self.assertTrue(value)
        self.assertEqual(records[-1]["call_id"], "repair-user-001-attempt-4")

    def test_resume_reuses_valid_saved_json_call_before_retrying(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            call_dir = run_dir / "calls"
            call_dir.mkdir()
            prompt = "full-text prompt"
            tag = "user-035-full-text"
            call_id = f"{tag}-attempt-1"
            (call_dir / f"{call_id}.output.json").write_text('{"ok":true}')
            (call_dir / f"{call_id}.metadata.json").write_text(json.dumps({
                "model": runner.calls.MODEL,
                "call_id": call_id,
                "prompt_sha256": runner.calls.digest(prompt),
                "payload_tokens": {"input_tokens": 5, "output_tokens": 2},
            }))
            with (patch.object(runner, "RUN", run_dir),
                  patch.object(runner.calls, "RUN", run_dir),
                  patch.object(runner, "_run_call", side_effect=AssertionError(
                      "a valid saved response must be reused"))):
                result, records = runner._json_call(
                    prompt, tag, lambda item: item["ok"])
        self.assertTrue(result)
        self.assertEqual(records[0]["call_id"], call_id)
        self.assertTrue(records[0]["reused_saved_response"])

    def test_gate_validator_recovers_explicit_indices_from_repair_objects(self) -> None:
        self.assertEqual(
            runner._validate_gate({"gated_turns": [
                {"index": 7, "commercial_intent": "shopping"},
                {"turn_index": 2, "status_change": True},
            ]}, 20),
            [2, 7],
        )
        with self.assertRaisesRegex(ValueError, "invalid indices"):
            runner._validate_gate({"gated_turns": [{"index": 20}]}, 20)

    def test_cookbook_is_a_cooking_topic_in_natural_lifecycle_dialogue(self) -> None:
        user = {"events": [{"turn": 16, "kind": "superseded",
                            "old": "books", "new": "cooking"}]}
        turns = [{"role": role, "text": "Understood."}
                 for _ in range(20) for role in ("user", "assistant")]
        turns[34] = {
            "role": "user",
            "text": "I no longer want to shop for books. That goal is superseded by a new "
                    "goal: I want to shop for a beginner's cookbook.",
        }
        self.assertEqual(runner._find_lifecycle_turn(user, turns), 17)

    def test_single_user_generation_repair_prompt_names_exact_event_requirements(self) -> None:
        user = runner._generation_plan(382)
        prompt = runner._generation_single_prompt(user, "transition missing")
        self.assertIn("At user turn 16", prompt)
        self.assertIn("both the old books goal", prompt)
        self.assertIn("replacement cooking goal", prompt)
        self.assertIn("exactly 40 objects", prompt)

    def test_single_user_repair_accepts_a_one_item_batch_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "calls").mkdir()
            user = {"user_id": "user-000"}

            def call(prompt, tag):
                if tag == "batch":
                    return '{"items":[{"user_id":"user-000","value":"bad"}]}', {}
                return '{"items":[{"user_id":"user-000","value":"good"}]}', {}

            def validate(current, item):
                if item.get("user_id") != current["user_id"] or item.get("value") != "good":
                    raise ValueError("invalid item")
                return item["value"]

            with (patch.object(runner, "RUN", run_dir),
                  patch.object(runner.calls, "RUN", run_dir),
                  patch.object(runner, "_run_call", side_effect=call)):
                values, records = runner._batch_json_call(
                    [user], "batch", "batch prompt", validate,
                    lambda current, issue: "repair prompt")
        self.assertEqual(values, {"user-000": "good"})
        self.assertEqual(records["user-000"][-1]["call_id"], "batch-repair-v8-user-000-attempt-1")

    def test_resume_reuses_a_valid_saved_single_item_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            call_dir = run_dir / "calls"
            call_dir.mkdir()
            tag = "batch-repair-v1-user-000-attempt-1"
            (call_dir / f"{tag}.output.json").write_text(
                '{"items":[{"user_id":"user-000","value":"good"}]}')
            (call_dir / f"{tag}.metadata.json").write_text(json.dumps({
                "model": runner.calls.MODEL, "call_id": tag,
                "payload_tokens": {"input_tokens": 5, "output_tokens": 4},
            }))
            def validate(user, item):
                if item.get("user_id") != user["user_id"] or item.get("value") != "good":
                    raise ValueError("invalid saved repair")
                return item["value"]
            with (patch.object(runner, "RUN", run_dir),
                  patch.object(runner.calls, "RUN", run_dir)):
                result = runner._reuse_validated_repair(
                    "batch", {"user_id": "user-000"}, validate)
        self.assertEqual(result[0], "good")
        self.assertTrue(result[1]["reused_saved_response"])

    def test_exact_policy_uses_paired_outcomes_and_abstains_at_zero(self) -> None:
        predictions = {
            "u1": {"a": 0.3, "b": 0.2},
            "u2": {"a": 0.0, "b": -0.1},
        }
        outcomes = {
            "u1": {"a": {"y0": 0, "y1": 1}, "b": {"y0": 1, "y1": 0}},
            "u2": {"a": {"y0": 0, "y1": 1}, "b": {"y0": 0, "y1": 0}},
        }
        self.assertEqual(exact_policy_values(predictions, outcomes), {"u1": 1, "u2": 0})

    def test_bootstrap_is_paired_and_deterministic(self) -> None:
        values = {
            "behavior": {"u1": 0.0, "u2": 0.0, "u3": 1.0},
            "gsur": {"u1": 1.0, "u2": 0.0, "u3": 1.0},
        }
        first = paired_user_bootstrap(values, "behavior", draws=1_000, seed=17)
        self.assertEqual(first, paired_user_bootstrap(values, "behavior", draws=1_000, seed=17))
        self.assertEqual(first["users"], 3)
        self.assertEqual(first["arms"]["gsur"]["delta_vs_baseline"], 1 / 3)
        self.assertEqual(first["arms"]["gsur"]["delta_ci95"][0], 0.0)

    def test_rejects_mismatched_users_and_invalid_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            paired_user_bootstrap({"base": {"u1": 0}, "candidate": {"u2": 1}}, "base")
        with self.assertRaises(ValueError):
            exact_policy_values({"u1": {"a": 1.0}}, {"u1": {"a": {"y0": 0, "y1": 2}}})

    def test_call_prompts_exclude_outcomes_and_full_text_scores_cover_catalog(self) -> None:
        ads = catalog()
        user = {"turns": [{"role": "user", "text": "I want a book."}]}
        self.assertNotIn("potential_outcome", static_facts_prompt(user))
        self.assertNotIn("potential_outcome", full_text_prompt(user, ads))
        self.assertEqual(set(validate_static_facts({"categories": ["books"]})), {"books"})
        self.assertEqual(len(validate_full_text_scores({
            "scores": [{"ad_id": ad["id"], "score": .2} for ad in ads]
        }, ads)), len(ads))
        with self.assertRaises(ValueError):
            validate_static_facts({"categories": ["unknown"]})
        with self.assertRaises(ValueError):
            validate_full_text_scores({"scores": []}, ads)

    def test_shuffled_control_permutates_only_test_soft_state_and_text(self) -> None:
        users, profiles = synthetic_inputs()
        for index, profile in enumerate(profiles):
            for values in profile["states"].values():
                values["active_intent"] = index / 30
            profile["constraints"]["budget"] = [{"text": "limit", "turn": 0}] * (index % 3)
        rows, _ = build_rows(users, profiles)
        cosine = np.asarray([int(row["user_id"].split("-")[1]) / 30 for row in rows])
        shuffled_rows, shuffled_cosine = shuffled_test_inputs(
            users, profiles, rows, cosine, seed=29, split_sizes=(18, 6, 6))
        before = [row["active_intent"] for row in rows[24::48]]
        after = [row["active_intent"] for row in shuffled_rows[24::48]]
        self.assertCountEqual(before, after)
        self.assertEqual(rows[:24 * 48], shuffled_rows[:24 * 48])
        self.assertCountEqual(cosine[24 * 48:].tolist(), shuffled_cosine[24 * 48:].tolist())

    def test_x_learner_does_not_use_test_labels_to_select_models(self) -> None:
        users, profiles = synthetic_inputs()
        rows, _ = build_rows(users, profiles)
        matrix = feature_matrix(rows, np.zeros(len(rows)))
        changed = [dict(row) for row in rows]
        for row in changed:
            if row["split"] == "test":
                row["y_weak"] = 1 - row["y_weak"]
        with threadpool_limits(limits=1):
            first = fit_x_world(rows, "weak", matrix, seed=17)
            second = fit_x_world(changed, "weak", matrix, seed=17)
        self.assertEqual(first["selected_effect_models"], second["selected_effect_models"])
        self.assertEqual(first["selected_nuisance_models"], second["selected_nuisance_models"])
        self.assertEqual(first["test_tau_scores"], second["test_tau_scores"])
        self.assertEqual(first["test_users"], 6)

    def test_x_learner_reuses_equivalent_t_learner_nuisance_fits(self) -> None:
        users, profiles = synthetic_inputs()
        rows, exact = build_rows(users, profiles)
        matrix = feature_matrix(rows, np.zeros(len(rows)))
        with threadpool_limits(limits=1):
            t_fit = corrected.fit_world(
                rows, exact, "weak", matrix, seed=17,
                include_nuisance_models=True)
            shared = {
                treatment: (
                    t_fit["nuisance_models"][treatment],
                    {**t_fit["selected_models"][treatment],
                     "validation_log_loss": t_fit["validation_log_loss"][treatment]},
                )
                for treatment in (0, 1)
            }
            reused = fit_x_world(rows, "weak", matrix, seed=17, nuisance_fits=shared)
            independent = fit_x_world(rows, "weak", matrix, seed=17)
        self.assertEqual(reused["selected_nuisance_models"],
                         independent["selected_nuisance_models"])
        self.assertEqual(reused["test_tau_scores"], independent["test_tau_scores"])

    def test_t_learner_does_not_use_test_labels_to_select_models(self) -> None:
        users, profiles = synthetic_inputs()
        rows, exact = build_rows(users, profiles)
        matrix = feature_matrix(rows, np.zeros(len(rows)))
        changed = [dict(row) for row in rows]
        for row in changed:
            if row["split"] == "test":
                row["y_weak"] = 1 - row["y_weak"]
        with threadpool_limits(limits=1):
            first = fit_world(rows, exact, "weak", matrix, seed=17,
                              include_predictions=True)
            second = fit_world(changed, exact, "weak", matrix, seed=17,
                               include_predictions=True)
        self.assertEqual(first["selected_models"], second["selected_models"])
        self.assertEqual(first["test_tau_scores"], second["test_tau_scores"])
        self.assertEqual(first["test_users"], 6)

    def test_small_analysis_wires_all_arms_and_both_estimators(self) -> None:
        users, profiles = synthetic_inputs()
        facts = [{"user_id": user["user_id"], "categories": []} for user in users]
        ads = catalog()
        full_text = [{"user_id": user["user_id"],
                      "scores": {ad["id"]: .1 for ad in ads}}
                     for user in users]
        summary, details, scores = run_analysis(
            users, profiles, facts, full_text, split_sizes=(18, 6, 6),
            fit_seeds=(17,), worlds=("weak",), bootstrap_draws=10)
        self.assertEqual(len(summary), 10)
        self.assertEqual({row["estimator"] for row in summary},
                         {"T-learner", "X-learner", "direct"})
        self.assertEqual(len(scores), 8)
        self.assertEqual(details["weak"]["qini_bootstrap"][
            "oracle/direct"]["draws"], 10)
        gsur = next(row for row in summary if row["arm"] == "gsur (T-learner)")
        self.assertLessEqual(gsur["regret_vs_oracle_ci_low"],
                             gsur["regret_vs_oracle_ci_high"])
        self.assertEqual(details["weak"]["paired_policy_bootstraps"][
            "T-learner"]["oracle"]["baseline"], "oracle/direct")

    def test_stop_gate_detects_zero_crossing_null_gain_and_cost_failure(self) -> None:
        summary = []
        for world in ("weak", "medium", "strong", "temporal", "null"):
            summary.extend([
                {"world": world, "arm": "gsur (T-learner)", "estimator": "T-learner",
                 "delta_vs_behavior_ci_low": -.1 if world != "null" else .01,
                 "delta_vs_behavior_ci_high": .2,
                 "delta_vs_shuffled_ci_low": -.1, "delta_vs_shuffled_ci_high": .2,
                 "full_text_retention_ratio": .6},
                {"world": world, "arm": "gsur (X-learner)", "estimator": "X-learner",
                 "delta_vs_behavior_ci_low": .1, "delta_vs_behavior_ci_high": .2,
                 "delta_vs_shuffled_ci_low": .1, "delta_vs_shuffled_ci_high": .2,
                 "full_text_retention_ratio": .8},
            ])
        result = evaluate_stop_gates(summary, stage1_cost=3, full_text_cost=10)
        self.assertFalse(result["pass"])
        self.assertTrue(result["medium_temporal_ci_contains_zero"])
        self.assertTrue(result["conditional_null_reliable_gain"])
        self.assertEqual(result["medium_full_text_retention_under_70_percent"],
                         ["T-learner"])
        self.assertTrue(result["gsur_token_cost_over_25_percent"])
        self.assertFalse(result["token_cost_unavailable"])

    def test_stop_gate_rejects_missing_world_estimators(self) -> None:
        with self.assertRaisesRegex(ValueError, "all five worlds"):
            evaluate_stop_gates([], stage1_cost=1, full_text_cost=2)

    def test_missing_transition_is_counted_without_aborting_diagnostics(self) -> None:
        users, _ = synthetic_inputs()
        profiles = [{"user_id": user["user_id"], "gated_turns": [], "snapshots": []}
                    for user in users]
        result = runner.stage1_diagnostics(users, profiles)
        expected = sum(user["truth"]["changed"] for user in users)
        self.assertEqual(result["missed_transition_count"], expected)
        self.assertEqual(result["transition_capture_rate"], 0.0)
        self.assertEqual(result["transition_state_means"]["completed"]["old_active"], None)

    def test_stage1_uses_one_gate_and_one_state_call_per_batch(self) -> None:
        users, _ = synthetic_inputs()
        batch = users[:2]
        observed = []
        def fake_call(items, tag, prompt, validator, single_prompt):
            observed.append((tag, prompt))
            if tag.endswith("-gate"):
                return {user["user_id"]: [] for user in items}, {
                    user["user_id"]: [] for user in items}
            return {user["user_id"]: [] for user in items}, {
                user["user_id"]: [] for user in items}
        with patch.object(runner, "_batch_json_call", side_effect=fake_call):
            result = runner.stage1_user(batch, 0)
        self.assertEqual(len(observed), 2)
        self.assertIn('"gated_turns": []', observed[1][1])
        self.assertTrue(all(profile["snapshots"] == [] for profile in result))

    def test_batch_cli_usage_is_deduplicated_and_payload_tokens_are_retained(self) -> None:
        record = {"call_id": "batch-1", "usage": {
            "input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 20},
            "payload_tokens": {"input_tokens": 40, "output_tokens": 8}}
        usage = runner._token_usage({"a": [record], "b": [record]})
        self.assertEqual(usage["calls"], 1)
        self.assertEqual(usage["total_tokens"], 120)
        self.assertEqual(usage["payload_total_tokens"], 48)
        costs = runner.monthly_serving_costs(
            {"payload_input_tokens": 100, "payload_output_tokens": 10,
             "input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10},
            {"payload_input_tokens": 5, "payload_output_tokens": 2,
             "input_tokens": 5, "cached_input_tokens": 0, "output_tokens": 2},
            users=10)
        self.assertEqual([row["impressions_per_month"] for row in costs],
                         [50, 100, 150, 200, 250])
        self.assertAlmostEqual(costs[0]["gsur_payload_cost_per_user_month_usd"],
                               15e-6 / 10)
        self.assertAlmostEqual(costs[0]["full_text_payload_cost_per_user_month_usd"],
                               (5 * .10 + 2 * .50) / 1_000_000 / 10 * 50)
        self.assertGreater(costs[0]["gsur_payload_cost_per_impression_usd"],
                           costs[-1]["gsur_payload_cost_per_impression_usd"])

    def test_lifecycle_timing_tracks_explicit_natural_transition(self) -> None:
        plan = runner._generation_plan(4)
        turns = [{"role": "user" if index % 2 == 0 else "assistant",
                  "text": "ordinary daily conversation"} for index in range(40)]
        turns[2] = {"role": "user", "text": "I still want a book to read."}
        turns[36] = {"role": "user",
                     "text": "I no longer want books. I want dumbbells instead."}
        runner._align_lifecycle_to_dialogue(plan, turns)
        self.assertEqual(plan["truth"]["change_turn"], 18)
        self.assertEqual(plan["events"][16]["kind"], "filler")
        self.assertEqual(plan["events"][18]["kind"], "superseded")
        self.assertEqual(plan["events"][18]["old"], "books")
        self.assertEqual(plan["events"][18]["new"], "fitness")
        self.assertEqual(len(plan["turns"]), 40)

    def test_generate_user_preserves_natural_model_turns(self) -> None:
        generated = [{"role": "user" if i % 2 == 0 else "assistant",
                      "text": f"natural generated turn {i}"} for i in range(40)]
        with patch.object(runner, "_generate_users_batch", return_value=[{
                "user_id": "user-000", "events": [], "truth": {},
                "turns": generated, "generated_turn_count": 20, "calls": []}]) as mock:
            result = runner.generate_user(0)
        mock.assert_called_once()
        self.assertEqual(result["turns"], generated)
        self.assertEqual(result["turns"][2]["text"], "natural generated turn 2")

    def test_stop_gate_rejects_unavailable_confidence_intervals(self) -> None:
        summary = []
        for world in ("weak", "medium", "strong", "temporal", "null"):
            for estimator in ("T-learner", "X-learner"):
                summary.append({
                    "world": world, "arm": f"gsur ({estimator})",
                    "delta_vs_behavior_ci_low": float("nan"),
                    "delta_vs_behavior_ci_high": .1,
                    "delta_vs_shuffled_ci_low": -.1,
                    "delta_vs_shuffled_ci_high": .1,
                    "full_text_retention_ratio": .8,
                })
        with self.assertRaisesRegex(ValueError, "finite and ordered"):
            evaluate_stop_gates(summary, stage1_cost=1, full_text_cost=2)


if __name__ == "__main__":
    unittest.main()
