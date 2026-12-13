import unittest
import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from experiments import free_ai_economics
from experiments.free_ai_economics import (
    ACTIONABLE,
    CONFIGURATIONS,
    CONSENT,
    CONTRIBUTION,
    INVENTORY,
    WORKLOADS,
    _read_gsur_evidence,
    calculate,
    token_cost,
)


class FreeAIEconomicsTests(unittest.TestCase):
    def test_reads_phase1b_manifest_and_summary_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            run = root / "runs/gsur-phase1b-3000-v1"
            results = root / "results"
            run.mkdir(parents=True)
            results.mkdir()
            manifest = run / "manifest.json"
            manifest.write_text(json.dumps({
                "phase": "1B", "users": 3000, "worlds": ["medium"],
                "user_month_assumption": "synthetic month",
                "token_price_basis_usd_per_million": {
                    "input": .10, "cached_input": .01, "output": .50,
                },
                "call_usage": {
                    "stage1": {"estimated_cost_usd": 30.0,
                               "payload_input_tokens": 100,
                               "payload_output_tokens": 50},
                    "full_text": {"estimated_cost_usd": 60.0,
                                  "payload_input_tokens": 200,
                                  "payload_output_tokens": 100},
                },
            }), encoding="utf-8")
            with (results / "gsur-phase1b-3000-v1.csv").open(
                    "w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=(
                    "world", "arm", "estimator", "oracle_capture_ratio",
                    "full_text_retention_ratio"))
                writer.writeheader()
                for estimator in ("T-learner", "X-learner"):
                    writer.writerow({"world": "medium", "arm": f"gsur ({estimator})",
                                     "estimator": estimator,
                                     "oracle_capture_ratio": .4,
                                     "full_text_retention_ratio": .8})
            with patch.object(free_ai_economics, "ROOT", root):
                evidence = _read_gsur_evidence(manifest)
        self.assertAlmostEqual(evidence["gsur_api_cost_usd_per_user_month"], .01)
        self.assertAlmostEqual(
            evidence["gsur_payload_tariff_cost_usd_per_user_month"], 35e-6 / 3000)
        self.assertAlmostEqual(
            evidence["full_text_payload_tariff_cost_usd_per_user_month"], 70e-6 / 3000)
        self.assertAlmostEqual(evidence["gsur_to_full_text_payload_token_ratio"], .5)
        self.assertEqual(len(evidence["measured_ratios"]), 2)

    def test_measured_gsur_frontier_uses_ratios_and_api_cost_without_synthetic_dollars(self):
        evidence = {
            "users": 3_000,
            "gsur_api_cost_usd_per_user_month": .01,
            "full_text_api_cost_usd_per_user_month": .10,
            "gsur_payload_tariff_cost_usd_per_user_month": .02,
            "full_text_payload_tariff_cost_usd_per_user_month": .04,
            "measured_ratios": [{
                "world": "medium", "estimator": "T-learner",
                "oracle_capture_ratio": .5, "full_text_retention_ratio": .7,
            }],
            "dollar_lift_used": False,
        }
        result = calculate(evidence)
        rows = result["measured_gsur_frontier"]
        integrated = next(row for row in rows if
            row["provider_type"] == "integrated_platform"
            and row["consent_rate_assumed"] == .6
            and row["actionable_intent_rate_assumed"] == .25
            and row["eligible_impressions_per_actionable_user_month_assumed"] == 250
            and row["contribution_fraction_assumed"] == .5
            and row["incremental_ecpm_scenario_usd"] == 2)
        partner = next(row for row in rows if
            row["provider_type"] == "independent_provider"
            and row["provider_revenue_share_assumed"] == .5
            and row["consent_rate_assumed"] == .6
            and row["actionable_intent_rate_assumed"] == .25
            and row["eligible_impressions_per_actionable_user_month_assumed"] == 250
            and row["contribution_fraction_assumed"] == .5
            and row["incremental_ecpm_scenario_usd"] == 2)
        self.assertAlmostEqual(integrated["required_incremental_ecpm_usd"], .01 * 1000 / 18.75)
        self.assertAlmostEqual(integrated["minimum_actionable_intent_rate_at_scenario_ecpm"],
                               .01 * 1000 / 150)
        self.assertAlmostEqual(integrated["equivalent_oracle_ecpm_at_capture_ratio_usd"],
                               integrated["required_incremental_ecpm_usd"] / .5)
        self.assertAlmostEqual(partner["required_incremental_ecpm_usd"],
                               2 * integrated["required_incremental_ecpm_usd"])
        self.assertAlmostEqual(
            integrated["required_incremental_ecpm_payload_tariff_usd"],
            2 * integrated["required_incremental_ecpm_usd"],
        )
        self.assertAlmostEqual(
            integrated["gsur_to_full_text_payload_tariff_cost_ratio"], .5)
        self.assertFalse(result["measured_gsur_evidence"]["dollar_lift_used"])

    def test_workload_costs_increase_with_turn_count(self) -> None:
        costs = [
            token_cost(WORKLOADS[name], CONFIGURATIONS["luna_uncached"], 0.6)
            for name in ("light", "typical", "heavy")
        ]
        self.assertLess(costs[0], costs[1])
        self.assertLess(costs[1], costs[2])

    def test_cached_inputs_reduce_cost_and_escalation_increases_it(self) -> None:
        workload = WORKLOADS["typical"]
        uncached = token_cost(workload, CONFIGURATIONS["luna_uncached"], 0.6)
        cached = token_cost(workload, CONFIGURATIONS["luna_cached_half"], 0.6)
        escalated = token_cost(
            workload, CONFIGURATIONS["luna_cached_half_sol_5pct"], 0.6
        )
        self.assertLess(cached, uncached)
        self.assertGreater(escalated, cached)

    def test_frontiers_use_the_consent_rate_for_memory_refresh_cost(self) -> None:
        result = calculate()
        rows = result["incremental_targeting_frontier"]
        selected = [
            row
            for row in rows
            if row["configuration"] == "luna_cached_half"
            and row["workload"] == "typical"
            and row["actionable_conversation_rate_assumed"] == ACTIONABLE[0]
            and row["impressions_per_actionable_user_month_assumed"] == INVENTORY[0]
            and row["provider_contribution_fraction_assumed"] == CONTRIBUTION[0]
        ]
        self.assertEqual([row["consent_rate_assumed"] for row in selected], CONSENT)
        for row in selected:
            expected = token_cost(
                WORKLOADS["typical"],
                CONFIGURATIONS["luna_cached_half"],
                row["consent_rate_assumed"],
            )
            self.assertAlmostEqual(row["api_cost_usd_per_user_month"], expected)

    def test_break_even_frontiers_and_source_limits_are_explicit(self) -> None:
        result = calculate()
        self.assertEqual(len(result["monthly_costs"]), 9)
        self.assertEqual(len(result["incremental_targeting_frontier"]), 972)
        self.assertEqual(len(result["independent_partner_frontier"]), 26_244)
        self.assertEqual(len(result["conversion_frontier"]), 26_244)
        self.assertEqual(len(result["revenue_share_frontier"]), 26_244)
        self.assertIsNone(result["empirical_ad_lift"])
        self.assertIn(
            "not marginal contribution",
            result["sources"]["meta_2025_10k"]["limitation"],
        )
        alphabet = result["sources"]["alphabet_2025_10k"]
        self.assertEqual(alphabet["values"]["google_ad_revenue_usd"], 294_691_000_000)
        self.assertEqual(
            alphabet["values"]["network_cost_per_impression_yoy_percent"], 7
        )
        self.assertIn("not randomized", alphabet["limitation"])
        measured = result["historical_luna_profile_extraction"]
        self.assertEqual(measured["full_history"]["input_tokens"], 11_862_066)
        self.assertEqual(measured["full_history"]["test_category_correct_goals"], 24)
        self.assertAlmostEqual(
            measured["full_history"]["tariff_cost_usd_per_profile"], 0.0012081271
        )
        field_experiment = result["sources"]["online_ads_field_experiment"]
        self.assertEqual(
            field_experiment["values"]["long_term_ad_revenue_yoy_lift_percent"],
            5.35,
        )
        self.assertIn("does not test assistant", field_experiment["limitation"])

    def test_conversion_frontier_distinguishes_net_pool_and_gross_revenue(self) -> None:
        rows = [
            row
            for row in calculate()["conversion_frontier"]
            if row["configuration"] == "luna_cached_half"
            and row["workload"] == "typical"
            and row["consent_rate_assumed"] == 0.6
            and row["actionable_rate_assumed"] == 0.25
            and row["incremental_conversions_per_actionable_user_assumed"] == 0.1
            and row["assistant_integration_cost_usd_per_user_month_assumed"] == 0.01
            and row["partner_integration_cost_usd_per_user_month_assumed"] == 0.01
        ]
        self.assertEqual(len(rows), 9)
        for row in rows:
            margin = row["provider_contribution_fraction_assumed"]
            share = row["assistant_contribution_share_assumed"]
            conversions = 0.6 * 0.25 * 0.1
            cost = token_cost(
                WORKLOADS["typical"], CONFIGURATIONS["luna_cached_half"], 0.6
            )
            for label, total_cost, fraction in (
                ("case_b", cost + 0.01, 1.0),
                ("case_c_assistant", cost + 0.01, share),
                ("case_c_partner", 0.01, 1 - share),
            ):
                if label == "case_b":
                    net_key = "case_b_required_net_contribution_per_conversion_usd"
                    gross_key = "case_b_required_gross_revenue_per_conversion_usd"
                else:
                    party = label.removeprefix("case_c_")
                    net_key = f"case_c_required_net_pool_per_conversion_for_{party}_usd"
                    gross_key = (
                        f"case_c_required_gross_revenue_per_conversion_for_{party}_usd"
                    )
                self.assertAlmostEqual(
                    row[net_key] * conversions * fraction, total_cost
                )
                self.assertAlmostEqual(row[gross_key] * margin, row[net_key])
        example = next(
            row
            for row in rows
            if row["provider_contribution_fraction_assumed"] == 0.5
            and row["assistant_contribution_share_assumed"] == 0.3
        )
        self.assertAlmostEqual(
            example["case_b_required_net_contribution_per_conversion_usd"],
            4.576066666666667,
        )
        self.assertAlmostEqual(
            example["case_b_required_gross_revenue_per_conversion_usd"],
            9.152133333333334,
        )


if __name__ == "__main__":
    unittest.main()
