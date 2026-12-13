"""Calculate model-token cost and three separate advertising break-even cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs" / "free-ai-economics-v2"
MILLION = 1_000_000

PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
}
WORKLOADS = {
    "light": {"turns": 60, "input_tokens": 1_200, "output_tokens": 250},
    "typical": {"turns": 300, "input_tokens": 1_200, "output_tokens": 250},
    "heavy": {"turns": 1_000, "input_tokens": 4_000, "output_tokens": 600},
}
CONFIGURATIONS = {
    "luna_uncached": {"cache_fraction": 0.0, "sol_turn_fraction": 0.0},
    "luna_cached_half": {"cache_fraction": 0.5, "sol_turn_fraction": 0.0},
    "luna_cached_half_sol_5pct": {
        "cache_fraction": 0.5,
        "sol_turn_fraction": 0.05,
    },
}
CONSENT = [0.2, 0.6, 1.0]
ACTIONABLE = [0.1, 0.25, 0.5, 1.0]
INVENTORY = [50, 250, 1_000]
CONTRIBUTION = [0.3, 0.5, 0.8]
PARTNER_SHARE = [0.15, 0.3, 0.5]
INCREMENTAL_ECPM = [0.5, 2.0, 10.0]
CONVERSION_LIFT = [0.01, 0.1, 1.0]
INTEGRATION_COST = [0.0, 0.01, 0.05]
WORKLOAD_MIX = {"light": 0.5, "typical": 0.4, "heavy": 0.1}

# Company-wide 2025 figures give scale context, not marginal AI-user economics.
META = {
    "ad_revenue_usd": 196_175_000_000,
    "foa_operating_income_usd": 102_469_000_000,
    "december_dap": 3_580_000_000,
}
ALPHABET = {
    "google_ad_revenue_usd": 294_691_000_000,
    "search_paid_clicks_yoy_percent": 6,
    "search_cost_per_click_yoy_percent": 7,
    "network_impressions_yoy_percent": -7,
    "network_cost_per_impression_yoy_percent": 7,
}
AD_FIELD_EXPERIMENT = {
    "long_term_ad_revenue_yoy_lift_percent": 5.35,
    "short_term_revenue_change_percent": -0.717,
    "market_thickness_change_percent": 3.13,
}
LUNA_EXTRACTION = {
    "full_history": {
        "users": 1_000,
        "input_tokens": 11_862_066,
        "output_tokens": 43_841,
        "test_users_with_goals": 34,
        "test_category_correct_goals": 24,
        "manifest": "runs/conversational_information_overnight_final/luna-final-commercial-goal-v2/run-manifest.json",
    },
    "retrieval": {
        "users": 1_000,
        "input_tokens": 21_940_791,
        "output_tokens": 75_847,
        "test_users_with_goals": 34,
        "test_category_correct_goals": 18,
        "manifest": "runs/conversational_information_overnight_final/luna-final-commercial-goal-v2/run-manifest.json",
    },
}


def token_cost(
    workload: dict[str, int],
    configuration: dict[str, float],
    consent_rate: float,
) -> float:
    turns = workload["turns"]
    luna_share = 1 - configuration["sol_turn_fraction"]
    cache_fraction = configuration["cache_fraction"]
    input_tokens = workload["input_tokens"] * turns
    output_tokens = workload["output_tokens"] * turns
    chat_cost = 0.0
    for model, share in (("gpt-6-luna", luna_share), ("gpt-6.1-sol", 1 - luna_share)):
        price = PRICES[model]
        input_rate = (
            price["input"] * (1 - cache_fraction)
            + price["cached_input"] * cache_fraction
        )
        chat_cost += (
            share
            * (input_tokens * input_rate + output_tokens * price["output"])
            / MILLION
        )

    # Monthly fact refresh is one short Luna request for consenting users.
    refresh = (
        2_000 * PRICES["gpt-6-luna"]["input"] + 250 * PRICES["gpt-6-luna"]["output"]
    ) / MILLION
    return chat_cost * 1.02 + refresh * consent_rate


def _monthly_costs() -> tuple[list[dict], dict[tuple[str, str], float]]:
    user_month_costs = []
    costs = {}
    for config_name, config in CONFIGURATIONS.items():
        for workload_name, workload in WORKLOADS.items():
            cost = token_cost(workload, config, 0.6)
            costs[(config_name, workload_name)] = cost
            user_month_costs.append(
                {
                    "configuration": config_name,
                    "workload": workload_name,
                    "consent_rate": 0.6,
                    "api_cost_usd_per_user_month": cost,
                    "cost_basis": "published standard API tariffs plus modeled usage",
                }
            )

    return user_month_costs, costs


def _scenario_cost(configuration: str, workload: str, consent_rate: float) -> float:
    if workload == "weighted":
        return sum(
            weight
            * token_cost(WORKLOADS[name], CONFIGURATIONS[configuration], consent_rate)
            for name, weight in WORKLOAD_MIX.items()
        )
    return token_cost(WORKLOADS[workload], CONFIGURATIONS[configuration], consent_rate)


def _targeting_frontier(
    costs: dict[tuple[str, str], float], baseline_revenue: float
) -> list[dict]:
    rows = []
    for config_name, workload_name in costs:
        for consent in CONSENT:
            scenario_cost = _scenario_cost(config_name, workload_name, consent)
            for actionable in ACTIONABLE:
                for inventory in INVENTORY:
                    for margin in CONTRIBUTION:
                        eligible = inventory * consent * actionable * margin
                        rows.append(
                            {
                                "configuration": config_name,
                                "workload": workload_name,
                                "api_cost_usd_per_user_month": scenario_cost,
                                "consent_rate_assumed": consent,
                                "actionable_conversation_rate_assumed": actionable,
                                "impressions_per_actionable_user_month_assumed": inventory,
                                "provider_contribution_fraction_assumed": margin,
                                "required_incremental_ecpm_usd": scenario_cost
                                * 1_000
                                / eligible,
                                "required_gross_increment_usd_per_ai_user_month": scenario_cost
                                / margin,
                                "uplift_vs_meta_companywide_ad_revenue_percent": 100
                                * scenario_cost
                                / margin
                                / baseline_revenue,
                                "reference_limit": "company average is not an AI-user or causal baseline",
                            }
                        )
    return rows


def _partner_frontier(costs: dict[tuple[str, str], float]) -> list[dict]:
    rows = []
    for config_name, workload_name in costs:
        for consent in CONSENT:
            scenario_cost = _scenario_cost(config_name, workload_name, consent)
            for actionable in ACTIONABLE:
                for inventory in INVENTORY:
                    for margin in CONTRIBUTION:
                        eligible = inventory * consent * actionable * margin
                        for share in PARTNER_SHARE:
                            for assistant_cost in INTEGRATION_COST:
                                for partner_cost in INTEGRATION_COST:
                                    provider_ecpm = (
                                        1_000
                                        * (scenario_cost + assistant_cost)
                                        / (eligible * share)
                                    )
                                    partner_ecpm = (
                                        1_000 * partner_cost / (eligible * (1 - share))
                                        if partner_cost
                                        else 0.0
                                    )
                                    rows.append(
                                        {
                                            "configuration": config_name,
                                            "workload": workload_name,
                                            "api_cost_usd_per_user_month": scenario_cost,
                                            "consent_rate_assumed": consent,
                                            "actionable_conversation_rate_assumed": actionable,
                                            "impressions_per_actionable_user_month_assumed": inventory,
                                            "partner_contribution_fraction_assumed": margin,
                                            "assistant_revenue_share_assumed": share,
                                            "assistant_integration_cost_usd_per_user_month_assumed": assistant_cost,
                                            "partner_integration_cost_usd_per_user_month_assumed": partner_cost,
                                            "required_incremental_ecpm_for_assistant_usd": provider_ecpm,
                                            "required_incremental_ecpm_for_partner_usd": partner_ecpm,
                                            "joint_break_even_ecpm_usd": max(
                                                provider_ecpm, partner_ecpm
                                            ),
                                        }
                                    )
    return rows


def _conversion_frontier(costs: dict[tuple[str, str], float]) -> list[dict]:
    rows = []
    for name, workload_name in costs:
        for consent in CONSENT:
            scenario_cost = _scenario_cost(name, workload_name, consent)
            for actionable in ACTIONABLE:
                for conversion_lift in CONVERSION_LIFT:
                    for margin in CONTRIBUTION:
                        conversions = consent * actionable * conversion_lift
                        for share in PARTNER_SHARE:
                            for assistant_cost in INTEGRATION_COST:
                                for partner_cost in INTEGRATION_COST:
                                    rows.append(
                                        {
                                            "configuration": name,
                                            "workload": workload_name,
                                            "api_cost_usd_per_user_month": scenario_cost,
                                            "consent_rate_assumed": consent,
                                            "actionable_rate_assumed": actionable,
                                            "incremental_conversions_per_actionable_user_assumed": conversion_lift,
                                            "provider_contribution_fraction_assumed": margin,
                                            "assistant_contribution_share_assumed": share,
                                            "assistant_integration_cost_usd_per_user_month_assumed": assistant_cost,
                                            "partner_integration_cost_usd_per_user_month_assumed": partner_cost,
                                            "case_b_required_net_contribution_per_conversion_usd": (
                                                scenario_cost + assistant_cost
                                            )
                                            / conversions,
                                            "case_b_required_gross_revenue_per_conversion_usd": (
                                                scenario_cost + assistant_cost
                                            )
                                            / (conversions * margin),
                                            "case_c_required_net_pool_per_conversion_for_assistant_usd": (
                                                scenario_cost + assistant_cost
                                            )
                                            / (conversions * share),
                                            "case_c_required_gross_revenue_per_conversion_for_assistant_usd": (
                                                scenario_cost + assistant_cost
                                            )
                                            / (conversions * margin * share),
                                            "case_c_required_net_pool_per_conversion_for_partner_usd": partner_cost
                                            / (conversions * (1 - share)),
                                            "case_c_required_gross_revenue_per_conversion_for_partner_usd": partner_cost
                                            / (conversions * margin * (1 - share)),
                                        }
                                    )
    return rows


def _revenue_share_frontier(costs: dict[tuple[str, str], float]) -> list[dict]:
    rows = []
    for name, workload_name in costs:
        for consent in CONSENT:
            scenario_cost = _scenario_cost(name, workload_name, consent)
            for actionable in ACTIONABLE:
                for inventory in INVENTORY:
                    for margin in CONTRIBUTION:
                        for ecpm in INCREMENTAL_ECPM:
                            gross = (
                                inventory * consent * actionable * ecpm * margin / 1_000
                            )
                            for assistant_cost in INTEGRATION_COST:
                                for partner_cost in INTEGRATION_COST:
                                    rows.append(
                                        {
                                            "configuration": name,
                                            "workload": workload_name,
                                            "consent_rate_assumed": consent,
                                            "actionable_rate_assumed": actionable,
                                            "impressions_per_actionable_user_assumed": inventory,
                                            "incremental_ecpm_assumed_usd": ecpm,
                                            "partner_contribution_fraction_assumed": margin,
                                            "assistant_integration_cost_assumed_usd": assistant_cost,
                                            "partner_integration_cost_assumed_usd": partner_cost,
                                            "minimum_assistant_revenue_share": (
                                                scenario_cost + assistant_cost
                                            )
                                            / gross,
                                            "maximum_assistant_share_for_partner_break_even": 1
                                            - partner_cost / gross,
                                            "joint_break_even_possible_at_assumptions": (
                                                scenario_cost
                                                + assistant_cost
                                                + partner_cost
                                            )
                                            <= gross,
                                        }
                                    )
    return rows


def _measured_gsur_frontier(evidence: dict) -> list[dict]:
    gsur_cost = evidence["gsur_api_cost_usd_per_user_month"]
    full_text_cost = evidence["full_text_api_cost_usd_per_user_month"]
    gsur_payload_cost = evidence["gsur_payload_tariff_cost_usd_per_user_month"]
    full_text_payload_cost = evidence["full_text_payload_tariff_cost_usd_per_user_month"]
    rows = []
    for metric in evidence["measured_ratios"]:
        capture = metric["oracle_capture_ratio"]
        retention = metric["full_text_retention_ratio"]
        for consent in CONSENT:
            for actionable in ACTIONABLE:
                for inventory in INVENTORY:
                    for contribution in CONTRIBUTION:
                        for ecpm in INCREMENTAL_ECPM:
                            for provider, share in [("integrated_platform", 1.0), *[
                                ("independent_provider", value) for value in PARTNER_SHARE
                            ]]:
                                expected_revenue = (
                                    consent * actionable * inventory * contribution
                                    * ecpm * share / 1_000
                                )
                                required_ecpm = (
                                    gsur_cost * 1_000
                                    / (consent * actionable * inventory * contribution * share)
                                )
                                required_payload_ecpm = (
                                    gsur_payload_cost * 1_000
                                    / (consent * actionable * inventory * contribution * share)
                                )
                                rows.append({
                                    "world": metric["world"],
                                    "estimator": metric["estimator"],
                                    "provider_type": provider,
                                    "consent_rate_assumed": consent,
                                    "actionable_intent_rate_assumed": actionable,
                                    "eligible_impressions_per_actionable_user_month_assumed": inventory,
                                    "contribution_fraction_assumed": contribution,
                                    "incremental_ecpm_scenario_usd": ecpm,
                                    "provider_revenue_share_assumed": share,
                                    "gsur_api_cost_usd_per_user_month": gsur_cost,
                                    "full_text_api_cost_usd_per_user_month": full_text_cost,
                                    "gsur_to_full_text_token_cost_ratio": (
                                        gsur_cost / full_text_cost if full_text_cost else None),
                                    "gsur_payload_tariff_cost_usd_per_user_month": (
                                        gsur_payload_cost),
                                    "full_text_payload_tariff_cost_usd_per_user_month": (
                                        full_text_payload_cost),
                                    "gsur_to_full_text_payload_tariff_cost_ratio": (
                                        gsur_payload_cost / full_text_payload_cost
                                        if full_text_payload_cost else None),
                                    "oracle_capture_ratio_measured": capture,
                                    "full_text_retention_ratio_measured": retention,
                                    "required_incremental_ecpm_usd": required_ecpm,
                                    "required_incremental_ecpm_payload_tariff_usd": (
                                        required_payload_ecpm),
                                    "minimum_actionable_intent_rate_at_scenario_ecpm": (
                                        gsur_cost * 1_000 /
                                        (consent * inventory * contribution * ecpm * share)),
                                    "minimum_actionable_intent_rate_payload_tariff": (
                                        gsur_payload_cost * 1_000 /
                                        (consent * inventory * contribution * ecpm * share)),
                                    "equivalent_oracle_ecpm_at_capture_ratio_usd": (
                                        required_ecpm / capture if capture and capture > 0 else None),
                                    "equivalent_oracle_ecpm_payload_tariff_usd": (
                                        required_payload_ecpm / capture
                                        if capture and capture > 0 else None),
                                    "equivalent_full_text_ecpm_at_retention_ratio_usd": (
                                        required_ecpm / retention
                                        if retention and retention > 0 else None),
                                    "equivalent_full_text_ecpm_payload_tariff_usd": (
                                        required_payload_ecpm / retention
                                        if retention and retention > 0 else None),
                                    "revenue_per_user_month_at_scenario_usd": expected_revenue,
                                    "value_limit": "only measured synthetic capture ratios and API token cost are inputs; no synthetic dollar lift is used",
                                })
    return rows


def _read_gsur_evidence(manifest_path: Path) -> dict:
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_relative_to(ROOT / "runs") or not manifest_path.is_file():
        raise ValueError("GS-UR manifest must be an existing file under project runs/")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    users = manifest.get("users")
    usage = manifest.get("call_usage", {})
    if (manifest.get("phase") != "1B" or type(users) is not int
            or users != 3_000 or not isinstance(usage, dict)):
        raise ValueError("GS-UR manifest lacks user count or call usage")
    gsur_cost = usage.get("stage1", {}).get("estimated_cost_usd")
    full_text_cost = usage.get("full_text", {}).get("estimated_cost_usd")
    token_prices = manifest.get("token_price_basis_usd_per_million", {})
    input_price = token_prices.get("input")
    output_price = token_prices.get("output")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (gsur_cost, full_text_cost, input_price, output_price)):
        raise ValueError("GS-UR and full-text token costs must be finite and nonnegative")
    payload_costs = []
    payload_token_counts = []
    for group_name in ("stage1", "full_text"):
        group = usage.get(group_name, {})
        input_tokens = group.get("payload_input_tokens")
        output_tokens = group.get("payload_output_tokens")
        if (type(input_tokens) is not int or input_tokens < 0
                or type(output_tokens) is not int or output_tokens < 0):
            raise ValueError("GS-UR payload token counts must be nonnegative integers")
        payload_token_counts.append({
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        })
        payload_costs.append((input_tokens * input_price + output_tokens * output_price)
                             / MILLION)
    summary_path = ROOT / "results/gsur-phase1b-3000-v1.csv"
    if not summary_path.is_file():
        raise ValueError("GS-UR run summary.csv is missing")
    ratios = []
    seen = set()
    with summary_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("arm") not in ("gsur (T-learner)", "gsur (X-learner)"):
                continue
            world, estimator = row["world"], row["estimator"]
            key = (world, estimator)
            if key in seen or estimator not in ("T-learner", "X-learner"):
                raise ValueError("GS-UR summary contains duplicate or invalid estimator rows")
            seen.add(key)
            capture = float(row["oracle_capture_ratio"]) if row["oracle_capture_ratio"] else None
            retention = (
                float(row["full_text_retention_ratio"])
                if row["full_text_retention_ratio"] else None
            )
            if any(value is not None and not math.isfinite(value)
                   for value in (capture, retention)):
                raise ValueError("GS-UR capture and retention ratios must be finite")
            ratios.append({"world": world, "estimator": estimator,
                           "oracle_capture_ratio": capture,
                           "full_text_retention_ratio": retention})
    worlds = manifest.get("worlds", [])
    if (len(ratios) != len(worlds) * 2
            or {row["world"] for row in ratios} != set(worlds)):
        raise ValueError("summary must contain GS-UR T-learner and X-learner ratios per world")
    return {
        "users": users,
        "user_month_assumption": manifest.get("user_month_assumption"),
        "gsur_api_cost_usd_per_user_month": gsur_cost / users,
        "full_text_api_cost_usd_per_user_month": full_text_cost / users,
        "gsur_payload_tariff_cost_usd_per_user_month": payload_costs[0] / users,
        "full_text_payload_tariff_cost_usd_per_user_month": payload_costs[1] / users,
        "gsur_to_full_text_payload_token_ratio": (
            payload_token_counts[0]["total_tokens"]
            / payload_token_counts[1]["total_tokens"]
            if payload_token_counts[1]["total_tokens"] else None),
        "gsur_to_full_text_payload_tariff_cost_ratio": (
            payload_costs[0] / payload_costs[1] if payload_costs[1] else None),
        "payload_token_counts": {
            "gsur": payload_token_counts[0], "full_text": payload_token_counts[1]},
        "payload_tariff_basis": "standard uncached input and output rates from the Phase 1B manifest",
        "measured_ratios": ratios,
        "source_manifest": manifest_path.relative_to(ROOT).as_posix(),
        "source_summary": summary_path.relative_to(ROOT).as_posix(),
        "dollar_lift_used": False,
    }


def _evidence_table() -> list[dict]:
    evidence = [
        (
            "gpt-6-luna standard input price",
            0.10,
            "USD / million input tokens",
            "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true",
            "published tariff",
            "Token tariff only, not full service cost.",
        ),
        (
            "gpt-6-luna cached input price",
            0.01,
            "USD / million cached input tokens",
            "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true",
            "published tariff",
            "Cache eligibility and cache writes are not measured here.",
        ),
        (
            "gpt-6-luna output price",
            0.50,
            "USD / million output tokens",
            "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true",
            "published tariff",
            "Token tariff only, not full service cost.",
        ),
        (
            "Meta advertising revenue",
            META["ad_revenue_usd"],
            "USD / 2025",
            "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
            "reported company total",
            "Not marginal revenue per assistant user.",
        ),
        (
            "Meta Family of Apps operating income",
            META["foa_operating_income_usd"],
            "USD / 2025",
            "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
            "reported company total",
            "Operating income is a rough subsidy-capacity proxy, not contribution margin.",
        ),
        (
            "Meta December daily active people",
            META["december_dap"],
            "people / December 2025 average",
            "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
            "reported company total",
            "Annual totals divided by December DAP are approximate scale ratios.",
        ),
        (
            "Alphabet Google advertising revenue",
            ALPHABET["google_ad_revenue_usd"],
            "USD / 2025",
            "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
            "reported company total",
            "Does not provide revenue per assistant user or marginal contribution.",
        ),
        (
            "Alphabet Search paid clicks year-over-year change",
            ALPHABET["search_paid_clicks_yoy_percent"],
            "percent / 2025 vs 2024",
            "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
            "reported aggregate metric",
            "Not randomized, not a conversation effect, and not a conversion rate.",
        ),
        (
            "Alphabet Search cost-per-click year-over-year change",
            ALPHABET["search_cost_per_click_yoy_percent"],
            "percent / 2025 vs 2024",
            "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
            "reported aggregate metric",
            "Not randomized and not a causal revenue lift from conversational signals.",
        ),
        (
            "Alphabet Network impressions year-over-year change",
            ALPHABET["network_impressions_yoy_percent"],
            "percent / 2025 vs 2024",
            "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
            "reported aggregate metric",
            "Network properties only. Does not give an impression count or causal effect.",
        ),
        (
            "Alphabet Network cost-per-impression year-over-year change",
            ALPHABET["network_cost_per_impression_yoy_percent"],
            "percent / 2025 vs 2024",
            "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
            "reported aggregate metric",
            "Network properties only. Not a conversation effect or absolute eCPM.",
        ),
        (
            "Online advertising algorithm long-term revenue effect",
            AD_FIELD_EXPERIMENT["long_term_ad_revenue_yoy_lift_percent"],
            "percent relative change",
            "https://doi.org/10.1287/mnsc.2022.4550",
            "published two-sided randomized field experiment",
            "Different cold-start intervention and platform. Not a conversation effect or transferable eCPM.",
        ),
        (
            "Online advertising algorithm short-term revenue effect",
            AD_FIELD_EXPERIMENT["short_term_revenue_change_percent"],
            "percent relative change",
            "https://doi.org/10.1287/mnsc.2022.4550",
            "published two-sided randomized field experiment",
            "Different cold-start intervention and platform. Not a conversation effect or transferable eCPM.",
        ),
        (
            "Online advertising algorithm market-thickness effect",
            AD_FIELD_EXPERIMENT["market_thickness_change_percent"],
            "percent relative change",
            "https://doi.org/10.1287/mnsc.2022.4550",
            "published two-sided randomized field experiment",
            "Different cold-start intervention and platform. Not a conversation effect or transferable eCPM.",
        ),
    ]
    rows = [
        {
            "input": name,
            "value": value,
            "unit": unit,
            "source": "Published source, retrieved 2026-11-03",
            "source_url": url,
            "classification": classification,
            "limitation": limitation,
        }
        for name, value, unit, url, classification, limitation in evidence
    ]
    for method, values in LUNA_EXTRACTION.items():
        measured_input_per_user = values["input_tokens"] / values["users"]
        measured_output_per_user = values["output_tokens"] / values["users"]
        tariff_cost_per_user = (
            measured_input_per_user * PRICES["gpt-6-luna"]["input"]
            + measured_output_per_user * PRICES["gpt-6-luna"]["output"]
        ) / MILLION
        for name, value, unit, limitation in (
            (
                f"Luna {method} input tokens per extracted profile",
                measured_input_per_user,
                "tokens / profile",
                "Measured on 50-turn synthetic dialogue, not general assistant use.",
            ),
            (
                f"Luna {method} output tokens per extracted profile",
                measured_output_per_user,
                "tokens / profile",
                "Measured on 50-turn synthetic dialogue, not general assistant use.",
            ),
            (
                f"Luna {method} profile extraction tariff cost",
                tariff_cost_per_user,
                "USD / profile extraction",
                "Derived at current standard token prices. One-time extraction, not monthly assistant cost.",
            ),
        ):
            rows.append(
                {
                    "input": name,
                    "value": value,
                    "unit": unit,
                    "source": "Measured token usage, inspected 2026-11-03",
                    "source_url": values["manifest"],
                    "classification": "measured usage, tariff-derived cost",
                    "limitation": limitation,
                }
            )
    for workload_name, workload in WORKLOADS.items():
        for key, value in workload.items():
            rows.append(
                {
                    "input": f"{workload_name} {key}",
                    "value": value,
                    "unit": "tokens / turn"
                    if "tokens" in key
                    else "turns / user-month",
                    "source": "Campaign workload scenario",
                    "source_url": "",
                    "classification": "assumed",
                    "limitation": "No representative service logs are available.",
                }
            )
    for workload_name, fraction in WORKLOAD_MIX.items():
        rows.append(
            {
                "input": f"{workload_name} user share",
                "value": fraction,
                "unit": "fraction of active users",
                "source": "Campaign workload mix",
                "source_url": "",
                "classification": "assumed",
                "limitation": "No representative user-activity distribution is available.",
            }
        )
    for name, values, limitation in (
        ("consent rates", CONSENT, "No consent prevalence is observed."),
        (
            "actionable conversation rates",
            ACTIONABLE,
            "No natural-data prevalence is observed.",
        ),
        ("impressions per eligible user", INVENTORY, "Inventory is a scenario input."),
        (
            "provider contribution fractions",
            CONTRIBUTION,
            "No marginal contribution rate is reported.",
        ),
        ("partner revenue shares", PARTNER_SHARE, "No partner contract is observed."),
        (
            "incremental eCPM",
            INCREMENTAL_ECPM,
            "No causal advertising lift is measured.",
        ),
        (
            "incremental conversions",
            CONVERSION_LIFT,
            "No causal advertising lift is measured.",
        ),
        (
            "integration costs",
            INTEGRATION_COST,
            "No partner or assistant integration cost is measured.",
        ),
    ):
        rows.append(
            {
                "input": name,
                "value": json.dumps(values),
                "unit": "sensitivity values",
                "source": "Campaign scenario grid",
                "source_url": "",
                "classification": "assumed",
                "limitation": limitation,
            }
        )
    return rows


def calculate(measured_gsur: dict | None = None) -> dict:
    user_month_costs, costs = _monthly_costs()
    weighted_cost = {
        config_name: sum(
            costs[(config_name, workload_name)] * share
            for workload_name, share in WORKLOAD_MIX.items()
        )
        for config_name in CONFIGURATIONS
    }
    baseline_ad_revenue_per_dap_month = META["ad_revenue_usd"] / (
        META["december_dap"] * 12
    )
    foa_operating_income_per_dap_month = META["foa_operating_income_usd"] / (
        META["december_dap"] * 12
    )

    return {
        "evidence_table": _evidence_table(),
        "historical_luna_profile_extraction": {
            method: {
                **values,
                "input_tokens_per_profile": values["input_tokens"] / values["users"],
                "output_tokens_per_profile": values["output_tokens"] / values["users"],
                "tariff_cost_usd_per_profile": (
                    values["input_tokens"] * PRICES["gpt-6-luna"]["input"]
                    + values["output_tokens"] * PRICES["gpt-6-luna"]["output"]
                )
                / (values["users"] * MILLION),
                "classification": "measured token use from 50-turn synthetic profiles, cost derived at current standard API tariffs",
                "quality_limit": "Does not measure ordinary assistant quality or all-in monthly service cost.",
            }
            for method, values in LUNA_EXTRACTION.items()
        },
        "sources": {
            "api_pricing": {
                "url": "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true",
                "retrieved": "2026-11-03",
                "classification": "published tariff",
                "limitation": "API tariff is not measured service cost; excludes non-token operations and infrastructure.",
            },
            "meta_2025_10k": {
                "url": "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
                "retrieved": "2026-11-03",
                "values": META,
                "classification": "reported company totals",
                "limitation": "Annual revenue and operating income divided by December DAP are rough scale ratios, not marginal contribution per AI user.",
            },
            "alphabet_2025_10k": {
                "url": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
                "retrieved": "2026-11-03",
                "values": ALPHABET,
                "classification": "reported company total and aggregate monetization metrics",
                "limitation": "Year-over-year clicks, CPC, impressions, and cost-per-impression changes are not randomized conversation effects. Absolute eCPM and marginal contribution are unavailable.",
            },
            "online_ads_field_experiment": {
                "url": "https://doi.org/10.1287/mnsc.2022.4550",
                "retrieved": "2026-11-03",
                "values": AD_FIELD_EXPERIMENT,
                "classification": "published two-sided randomized field experiment",
                "limitation": "The intervention improves cold-start outcomes on a video platform. It does not test assistant-derived signals and its lift does not provide an absolute eCPM.",
            },
            "gem_report": {
                "url": "https://engineering.fb.com/2026/10/13/ml-applications/generative-ads-model-gem-scaling-frontier-ads-ai/",
                "retrieved": "2026-11-03",
                "classification": "company-reported performance claim",
                "limitation": "Reported conversion and CTR improvements do not isolate conversation signals or provide causal revenue per impression.",
            },
        },
        "tariffs_usd_per_million_tokens": PRICES,
        "workload_assumptions": WORKLOADS,
        "workload_mix_assumption": WORKLOAD_MIX,
        "configuration_assumptions": CONFIGURATIONS,
        "retry_fraction_assumed": 0.02,
        "memory_refresh_tokens_assumed": {
            "input": 2_000,
            "output": 250,
            "per_month": 1,
        },
        "assumptions": {
            "retry_fraction": {
                "value": 0.02,
                "classification": "assumed",
                "limitation": "Retry token share, no operational logs.",
            },
            "consent_rate": {
                "values": CONSENT,
                "classification": "assumed sensitivity",
            },
            "actionable_conversation_rate": {
                "values": ACTIONABLE,
                "classification": "assumed sensitivity",
            },
            "eligible_impressions": {
                "values": INVENTORY,
                "classification": "assumed sensitivity per actionable consenting user-month",
            },
            "provider_contribution_fraction": {
                "values": CONTRIBUTION,
                "classification": "assumed sensitivity",
            },
            "assistant_revenue_share": {
                "values": PARTNER_SHARE,
                "classification": "assumed sensitivity, no contract observed",
            },
            "assistant_integration_cost": {
                "values_usd_per_user_month": INTEGRATION_COST,
                "classification": "assumed sensitivity",
            },
            "partner_integration_cost": {
                "values_usd_per_user_month": INTEGRATION_COST,
                "classification": "assumed sensitivity",
            },
            "cache_fraction": {
                "values": [0.0, 0.5],
                "classification": "assumed sensitivity; cache writes excluded",
            },
            "premium_route_fraction": {
                "values": [0.0, 0.05],
                "classification": "assumed sensitivity; quality not benchmarked",
            },
            "incremental_ecpm": {
                "values_usd": INCREMENTAL_ECPM,
                "classification": "assumed sensitivity, not measured lift",
            },
            "incremental_conversion_lift": {
                "values_per_actionable_user_month": CONVERSION_LIFT,
                "classification": "assumed sensitivity, not measured lift",
            },
        },
        "consent_rate_for_cost_table": 0.6,
        "monthly_costs": user_month_costs,
        "integrated_platform": {
            "meta_ad_revenue_per_dap_month_usd_derived": baseline_ad_revenue_per_dap_month,
            "meta_foa_operating_income_per_dap_month_usd_derived": foa_operating_income_per_dap_month,
            "cost_share_of_ad_revenue_percent": {
                f"{name}_{workload}": 100 * cost / baseline_ad_revenue_per_dap_month
                for (name, workload), cost in costs.items()
            },
            "cost_share_of_foa_operating_income_proxy_percent": {
                f"{name}_{workload}": 100 * cost / foa_operating_income_per_dap_month
                for (name, workload), cost in costs.items()
            },
            "weighted_cost_usd_per_user_month": weighted_cost,
            "interpretation": "conditional subsidy capacity only; platform averages do not prove marginal profitability or allocation",
        },
        "incremental_targeting_frontier": _targeting_frontier(
            costs, baseline_ad_revenue_per_dap_month
        ),
        "independent_partner_frontier": _partner_frontier(costs),
        "conversion_frontier_basis": (
            "Gross revenue is multiplied by the contribution fraction. "
            "Case B includes assistant integration cost and excludes partner cost. "
            "The assistant share then applies to the resulting net contribution pool. "
            "The partner receives the rest. The case C thresholds report the pool "
            "needed for each party separately."
        ),
        "conversion_frontier": _conversion_frontier(costs),
        "revenue_share_frontier": _revenue_share_frontier(costs),
        "measured_gsur_evidence": measured_gsur,
        "measured_gsur_frontier": (
            _measured_gsur_frontier(measured_gsur) if measured_gsur else []
        ),
        "empirical_ad_lift": None,
        "quality_gate": "Candidate cost configurations only. No quality equivalence is established by tariff calculations.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gsur-manifest", type=Path)
    args = parser.parse_args()
    measured_gsur = (_read_gsur_evidence(args.gsur_manifest)
                     if args.gsur_manifest else None)
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("output must be inside the project runs directory")
    output.mkdir(parents=True, exist_ok=False)
    results = calculate(measured_gsur)
    output_tables = {
        "economic_evidence.csv": results.pop("evidence_table"),
        "incremental_targeting_frontier.csv": results.pop(
            "incremental_targeting_frontier"
        ),
        "independent_partner_frontier.csv": results.pop("independent_partner_frontier"),
        "conversion_frontier.csv": results.pop("conversion_frontier"),
        "revenue_share_frontier.csv": results.pop("revenue_share_frontier"),
        "ai_cost_frontier.csv": results.pop("monthly_costs"),
    }
    measured_frontier = results.pop("measured_gsur_frontier")
    if measured_frontier:
        output_tables["measured_gsur_break_even_frontier.csv"] = measured_frontier
    results["frontier_row_counts"] = {
        name: len(rows) for name, rows in output_tables.items()
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, rows in output_tables.items():
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    outputs = sorted(path for path in output.iterdir() if path.is_file())
    command = [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.11",
            "python",
            "experiments/free_ai_economics.py",
            "--output",
            output.relative_to(ROOT).as_posix(),
        ]
    if measured_gsur:
        command.extend(["--gsur-manifest", measured_gsur["source_manifest"]])
    manifest = {
        "command": command,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "inputs": "Published market anchors, explicit assumptions, and synthetic GS-UR token and capture metrics. No personal user data.",
        "gsur_input_manifest": (
            measured_gsur["source_manifest"] if measured_gsur else None),
        "output_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in outputs
            if path.name != "run-manifest.json"
        },
    }
    (output / "run-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(results["integrated_platform"], indent=2))


if __name__ == "__main__":
    main()
