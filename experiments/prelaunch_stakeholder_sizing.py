"""Prior-based stakeholder sizing, separate from synthetic policy outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAPTURE_RATIO = next(
    float(row["oracle_capture_ratio"])
    for row in csv.DictReader((ROOT / "results/gsur-phase1b-3000-v1.csv").open())
    if row["world"] == "temporal" and row["arm"] == "gsur (T-learner)"
)
PAYLOAD_REFRESH = 0.0008496209333333333
BILLED_REFRESH = 0.0013357854733333332
AI_COSTS = {"typical": 0.058641, "mixed": 0.082458}
PRIORS = {
    "base_feed_ecpm_usd": (2.0, 20.0),
    "relative_targeting_lift": (0.0, 0.35),
    "signal_overlap": (0.25, 0.75),
    "consent_rate": (0.2, 0.9),
    "actionable_user_share": (0.1, 0.5),
    "eligible_monthly_impressions": (50.0, 1000.0),
    "contribution_margin": (0.3, 0.8),
    "independent_revenue_share": (0.2, 0.4),
    "identity_match_rate": (0.4, 0.9),
    "independent_integration_cost_usd": (0.01, 0.01),
}
SCENARIOS = {
    "Bear": (2, 0.10, 0.75, 0.20, 0.10, 50, 0.30, 0.20, 0.40),
    "Base": (8, 0.15, 0.50, 0.60, 0.25, 250, 0.50, 0.30, 0.70),
    "Bull": (20, 0.35, 0.25, 0.90, 0.50, 1000, 0.80, 0.40, 0.90),
}
PRIOR_SOURCES = {
    "relative_targeting_lift": "Wernerfelt et al. 2025, Marketing Science 44(2), DOI 10.1287/mksc.2023.0274. Their Meta randomized study finds losing offsite data raises median cost per incremental customer 31%; not an eCPM or assistant-signal estimate. Bounds here are explicit stress-test choices, not fitted priors.",
    "targeting_and_overlap_context": "Goldfarb & Tucker 2011, Marketing Science 30(3), DOI 10.1287/mksc.1100.0583. Their field study shows targeting and obtrusiveness can interact negatively. It does not quantify overlap among assistant and feed signals. Bounds here are stated sensitivities.",
    "measurement_limit": "Gordon et al. 2019, Marketing Science 38(2), DOI 10.1287/mksc.2018.1135. Facebook field experiments show observational ad-effect measurement can be misleading. No market input is treated as measured here.",
    "company_scale_context": "Meta 2025 Form 10-K is cited in the manuscript for reported company totals, not used to infer marginal eCPM.",
    "remaining_ranges": "Transparent stakeholder sensitivity bounds, not published probability distributions: base eCPM $2-$20; consent 20%-90%; actionable share 10%-50%; 50-1,000 monthly eligible impressions; contribution margin 30%-80%; independent partner share 20%-40%; identity match 40%-90%; integration cost $0.01 per user-month.",
}


def calculate(inputs: dict[str, float], refresh_cost: float = BILLED_REFRESH) -> dict[str, float]:
    delta_ecpm = (
        inputs["base_feed_ecpm_usd"]
        * inputs["relative_targeting_lift"]
        * (1 - inputs["signal_overlap"])
        * CAPTURE_RATIO
    )
    consented = inputs["consent_rate"]
    actionable = inputs["actionable_user_share"]
    imps = inputs["eligible_monthly_impressions"]
    gross_increment = consented * actionable * imps * delta_ecpm / 1000
    integrated_ad_contribution = gross_increment * inputs["contribution_margin"]
    independent_ad_contribution = (
        gross_increment
        * inputs["contribution_margin"]
        * inputs["identity_match_rate"]
        * inputs["independent_revenue_share"]
    )
    profiling_cost = consented * refresh_cost
    return {
        "delta_ecpm_eligible_usd": delta_ecpm,
        "gross_incremental_ad_revenue_usd": gross_increment,
        "profiling_cost_usd": profiling_cost,
        "integrated_profiling_roi": integrated_ad_contribution / profiling_cost
        if profiling_cost else float("inf"),
        "integrated_profiling_net_usd": integrated_ad_contribution - profiling_cost,
        "independent_profiling_net_usd": (
            independent_ad_contribution
            - profiling_cost
            - inputs["independent_integration_cost_usd"]
        ),
        "integrated_contribution_usd": integrated_ad_contribution,
        "independent_contribution_usd": (
            independent_ad_contribution - inputs["independent_integration_cost_usd"]
        ),
        "payload_profiling_roi": integrated_ad_contribution
        / (consented * PAYLOAD_REFRESH) if consented else float("inf"),
    }


def profiling_break_even_ecpm(
    refresh_cost: float, consent: float, actionable: float,
    impressions: float, contribution_margin: float,
) -> float:
    return refresh_cost / (consent * actionable * impressions / 1000 * contribution_margin)


def _sample(rng: np.random.Generator, draws: int) -> dict[str, np.ndarray]:
    return {key: rng.uniform(low, high, draws) for key, (low, high) in PRIORS.items()}


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def _capture_bootstrap(draws: int = 10_000, seed: int = 117) -> np.ndarray:
    run = ROOT / "runs/gsur-phase1b-3000-v1"
    score_rows = [json.loads(line) for line in (run / "test-tau-scores.jsonl").open()]
    selected = {
        arm: [row["scores"] for row in score_rows
              if row["world"] == "temporal" and row["arm"] == arm
              and row["estimator"] == "T-learner"]
        for arm in ("behavior-only", "gsur")
    }
    outcomes: dict[str, dict[str, dict[str, int]]] = {}
    effects: dict[str, dict[str, float]] = {}
    for line in (run / "potential-outcomes.jsonl").open():
        row = json.loads(line)
        user, ad = row["user_id"], row["ad_id"]
        outcomes.setdefault(user, {})[ad] = {
            "y0": row["y0_temporal"], "y1": row["y1_temporal"]
        }
        effects.setdefault(user, {})[ad] = row["p1_temporal"] - row["p0"]
    users = sorted(selected["behavior-only"][0])

    def values(score_rows: list[dict[str, float]]) -> np.ndarray:
        per_seed = []
        for scores in score_rows:
            selected_scores = {}
            for user, ad_scores in scores.items():
                ad = min(ad_scores, key=lambda candidate: (-ad_scores[candidate], candidate))
                selected_scores[user] = (
                    outcomes[user][ad]["y1"] - outcomes[user][ad]["y0"]
                    if ad_scores[ad] > 0 else 0
                )
            per_seed.append([selected_scores[user] for user in users])
        return np.mean(per_seed, axis=0)

    behavior = values(selected["behavior-only"])
    gsur = values(selected["gsur"])
    oracle_values = []
    for user in users:
        ad = min(effects[user], key=lambda candidate: (-effects[user][candidate], candidate))
        oracle_values.append(
            outcomes[user][ad]["y1"] - outcomes[user][ad]["y0"]
            if effects[user][ad] > 0 else 0
        )
    oracle = np.asarray(oracle_values)
    rng = np.random.default_rng(seed)
    ratios = np.empty(draws)
    for start in range(0, draws, 256):
        count = min(256, draws - start)
        indices = rng.integers(0, len(users), size=(count, len(users)))
        base_draw = behavior[indices].mean(axis=1)
        ratios[start:start + count] = (
            gsur[indices].mean(axis=1) - base_draw
        ) / (oracle[indices].mean(axis=1) - base_draw)
    return ratios


def run(output: Path, seed: int = 20261212, draws: int = 100_000) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    capture_draws = _capture_bootstrap()
    sampled = _sample(rng, draws)
    sampled["measured_capture_ratio"] = rng.choice(capture_draws, draws)
    delta = (sampled["base_feed_ecpm_usd"] * sampled["relative_targeting_lift"]
             * (1 - sampled["signal_overlap"]) * sampled["measured_capture_ratio"])
    gross = (sampled["consent_rate"] * sampled["actionable_user_share"]
             * sampled["eligible_monthly_impressions"] * delta / 1000)
    profiling_cost = sampled["consent_rate"] * BILLED_REFRESH
    payload_profiling_cost = sampled["consent_rate"] * PAYLOAD_REFRESH
    integrated_ads = gross * sampled["contribution_margin"]
    independent_ads = (gross * sampled["contribution_margin"]
                       * sampled["identity_match_rate"]
                       * sampled["independent_revenue_share"])
    integrated_roi = integrated_ads / profiling_cost
    independent_net = (independent_ads - profiling_cost
                       - sampled["independent_integration_cost_usd"])
    coverage = {}
    scenario_rows = []
    for name, values in SCENARIOS.items():
        keys = list(PRIORS)
        args = dict(zip(keys, values + (0.01,)))
        result = calculate(args)
        row = {"scenario": name, **args, **result}
        for cost_name, ai_cost in AI_COSTS.items():
            integrated_net = result["integrated_contribution_usd"] - result["profiling_cost_usd"] - ai_cost
            independent_full_net = result["independent_profiling_net_usd"] - ai_cost
            row[f"integrated_{cost_name}_coverage"] = result["integrated_contribution_usd"] / ai_cost
            row[f"integrated_{cost_name}_net_usd"] = integrated_net
            row[f"independent_{cost_name}_coverage"] = (
                result["independent_contribution_usd"]
                + args["independent_integration_cost_usd"]
            ) / ai_cost
            row[f"independent_{cost_name}_net_usd"] = independent_full_net
        scenario_rows.append(row)
    with (output / "scenario_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scenario_rows[0].keys())
        writer.writeheader()
        writer.writerows(scenario_rows)

    for structure, ad_value, cost in (
        ("integrated", integrated_ads, profiling_cost),
        ("independent", independent_ads, profiling_cost + sampled["independent_integration_cost_usd"]),
    ):
        coverage[structure] = {}
        for cost_name, ai_cost in AI_COSTS.items():
            rate = sampled["contribution_margin"] if structure == "integrated" else 1.0
            # Independent share and match are already reflected in independent_ads.
            funded = ad_value if structure == "independent" else ad_value
            frac = funded / ai_cost
            net = funded - cost - ai_cost
            coverage[structure][cost_name] = {
                "coverage_quantiles": np.quantile(
                    frac, [0.1, 0.25, 0.5, 0.75, 0.9]
                ).tolist(),
                "net_contribution_usd_quantiles": np.quantile(
                    net, [0.1, 0.25, 0.5, 0.75, 0.9]
                ).tolist(),
                "p_full_break_even": float(np.mean(net >= 0)),
            }
    profiling_roi_probability = float(np.mean(integrated_roi > 1))
    payload_profiling_roi = integrated_ads / payload_profiling_cost
    full_funded_probability = {
        key: value["p_full_break_even"]
        for key, value in coverage["integrated"].items()
    }
    sensitivity = {
        key: _rank_correlation(value, integrated_ads / AI_COSTS["typical"])
        for key, value in sampled.items()
    }
    independent_sensitivity = {
        key: _rank_correlation(value, independent_ads / AI_COSTS["typical"])
        for key, value in sampled.items()
    }
    summary = {
        "classification": "prior-based pre-launch decision sensitivity, not measured market lift",
        "seed": seed,
        "draws": draws,
        "capture_ratio_measured_phase1b": CAPTURE_RATIO,
        "capture_ratio_paired_user_bootstrap_ci95": np.quantile(
            capture_draws, [0.025, 0.975]
        ).tolist(),
        "capture_ratio_bootstrap_quantiles": dict(zip(
            ("P10", "P50", "P90"),
            np.quantile(capture_draws, [0.1, 0.5, 0.9]).tolist())),
        "refresh_cost_usd": {"payload": PAYLOAD_REFRESH, "billed": BILLED_REFRESH},
        "ai_costs_usd": AI_COSTS,
        "delta_ecpm_eligible_usd_quantiles": dict(zip(
            ("P10", "P25", "P50", "P75", "P90"),
            np.quantile(delta, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())),
        "integrated_profiling_roi_quantiles": dict(zip(
            ("P10", "P25", "P50", "P75", "P90"),
            np.quantile(integrated_roi, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())),
        "p_profiling_roi_gt_1": profiling_roi_probability,
        "p_payload_profiling_roi_gt_1": float(np.mean(payload_profiling_roi > 1)),
        "p_full_ai_funded_ge_100_percent": full_funded_probability,
        "coverage": coverage,
        "rank_sensitivity_spearman_vs_integrated_ad_contribution": sensitivity,
        "rank_sensitivity_spearman_vs_independent_ad_contribution": independent_sensitivity,
        "most_variance_association": max(sensitivity, key=lambda key: abs(sensitivity[key])),
        "independent_most_variance_association": max(
            independent_sensitivity, key=lambda key: abs(independent_sensitivity[key])
        ),
    }
    (output / "monte_carlo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    flat_rows = []
    for key, value in summary.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                flat_rows.append({"metric": key, "dimension": subkey, "value": json.dumps(subvalue)})
        else:
            flat_rows.append({"metric": key, "dimension": "", "value": json.dumps(value)})
    with (output / "monte_carlo_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("metric", "dimension", "value"))
        writer.writeheader()
        writer.writerows(flat_rows)
    _plot(output, delta, integrated_roi, integrated_ads, profiling_cost,
          independent_net, sensitivity)
    inputs = [
        "runs/gsur-phase1b-3000-v1/metrics.json",
        "runs/gsur-phase1b-3000-v1/test-tau-scores.jsonl",
        "runs/gsur-phase1b-3000-v1/potential-outcomes.jsonl",
        "results/gsur-phase1b-3000-v1.csv",
        "runs/free-ai-economics-gsur-phase1b-v2/results.json",
    ]
    manifest = {
        "command": f"uv run --no-project python experiments/prelaunch_stakeholder_sizing.py --output {output.relative_to(ROOT)}",
        "seed": seed,
        "draws": draws,
        "inputs_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in inputs},
        "prior_table": PRIORS,
        "prior_sources": PRIOR_SOURCES,
        "capture_ratio_bootstrap": {
            "source": "paired user bootstrap from saved Phase 1B scores and potential outcomes",
            "draws": 10_000,
            "seed": 117,
            "quantiles": summary["capture_ratio_bootstrap_quantiles"],
        },
        "measured_inputs": {"capture_ratio_temporal_t_learner": CAPTURE_RATIO,
                            "payload_refresh_usd": PAYLOAD_REFRESH,
                            "billed_refresh_usd": BILLED_REFRESH,
                            "full_ai_costs_usd": AI_COSTS},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "date_utc": date.today().isoformat(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return summary


def _plot(output: Path, delta: np.ndarray, roi: np.ndarray, integrated_ads: np.ndarray,
          profiling_cost: np.ndarray, partner_net: np.ndarray,
          sensitivity: dict[str, float]) -> None:
    fig = plt.figure(figsize=(11, 5.8), layout="constrained")
    panels = fig.subfigures(1, 2, width_ratios=[1.05, 1])
    left = panels[0].subplots()
    left.hist(delta, bins=60, color="#087e8b", alpha=0.8)
    left.set_xscale("log")
    left.set_xlabel("Implied eligible ΔeCPM ($), logarithmic axis")
    left.set_ylabel("Monte Carlo draws")
    left.set_title("ΔeCPM distribution and break-even references")
    left.axvline(np.quantile(delta, 0.5), color="#c2415b", linestyle="--", label="P50")
    left.axvline(0.045, color="#d97706", linestyle=":", label="Profiling, payload")
    left.axvline(0.071, color="#b54708", linestyle=":", label="Profiling, billed")
    left.axvline(
        3.13, color="#344054", linestyle="-.", label="Integrated full tier, base case"
    )
    left.axvline(
        12.20, color="#7353ba", linestyle="-.", label="Independent full tier, base case"
    )
    left.legend(frameon=False, fontsize=8)
    right = panels[1].subfigures(2, 1, height_ratios=[0.85, 1.15])
    probability_axis = right[0].subplots()
    labels = ["Profile ROI > 1", "Integrated typical funded", "Independent typical funded"]
    probabilities = [np.mean(roi > 1), np.mean(integrated_ads - profiling_cost >= 0.058641),
                     np.mean(partner_net >= 0.058641)]
    probability_axis.barh(labels, probabilities,
                          color=["#d97706", "#087e8b", "#7353ba"])
    probability_axis.set_xlim(0, 1)
    probability_axis.set_xlabel("Probability")
    probability_axis.set_title("Decision probabilities")
    tornado = right[1].subplots()
    ordered = sorted(sensitivity.items(), key=lambda pair: abs(pair[1]))
    tornado.barh([item[0].replace("_", " ") for item in ordered],
                 [item[1] for item in ordered], color="#087e8b")
    tornado.axvline(0, color="#344054", linewidth=0.7)
    tornado.set_xlabel("Spearman ρ with integrated ad value")
    tornado.set_title("Sensitivity ranking")
    fig.savefig(ROOT / "results" / "gsur-paper-figures" / "fig4_prelaunch_sizing.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--draws", type=int, default=100_000)
    args = parser.parse_args()
    if args.output is None:
        stem = f"prelaunch-stakeholder-sizing-{date.today():%Y%m%d}"
        suffix = 1
        while (ROOT / "runs" / f"{stem}-{suffix:02d}").exists():
            suffix += 1
        output = ROOT / "runs" / f"{stem}-{suffix:02d}"
    else:
        output = args.output if args.output.is_absolute() else ROOT / args.output
    run(output, args.seed, args.draws)


if __name__ == "__main__":
    main()
