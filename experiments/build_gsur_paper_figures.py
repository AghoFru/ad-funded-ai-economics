"""Build manuscript figures from the pinned GS-UR and economics evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "gsur-paper-figures"
MAIN_TABLE = OUT / "phase1b_main_results_table.tex"
APPENDIX_TABLE = OUT / "phase1b_results_table.tex"
SUMMARY = PROJECT / "results" / "gsur-phase1b-3000-v1.csv"
MANIFEST = PROJECT / "runs" / "gsur-phase1b-3000-v1" / "manifest.json"
SCORES = PROJECT / "runs" / "gsur-phase1b-3000-v1" / "test-tau-scores.jsonl"
OUTCOMES = PROJECT / "runs" / "gsur-phase1b-3000-v1" / "potential-outcomes.jsonl"
FULL_TEXT = PROJECT / "runs" / "gsur-phase1b-3000-v1" / "full-text-scores.jsonl"
ECONOMICS = PROJECT / "runs" / "free-ai-economics-gsur-phase1b-v2" / "results.json"
FRONTIER = (
    PROJECT
    / "runs"
    / "free-ai-economics-gsur-phase1b-v2"
    / "measured_gsur_break_even_frontier.csv"
)

WORLD_ORDER = ("weak", "medium", "strong", "temporal", "null")
COLORS = {
    "Behavior-Only": "#667085",
    "Static Hard Facts": "#d97706",
    "Shuffled": "#98a2b3",
    "GS-UR (T)": "#087e8b",
    "GS-UR (X)": "#13a89e",
    "Full-Text": "#7353ba",
    "Oracle": "#c2415b",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def _policy_values(
    scores: dict[str, dict[str, float]],
    outcomes: dict[str, dict[str, dict[str, int]]],
) -> dict[str, int]:
    values = {}
    for user_id, ad_scores in scores.items():
        selected_ad = min(ad_scores, key=lambda ad: (-ad_scores[ad], ad))
        values[user_id] = (
            outcomes[user_id][selected_ad]["y1"] - outcomes[user_id][selected_ad]["y0"]
            if ad_scores[selected_ad] > 0
            else 0
        )
    return values


def _ratio_intervals(manifest: dict) -> dict[tuple[str, str, str], tuple[float, float] | None]:
    expected_lifts = {
        (row["world"], row["arm"], row["estimator"]): float(row["policy_lift_per_user"])
        for row in _rows(SUMMARY)
    }
    score_seeds: dict[tuple[str, str, str], dict[int, dict]] = {}
    test_users: set[str] = set()
    for record in _jsonl(SCORES):
        key = (record["world"], record["arm"], record["estimator"])
        score_seeds.setdefault(key, {})[record["seed"]] = record["scores"]
        test_users.update(record["scores"])
    raw_outcomes: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    effects_by_world: dict[str, dict[str, dict[str, float]]] = {}
    for record in _jsonl(OUTCOMES):
        user = record["user_id"]
        if user in test_users:
            for world in WORLD_ORDER:
                raw_outcomes.setdefault(world, {}).setdefault(user, {})[record["ad_id"]] = {
                    "y0": record[f"y0_{world}"],
                    "y1": record[f"y1_{world}"],
                }
                effects_by_world.setdefault(world, {}).setdefault(user, {})[
                    record["ad_id"]
                ] = record[f"p1_{world}"] - record["p0"]
    text_scores = {
        record["user_id"]: record["scores"]
        for record in _jsonl(FULL_TEXT)
        if record["user_id"] in test_users
    }
    draws = manifest["bootstrap_draws"]
    seed = manifest["bootstrap_seed"]
    batch_size = min(256, draws)
    rng = np.random.default_rng(seed)
    intervals = {}
    for world in WORLD_ORDER:
        users = sorted(raw_outcomes[world])
        outcomes = raw_outcomes[world]
        values: dict[str, np.ndarray] = {}
        for estimator in ("T-learner", "X-learner"):
            for arm in ("behavior-only", "static-hard-facts", "shuffled", "gsur"):
                per_seed = [
                    _policy_values(seed_scores, outcomes)
                    for (row_world, row_arm, row_estimator), seeds in score_seeds.items()
                    if (row_world, row_arm, row_estimator) == (world, arm, estimator)
                    for seed_scores in seeds.values()
                ]
                if not per_seed:
                    raise ValueError(f"missing saved scores for {world}/{arm}/{estimator}")
                values[f"{arm}/{estimator}"] = np.mean(
                    [[row[user] for user in users] for row in per_seed], axis=0
                )
        text_values = _policy_values(text_scores, outcomes)
        values["full-text/direct"] = np.array([text_values[user] for user in users])
        oracle_scores = {user: effects_by_world[world][user] for user in users}
        oracle_values = _policy_values(oracle_scores, outcomes)
        values["oracle/direct"] = np.array([oracle_values[user] for user in users])
        for key, value in values.items():
            if key.endswith("/direct"):
                arm = (
                    "Full-Text LLM Ceiling"
                    if key.startswith("full-text")
                    else "Bayes State Oracle"
                )
                estimator = "direct"
            else:
                arm, estimator = key.rsplit("/", 1)
                arm = f"{arm} ({estimator})"
            expected = expected_lifts[(world, arm, estimator)]
            if not np.isclose(value.mean(), expected, atol=1e-12):
                raise ValueError(f"saved per-user outcomes disagree with CSV for {world}/{arm}")
        for estimator in ("T-learner", "X-learner"):
            baseline = values[f"behavior-only/{estimator}"]
            for arm in ("behavior-only", "static-hard-facts", "shuffled", "gsur",
                        "full-text", "oracle"):
                if estimator == "X-learner" and arm in ("full-text", "oracle"):
                    continue
                key = f"{arm}/{estimator}" if arm != "full-text" and arm != "oracle" else (
                    f"{arm}/direct"
                )
                policy = values[key]
                point_capture = (policy.mean() - baseline.mean()) / (
                    values["oracle/direct"].mean() - baseline.mean()
                ) if abs(values["oracle/direct"].mean() - baseline.mean()) > 1e-12 else None
                point_retention = (policy.mean() - baseline.mean()) / (
                    values["full-text/direct"].mean() - baseline.mean()
                ) if abs(values["full-text/direct"].mean() - baseline.mean()) > 1e-12 else None
                capture_draws = np.empty(draws)
                retention_draws = np.empty(draws)
                oracle_difference_draws = np.empty(draws)
                text_difference_draws = np.empty(draws)
                position = 0
                for size in range(0, draws, batch_size):
                    count = min(batch_size, draws - size)
                    indices = rng.integers(0, len(users), size=(count, len(users)))
                    policy_means = policy[indices].mean(axis=1)
                    baseline_means = baseline[indices].mean(axis=1)
                    oracle_means = values["oracle/direct"][indices].mean(axis=1)
                    text_means = values["full-text/direct"][indices].mean(axis=1)
                    oracle_difference_draws[position:position + count] = (
                        oracle_means - baseline_means
                    )
                    text_difference_draws[position:position + count] = (
                        text_means - baseline_means
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        capture_draws[position:position + count] = (
                            policy_means - baseline_means
                        ) / (oracle_means - baseline_means)
                        retention_draws[position:position + count] = (
                            policy_means - baseline_means
                        ) / (text_means - baseline_means)
                    position += count
                capture_finite = capture_draws[np.isfinite(capture_draws)]
                retention_finite = retention_draws[np.isfinite(retention_draws)]
                oracle_ci = np.quantile(oracle_difference_draws, [0.025, 0.975])
                text_ci = np.quantile(text_difference_draws, [0.025, 0.975])
                intervals[(world, key, "capture")] = (
                    tuple(np.quantile(capture_finite, [0.025, 0.975]))
                    if point_capture is not None and oracle_ci[0] * oracle_ci[1] > 0
                    and len(capture_finite) >= int(draws * 0.975)
                    else None
                )
                intervals[(world, key, "retention")] = (
                    tuple(np.quantile(retention_finite, [0.025, 0.975]))
                    if point_retention is not None and text_ci[0] * text_ci[1] > 0
                    and len(retention_finite) >= int(draws * 0.975)
                    else None
                )
    return intervals


def build_uplift_and_qini(rows: list[dict[str, str]]) -> None:
    labels = {
        "behavior-only (T-learner)": "Behavior-Only",
        "static-hard-facts (T-learner)": "Static Hard Facts",
        "shuffled (T-learner)": "Shuffled",
        "gsur (T-learner)": "GS-UR (T)",
        "gsur (X-learner)": "GS-UR (X)",
        "Full-Text LLM Ceiling": "Full-Text",
        "Bayes State Oracle": "Oracle",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained")
    positions = np.arange(len(WORLD_ORDER))
    offsets = np.linspace(-0.27, 0.27, len(labels))
    for offset, (source, label) in zip(offsets, labels.items()):
        selected = [
            next(row for row in rows if row["world"] == world and row["arm"] == source)
            for world in WORLD_ORDER
        ]
        lift = np.array([float(row["delta_vs_behavior"]) for row in selected])
        low = np.array([float(row["delta_vs_behavior_ci_low"]) for row in selected])
        high = np.array([float(row["delta_vs_behavior_ci_high"]) for row in selected])
        axes[0].errorbar(
            positions + offset,
            lift,
            yerr=np.vstack((lift - low, high - lift)),
            fmt="o",
            color=COLORS[label],
            capsize=2,
            label=label,
        )
        qini = np.array(
            [float(row["normalized_qini_macro"]) if row["normalized_qini_macro"] else np.nan
             for row in selected]
        )
        axes[1].plot(
            positions,
            qini,
            marker="o",
            color=COLORS[label],
            label=label,
        )
    axes[0].axhline(0, color="#344054", linewidth=0.8)
    axes[0].set_ylabel("Policy lift vs behavior (per user)")
    axes[0].set_xticks(positions, WORLD_ORDER)
    axes[0].set_title("Policy lift, paired 95% user bootstrap CI")
    axes[0].margins(y=0.12)
    axes[1].set_ylabel("Normalized Qini")
    axes[1].set_xticks(positions, WORLD_ORDER)
    axes[1].set_title("Uplift ranking")
    axes[1].set_ylim(bottom=min(-0.05, axes[1].get_ylim()[0]))
    for ax in axes:
        ax.tick_params(axis="both", labelsize=9)
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", frameon=False,
               fontsize=9, ncol=4)
    fig.savefig(OUT / "fig1_uplift_and_qini.pdf")
    plt.close(fig)


def build_results_table(
    rows: list[dict[str, str]],
    ratio_intervals: dict[tuple[str, str, str], tuple[float, float] | None],
) -> None:
    def interval(value: str, low: str, high: str, scale: float = 1.0) -> str:
        if not value:
            return "--"
        return (
            f"{float(value) * scale:.3f} "
            f"[{float(low) * scale:.3f}, {float(high) * scale:.3f}]"
        )

    labels = {
        "behavior-only": "Behavior",
        "static-hard-facts": "Static facts",
        "shuffled": "Shuffled",
        "gsur": "GS-UR",
        "Full-Text LLM Ceiling": "Full-text",
        "Bayes State Oracle": "Oracle",
    }

    def table_lines(selected_rows: list[dict[str, str]], caption: str, label: str) -> list[str]:
        lines = [
            r"\begin{longtable}{llrrrrr}",
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
            r"\toprule World & Arm & Lift vs. behavior & Regret & Oracle capture & Text retention & Norm. Qini \\ \midrule",
            r"\endfirsthead",
            r"\toprule World & Arm & Lift vs. behavior & Regret & Oracle capture & Text retention & Norm. Qini \\ \midrule",
            r"\endhead",
        ]
        for row in selected_rows:
            raw_arm = row["arm"]
            arm = next((name for key, name in labels.items() if raw_arm.startswith(key)), raw_arm)
            estimator = row["estimator"] if row["estimator"] != "direct" else "direct"
            arm = f"{arm} ({estimator})"
            lift = interval(row["delta_vs_behavior"], row["delta_vs_behavior_ci_low"],
                            row["delta_vs_behavior_ci_high"])
            regret = interval(row["policy_regret_vs_oracle"], row["regret_vs_oracle_ci_low"],
                              row["regret_vs_oracle_ci_high"])
            ratio_arm = {
                "Full-Text LLM Ceiling": "full-text/direct",
                "Bayes State Oracle": "oracle/direct",
            }.get(raw_arm, f"{raw_arm.split(' (', 1)[0]}/{row['estimator']}")

            def ratio_cell(column: str, name: str) -> str:
                value = row[column]
                if not value:
                    return "--"
                interval_value = ratio_intervals[(row["world"], ratio_arm, name)]
                estimate = float(value)
                if interval_value is None:
                    return f"{estimate:.3f} [n.e.]"
                return f"{estimate:.3f} [{interval_value[0]:.3f}, {interval_value[1]:.3f}]"

            capture = ratio_cell("oracle_capture_ratio", "capture")
            retention = ratio_cell("full_text_retention_ratio", "retention")
            qini = interval(row["normalized_qini_macro"], row["normalized_qini_ci_low"],
                            row["normalized_qini_ci_high"])
            lines.append(
                f"{row['world'].capitalize()} & {arm} & {lift} & {regret} & "
                f"{capture} & {retention} & {qini} " + "\\\\"
            )
        lines.extend((r"\bottomrule", r"\end{longtable}"))
        return lines

    ordered = sorted(rows, key=lambda item: (WORLD_ORDER.index(item["world"]), item["arm"]))
    main_worlds = {"medium", "strong", "temporal"}
    main_rows = [
        row for row in ordered
        if row["world"] in main_worlds
        and (
            row["arm"].startswith("gsur")
            or row["arm"].startswith("behavior-only") and row["estimator"] == "T-learner"
            or row["arm"].startswith("static-hard-facts") and row["estimator"] == "T-learner"
            or row["arm"] in ("Full-Text LLM Ceiling", "Bayes State Oracle")
        )
    ]
    main_lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Main Phase 1B results. Intervals are paired user-bootstrap 95\% intervals.}",
        r"\label{tab:main-results}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule World & Arm & Lift vs. behavior & Oracle capture & Text retention & Norm. Qini \\ \midrule",
    ]
    for row in main_rows:
        raw_arm = row["arm"]
        arm = next((name for key, name in labels.items() if raw_arm.startswith(key)), raw_arm)
        arm = f"{arm} ({row['estimator']})"
        lift = interval(row["delta_vs_behavior"], row["delta_vs_behavior_ci_low"],
                        row["delta_vs_behavior_ci_high"])
        capture = f"{float(row['oracle_capture_ratio']):.3f}" if row["oracle_capture_ratio"] else "--"
        retention = (
            f"{float(row['full_text_retention_ratio']):.3f}"
            if row["full_text_retention_ratio"] else "--"
        )
        qini = interval(row["normalized_qini_macro"], row["normalized_qini_ci_low"],
                        row["normalized_qini_ci_high"])
        main_lines.append(
            f"{row['world'].capitalize()} & {arm} & {lift} & {capture} & "
            f"{retention} & {qini} " + "\\\\"
        )
    main_lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    MAIN_TABLE.write_text("\n".join(main_lines) + "\n")

    appendix_rows = ordered
    appendix_caption = (
        "All Phase 1B estimates. Parentheses show paired user-bootstrap 95\\% intervals. "
        "Ratio intervals are recomputed from saved per-user values; n.e. means the "
        "denominator interval includes zero."
    )
    appendix_lines = table_lines(appendix_rows, appendix_caption, "tab:all-results")
    APPENDIX_TABLE.write_text("\n".join(appendix_lines) + "\n")


def build_cost_crossover(economics: dict) -> None:
    measured = economics["measured_gsur_evidence"]
    impressions = np.arange(1, 251)
    gsur_payload = measured["gsur_payload_tariff_cost_usd_per_user_month"]
    gsur_billed = measured["gsur_api_cost_usd_per_user_month"]
    full_payload = measured["full_text_payload_tariff_cost_usd_per_user_month"]
    full_billed = measured["full_text_api_cost_usd_per_user_month"]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(impressions, np.full_like(impressions, gsur_payload), label="GS-UR refresh, payload")
    ax.plot(impressions, np.full_like(impressions, gsur_billed), label="GS-UR refresh, billed")
    ax.plot(impressions, impressions * full_payload, label="Full-text, payload per impression")
    ax.plot(impressions, impressions * full_billed, label="Full-text, billed per impression")
    ax.set_yscale("log")
    ax.set_xlim(impressions.min(), impressions.max())
    ax.set_xlabel("Monthly ad impressions per user")
    ax.set_ylabel("Serving cost per user-month (USD, log scale)")
    ax.set_title("One state refresh versus per-impression full-text scoring")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig2_cost_crossover.pdf")
    plt.close(fig)


def build_breakeven_frontier(economics: dict, frontier: list[dict[str, str]]) -> None:
    assumptions = economics["assumptions"]
    consent = economics["consent_rate_for_cost_table"]
    contribution = next(
        float(row["contribution_fraction_assumed"])
        for row in frontier
        if row["world"] == "temporal"
        and row["estimator"] == "T-learner"
        and row["provider_type"] == "integrated_platform"
        and row["contribution_fraction_assumed"] == "0.5"
    )
    share = next(
        float(row["provider_revenue_share_assumed"])
        for row in frontier
        if row["world"] == "temporal"
        and row["estimator"] == "T-learner"
        and row["provider_type"] == "independent_provider"
        and row["contribution_fraction_assumed"] == "0.5"
        and row["provider_revenue_share_assumed"] == "0.3"
    )
    intent_rates = np.array(assumptions["actionable_conversation_rate"]["values"])
    impression_counts = np.array(assumptions["eligible_impressions"]["values"])
    measured = economics["measured_gsur_evidence"]
    profile_cost = measured["gsur_api_cost_usd_per_user_month"]
    assistant_cost = economics["integrated_platform"]["weighted_cost_usd_per_user_month"][
        "luna_cached_half"
    ]
    independent_cost = assistant_cost + next(
        value
        for value in assumptions["assistant_integration_cost"]["values_usd_per_user_month"]
        if value > 0
    )
    intent_grid, impression_grid = np.meshgrid(intent_rates, impression_counts)
    denominator = consent * intent_grid * impression_grid * contribution / 1000
    surfaces = (
        ("Profiling only", profile_cost, 1.0, (0.05, 0.10, 0.25)),
        ("Full assistant, integrated", assistant_cost, 1.0, (1, 3, 5, 10, 20)),
        ("Full assistant, independent partner", independent_cost, share,
         (5, 10, 20, 50)),
    )
    fig, axes = plt.subplots(len(surfaces), 1, figsize=(8, 9), layout="constrained")
    for ax, (title, cost, revenue_share, contour_values) in zip(axes, surfaces):
        required_ecpm = cost / (denominator * revenue_share)
        vmin = float(np.nanmin(required_ecpm))
        vmax = float(np.nanmax(required_ecpm))
        norm = LogNorm(vmin=vmin, vmax=vmax)
        image = ax.contourf(
            intent_rates, impression_counts, required_ecpm,
            levels=np.geomspace(vmin, vmax, 32), norm=norm,
        )
        levels = [value for value in contour_values if vmin < value < vmax]
        if levels:
            contours = ax.contour(
                intent_rates, impression_counts, required_ecpm,
                levels=levels, colors="white", linewidths=0.8,
            )
            ax.clabel(contours, fmt=lambda value: f"${value:g}", fontsize=8,
                      inline=True)
        ax.set_title(title)
        ax.set_xlabel("Actionable conversation rate")
        ax.set_ylabel("Eligible impressions per month")
        ticks = [value for value in contour_values if vmin <= value <= vmax]
        colorbar = fig.colorbar(image, ax=ax, ticks=ticks or None)
        colorbar.ax.tick_params(labelsize=8)
        if ticks:
            colorbar.set_ticklabels([f"${value:g}" for value in ticks])
    fig.suptitle(
        f"Break-even scenarios, consent={consent:.0%}, contribution={contribution:.0%}; "
        "assumed rates, not measured ad lift\nColors show log-scaled required eCPM (USD)"
    )
    fig.savefig(OUT / "fig3_breakeven_frontier.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = _json(MANIFEST)
    economics = _json(ECONOMICS)
    rows = _rows(SUMMARY)
    frontier = _rows(FRONTIER)
    build_uplift_and_qini(rows)
    build_results_table(rows, _ratio_intervals(manifest))
    build_cost_crossover(economics)
    build_breakeven_frontier(economics, frontier)


if __name__ == "__main__":
    main()
