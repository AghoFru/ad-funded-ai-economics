"""Paired exact-outcome policy evaluation for the GS-UR full-scale study."""

from __future__ import annotations

import concurrent.futures
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from threadpoolctl import threadpool_limits


def exact_policy_values(
    predictions: dict[str, dict[str, float]],
    potential_outcomes: dict[str, dict[str, dict[str, int]]],
) -> dict[str, float]:
    """Return per-user incremental outcomes for a one-ad policy with abstention."""
    if not predictions or set(predictions) != set(potential_outcomes):
        raise ValueError("prediction and potential-outcome user sets must match")
    values = {}
    for user_id, scores in predictions.items():
        outcomes = potential_outcomes[user_id]
        if not scores or set(scores) != set(outcomes):
            raise ValueError("each user must have matching nonempty ad scores and outcomes")
        if any(not np.isfinite(score) for score in scores.values()):
            raise ValueError("ad scores must be finite")
        for outcome in outcomes.values():
            if set(outcome) != {"y0", "y1"} or any(
                type(outcome[key]) is not int or outcome[key] not in (0, 1)
                for key in ("y0", "y1")
            ):
                raise ValueError("potential outcomes must contain binary y0 and y1")
        best_ad = min(scores, key=lambda ad_id: (-scores[ad_id], ad_id))
        values[user_id] = (
            outcomes[best_ad]["y1"] - outcomes[best_ad]["y0"]
            if scores[best_ad] > 0 else 0
        )
    return values


def paired_user_bootstrap(
    user_values: dict[str, dict[str, float]],
    baseline: str,
    draws: int = 10_000,
    seed: int = 117,
) -> dict:
    """Summarize paired policy values and percentile CIs by resampling users."""
    if baseline not in user_values or not user_values[baseline]:
        raise ValueError("baseline must have per-user values")
    users = tuple(user_values[baseline])
    if any(set(values) != set(users) for values in user_values.values()):
        raise ValueError("all arms must contain the same users")
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("draws and seed must be valid integers")
    names = tuple(user_values)
    matrix = np.asarray([[user_values[name][user] for user in users] for name in names])
    if not np.isfinite(matrix).all():
        raise ValueError("per-user policy values must be finite")
    rng = np.random.default_rng(seed)
    means = matrix.mean(axis=1)
    bootstrap_means = np.empty((len(names), draws), dtype=np.float64)
    for start in range(0, draws, 256):
        end = min(start + 256, draws)
        samples = rng.integers(0, len(users), size=(end - start, len(users)))
        bootstrap_means[:, start:end] = matrix[:, samples].mean(axis=2)
    results = {}
    base_index = names.index(baseline)
    for index, name in enumerate(names):
        delta = bootstrap_means[index] - bootstrap_means[base_index]
        results[name] = {
            "mean_per_user": float(means[index]),
            "delta_vs_baseline": float(means[index] - means[base_index]),
            "delta_ci95": [float(value) for value in np.quantile(delta, [0.025, 0.975])],
        }
    return {"users": len(users), "draws": draws, "seed": seed, "baseline": baseline,
            "arms": results}


def paired_qini_bootstrap(
    score_by_user: dict[str, dict[str, float]],
    effect_by_user: dict[str, dict[str, float]],
    draws: int = 10_000,
    seed: int = 117,
) -> dict:
    """Bootstrap paired users for macro AUUC, Qini, and normalized Qini."""
    if not score_by_user or set(score_by_user) != set(effect_by_user):
        raise ValueError("score and effect user sets must match and be nonempty")
    users = tuple(sorted(score_by_user))
    ads = tuple(sorted(score_by_user[users[0]]))
    if not ads or any(set(score_by_user[user]) != set(ads)
                      or set(effect_by_user[user]) != set(ads) for user in users):
        raise ValueError("all users must have matching nonempty ad scores and effects")
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("draws and seed must be valid integers")
    score = np.asarray([[score_by_user[user][ad] for user in users] for ad in ads])
    effect = np.asarray([[effect_by_user[user][ad] for user in users] for ad in ads])
    if not np.isfinite(score).all() or not np.isfinite(effect).all():
        raise ValueError("scores and effects must be finite")
    score_order = np.asarray([
        np.lexsort((np.asarray(users), -score[index])) for index in range(len(ads))
    ])
    oracle_order = np.asarray([
        np.lexsort((np.asarray(users), -effect[index])) for index in range(len(ads))
    ])

    def metrics(counts: np.ndarray) -> tuple[float, float, float, float | None]:
        ranked_counts = counts[score_order]
        oracle_counts = counts[oracle_order]
        ranked_effect = np.take_along_axis(effect, score_order, axis=1)
        oracle_effect = np.take_along_axis(effect, oracle_order, axis=1)
        ranked_before = np.cumsum(ranked_counts, axis=1) - ranked_counts
        oracle_before = np.cumsum(oracle_counts, axis=1) - oracle_counts
        ranked_weight = (ranked_counts * (len(users) - ranked_before - 0.5)
                         - ranked_counts * (ranked_counts - 1) / 2)
        oracle_weight = (oracle_counts * (len(users) - oracle_before - 0.5)
                         - oracle_counts * (oracle_counts - 1) / 2)
        auuc = np.mean(np.sum(ranked_effect * ranked_weight, axis=1) / len(users) ** 2)
        oracle_auuc = np.mean(
            np.sum(oracle_effect * oracle_weight, axis=1) / len(users) ** 2
        )
        mean_effect = np.mean(np.sum(effect * counts[None, :], axis=1) / len(users))
        oracle_mean_effect = mean_effect
        qini = auuc - mean_effect / 2
        oracle_qini = oracle_auuc - oracle_mean_effect / 2
        normalized = qini / oracle_qini if oracle_qini > 64 * np.finfo(float).eps else None
        return float(auuc), float(qini), float(oracle_qini), normalized

    observed = metrics(np.ones(len(users), dtype=np.int64))
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, 3), dtype=np.float64)
    normalized_samples = []
    undefined_normalized = 0
    for draw in range(draws):
        counts = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        values = metrics(counts)
        samples[draw] = values[:3]
        if values[3] is None:
            undefined_normalized += 1
        else:
            normalized_samples.append(values[3])
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "users": len(users), "ads": len(ads), "draws": draws, "seed": seed,
        "auuc_macro": observed[0], "auuc_ci95": intervals[:, 0].tolist(),
        "qini_macro": observed[1], "qini_ci95": intervals[:, 1].tolist(),
        "oracle_qini_macro": observed[2], "oracle_qini_ci95": intervals[:, 2].tolist(),
        "normalized_qini_macro": observed[3],
        "normalized_qini_ci95": (
            np.quantile(normalized_samples, [0.025, 0.975]).tolist()
            if normalized_samples else None
        ),
        "normalized_qini_undefined_draws": undefined_normalized,
    }


STAGE2_ARMS = ("behavior-only", "static-hard-facts", "shuffled", "gsur")


def exact_rows_by_user(exact: list[dict], world: str) -> dict:
    result = {}
    for row in exact:
        result.setdefault(row["user_id"], {})[row["ad_id"]] = {
            "y0": row[f"y0_{world}"], "y1": row[f"y1_{world}"]}
    return result


def oracle_scores(exact: list[dict], world: str) -> dict:
    result = {}
    for row in exact:
        result.setdefault(row["user_id"], {})[row["ad_id"]] = float(
            row[f"p1_{world}"] - row["p0"])
    return result


def fit_x_world(
    rows: list[dict], world: str, matrix: np.ndarray, seed: int,
    nuisance_fits: dict[int, tuple[object, dict]] | None = None,
    effect_fits: dict[int, tuple[object, dict]] | None = None,
    prediction_matrix: np.ndarray | None = None,
    include_effect_models: bool = False,
) -> dict:
    """Fit an X-learner, selecting nuisance and effect regularization on validation only."""
    split_ids = {split: [index for index, row in enumerate(rows)
                         if row["split"] == split]
                 for split in ("train", "validation", "test")}
    if any(not indices for indices in split_ids.values()):
        raise ValueError("train, validation, and test splits must be nonempty")
    train_by_arm = {arm: [i for i in split_ids["train"] if rows[i]["treatment"] == arm]
                    for arm in (0, 1)}
    valid_by_arm = {arm: [i for i in split_ids["validation"]
                          if rows[i]["treatment"] == arm] for arm in (0, 1)}
    if any(not train_by_arm[arm] or not valid_by_arm[arm] for arm in (0, 1)):
        raise ValueError("both randomized arms need training and validation rows")

    def outcomes(indices: list[int]) -> np.ndarray:
        return np.asarray([rows[index][f"y_{world}"] for index in indices])

    nuisance, selected_nuisance = {}, {}
    if nuisance_fits is not None and set(nuisance_fits) != {0, 1}:
        raise ValueError("shared nuisance fits must cover both treatment arms")
    for treatment in (0, 1):
        if nuisance_fits is not None:
            nuisance[treatment], selected_nuisance[treatment] = nuisance_fits[treatment]
            continue
        candidates = [
            ("logistic", {"C": C}, LogisticRegression(
                C=C, max_iter=500, random_state=seed)) for C in (.01, .1, 1, 10)
        ]
        candidates.extend((
            "hist_gradient_boosting",
            {"max_leaf_nodes": leaves, "l2_regularization": penalty},
            HistGradientBoostingClassifier(max_leaf_nodes=leaves,
                                           l2_regularization=penalty,
                                           random_state=seed),
        ) for leaves in (3, 7, 15) for penalty in (0.0, 1.0, 10.0))
        best = None
        for family, params, model in candidates:
            model.fit(matrix[train_by_arm[treatment]], outcomes(train_by_arm[treatment]))
            probability = model.predict_proba(matrix[valid_by_arm[treatment]])[:, 1]
            score = log_loss(outcomes(valid_by_arm[treatment]), probability, labels=[0, 1])
            if best is None or score < best[0]:
                best = (score, family, params, model)
        nuisance[treatment] = best[3]
        selected_nuisance[treatment] = {
            "family": best[1], "params": best[2], "validation_log_loss": best[0]}

    def predict_mu(treatment: int, indices: list[int]) -> np.ndarray:
        return nuisance[treatment].predict_proba(matrix[indices])[:, 1]

    train_treated, train_control = train_by_arm[1], train_by_arm[0]
    valid_treated, valid_control = valid_by_arm[1], valid_by_arm[0]
    tau_train = {
        0: outcomes(train_treated) - predict_mu(0, train_treated),
        1: predict_mu(1, train_control) - outcomes(train_control),
    }
    tau_valid = {
        0: outcomes(valid_treated) - predict_mu(0, valid_treated),
        1: predict_mu(1, valid_control) - outcomes(valid_control),
    }
    tau_train_ids = {0: train_treated, 1: train_control}
    tau_valid_ids = {0: valid_treated, 1: valid_control}
    effect_models, effect_validation_mse, selected_effect = {}, {}, {}
    if effect_fits is not None and set(effect_fits) != {0, 1}:
        raise ValueError("shared effect fits must cover both components")
    for component in (0, 1):
        if effect_fits is not None:
            model, selected = effect_fits[component]
            best = (selected["validation_mse"], selected["family"],
                    selected["params"], model)
        else:
            candidates = [
                ("ridge", {"alpha": alpha}, Ridge(alpha=alpha))
                for alpha in (.01, .1, 1, 10)
            ]
            candidates.extend((
                "hist_gradient_boosting",
                {"max_leaf_nodes": leaves, "l2_regularization": penalty},
                HistGradientBoostingRegressor(max_leaf_nodes=leaves,
                                              l2_regularization=penalty,
                                              random_state=seed),
            ) for leaves in (3, 7, 15) for penalty in (0.0, 1.0, 10.0))
            best = None
            for family, params, model in candidates:
                model.fit(matrix[tau_train_ids[component]], tau_train[component])
                prediction = model.predict(matrix[tau_valid_ids[component]])
                score = mean_squared_error(tau_valid[component], prediction)
                if best is None or score < best[0]:
                    best = (score, family, params, model)
        effect_validation_mse[component] = best[0]
        selected_effect[component] = {"family": best[1], "params": best[2]}
        effect_models[component] = best[3]

    test = split_ids["test"]
    test_matrix = matrix if prediction_matrix is None else prediction_matrix
    tau = .5 * (effect_models[0].predict(test_matrix[test])
                + effect_models[1].predict(test_matrix[test]))
    observed_y = outcomes(test)
    test_treatment = np.asarray([rows[index]["treatment"] for index in test])
    probability0 = nuisance[0].predict_proba(test_matrix[test])[:, 1]
    probability1 = nuisance[1].predict_proba(test_matrix[test])[:, 1]
    observed_probability = np.where(test_treatment == 1, probability1, probability0)
    grouped = {}
    for index, estimate in zip(test, tau, strict=True):
        row = rows[index]
        grouped.setdefault(row["user_id"], {})[row["ad_id"]] = float(estimate)
    sample = test_matrix[test[:1]]
    with threadpool_limits(limits=1):
        for _ in range(20):
            for model in effect_models.values():
                model.predict(sample)
        durations = []
        for _ in range(1000):
            started = time.perf_counter()
            effect_models[0].predict(sample)
            effect_models[1].predict(sample)
            durations.append((time.perf_counter() - started) * 1000)
    result = {
        "estimator": "X-learner", "selected_nuisance_models": selected_nuisance,
        "selected_effect_models": selected_effect,
        "effect_validation_mse": effect_validation_mse,
        "test_log_loss": log_loss(observed_y, observed_probability, labels=[0, 1]),
        "test_auc": roc_auc_score(observed_y, observed_probability),
        "test_users": len(grouped),
        "single_impression_latency_ms": {
            "mean": float(np.mean(durations)),
            "p95": float(np.percentile(durations, 95)),
        },
        "test_tau_scores": grouped,
    }
    if include_effect_models:
        result["effect_models"] = effect_models
    return result


def _limit_stage2_worker_threads() -> None:
    threadpool_limits(limits=1)


def _fit_stage2_job(args: tuple) -> list[tuple[str, str, int, dict, dict]]:
    phase1a, rows, exact, matrix, world, arm, seed = args
    data_rows = rows["standard"]
    with threadpool_limits(limits=1):
        t_fit = phase1a.fit_world(
            data_rows, exact, world, matrix[arm], seed, include_predictions=True,
            include_nuisance_models=True)
        nuisance_fits = {
            treatment: (t_fit["nuisance_models"][treatment],
                        {**t_fit["selected_models"][treatment],
                         "validation_log_loss":
                             t_fit["validation_log_loss"][treatment]})
            for treatment in (0, 1)
        }
        x_fit = fit_x_world(data_rows, world, matrix[arm], seed, nuisance_fits,
                            include_effect_models=(arm == "gsur"))
        results = [(world, arm, seed, t_fit, x_fit)]
        if arm == "gsur":
            effect_fits = {
                component: (
                    x_fit["effect_models"][component],
                    {"family": x_fit["selected_effect_models"][component]["family"],
                     "params": x_fit["selected_effect_models"][component]["params"],
                     "validation_mse": x_fit["effect_validation_mse"][component]},
                )
                for component in (0, 1)
            }
            shuffled_t = phase1a.fit_world(
                rows["shuffled"], exact, world, matrix["gsur"], seed,
                include_predictions=True, nuisance_fits=nuisance_fits,
                prediction_matrix=matrix["shuffled"])
            shuffled_x = fit_x_world(
                rows["shuffled"], world, matrix["gsur"], seed, nuisance_fits,
                effect_fits=effect_fits, prediction_matrix=matrix["shuffled"])
            results.append((world, "shuffled", seed, shuffled_t, shuffled_x))
        t_fit.pop("nuisance_models")
        x_fit.pop("effect_models", None)
        for _, _, _, shuffled_t, shuffled_x in results[1:]:
            shuffled_t.pop("nuisance_models", None)
        return results


def _average_user_values(values_by_seed: dict[int, dict[str, float]]) -> dict[str, float]:
    seeds = tuple(values_by_seed)
    users = tuple(values_by_seed[seeds[0]])
    if any(set(values_by_seed[seed]) != set(users) for seed in seeds):
        raise ValueError("fit seeds must evaluate the same users")
    return {user: float(np.mean([values_by_seed[seed][user] for seed in seeds]))
            for user in users}


def _mean_scores(values: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    if not values:
        raise ValueError("at least one prediction set is required")
    users = tuple(values[0])
    ads = tuple(values[0][users[0]])
    if any(set(scores) != set(users) or any(set(scores[user]) != set(ads) for user in users)
           for scores in values):
        raise ValueError("prediction sets must cover identical users and ads")
    return {user: {ad: float(np.mean([scores[user][ad] for scores in values]))
                   for ad in ads} for user in users}


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if abs(denominator) > 1e-12 else None


def run_analysis(
    users: list[dict], profiles: list[dict], facts: list[dict], full_text: list[dict],
    phase1a, shuffled_test_inputs, split_sizes: tuple[int, int, int],
    fit_seeds: tuple[int, ...], worlds: tuple[str, ...], bootstrap_draws: int,
    stage2_workers: int | None = None,
) -> tuple[list[dict], dict, list[dict]]:
    if (len(users) != sum(split_sizes) or not fit_seeds or not worlds
            or any(world not in phase1a.WORLDS for world in worlds)
            or len(set(fit_seeds)) != len(fit_seeds)
            or type(bootstrap_draws) is not int or bootstrap_draws < 1
            or any(len(values) != len(users) for values in (profiles, facts, full_text))):
        raise ValueError("user, profile, fact, and text inputs must align with nonempty settings")
    rows, exact = phase1a.build_rows(users, profiles, split_sizes=split_sizes)
    fact_by_id = {record["user_id"]: set(record["categories"]) for record in facts}
    if set(fact_by_id) != {user["user_id"] for user in users}:
        raise ValueError("static fact profiles must cover each user exactly once")
    for row in rows:
        row["hard_fact_match"] = float(row["category"] in fact_by_id[row["user_id"]])
    cosine = phase1a.fit_text_similarity(users, rows)
    shuffled_rows, shuffled_cosine = shuffled_test_inputs(
        users, profiles, rows, cosine, seed=29, split_sizes=split_sizes)
    matrices = {
        "behavior-only": phase1a.feature_matrix(rows, cosine, "behavior-only"),
        "static-hard-facts": phase1a.feature_matrix(rows, cosine, "static-hard-facts"),
        "gsur": phase1a.feature_matrix(rows, cosine, "gsur"),
        "shuffled": phase1a.feature_matrix(shuffled_rows, shuffled_cosine, "gsur"),
    }
    test_ids = {row["user_id"] for row in rows if row["split"] == "test"}
    full_text_by_user = {record["user_id"]: record["scores"] for record in full_text}
    if set(full_text_by_user) != {user["user_id"] for user in users}:
        raise ValueError("full-text scores must cover each user exactly once")

    jobs = [(phase1a, {"standard": rows, "shuffled": shuffled_rows}, exact,
             matrices, world, arm, seed)
            for world in worlds for arm in STAGE2_ARMS if arm != "shuffled"
            for seed in fit_seeds]
    worker_count = min(stage2_workers or (os.cpu_count() or 1), len(jobs))
    if not 1 <= worker_count <= len(jobs):
        raise ValueError("Stage 2 worker count must be between 1 and the job count")
    fits = {}
    with threadpool_limits(limits=1):
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=worker_count, initializer=_limit_stage2_worker_threads) as pool:
            futures = [pool.submit(_fit_stage2_job, job) for job in jobs]
            for future in concurrent.futures.as_completed(futures):
                for world, arm, seed, t_fit, x_fit in future.result():
                    fits[(world, arm, seed)] = (t_fit, x_fit)

    all_model_details, summary, score_records = {}, [], []
    for world in worlds:
        exact_test = {user: values for user, values in
                      exact_rows_by_user(exact, world).items() if user in test_ids}
        model_keys = [f"{arm}/{estimator}" for arm in STAGE2_ARMS
                      for estimator in ("T-learner", "X-learner")]
        seed_values = {key: {} for key in model_keys}
        seed_scores = {key: {} for key in model_keys}
        details = {}
        for arm in STAGE2_ARMS:
            for seed in fit_seeds:
                t_fit, x_fit = fits[(world, arm, seed)]
                for estimator, fitted in (("T-learner", t_fit), ("X-learner", x_fit)):
                    key = f"{arm}/{estimator}"
                    scores = fitted.pop("test_tau_scores")
                    seed_scores[key][seed] = scores
                    seed_values[key][seed] = exact_policy_values(
                        scores, exact_test)
                    details[f"{key}/{seed}"] = fitted
                    score_records.append({"world": world, "arm": arm,
                                          "estimator": estimator, "seed": seed,
                                          "scores": scores})
        text_scores = {user: full_text_by_user[user] for user in test_ids}
        text_values = exact_policy_values(text_scores, exact_test)
        gold_scores = {user: scores for user, scores in
                       oracle_scores(exact, world).items() if user in test_ids}
        gold_values = exact_policy_values(gold_scores, exact_test)
        combined_scores = {key: _mean_scores([
            seed_scores[key][seed] for seed in fit_seeds]) for key in model_keys}
        combined_scores.update({"full-text/direct": text_scores,
                                "oracle/direct": gold_scores})
        combined_values = {key: _average_user_values(seed_values[key])
                           for key in model_keys}
        combined_values.update({"full-text/direct": text_values,
                                "oracle/direct": gold_values})
        behavior_t, shuffle_t = "behavior-only/T-learner", "shuffled/T-learner"
        behavior_x, shuffle_x = "behavior-only/X-learner", "shuffled/X-learner"
        bootstraps = {}
        for estimator, behavior_key, shuffle_key in (
            ("T-learner", behavior_t, shuffle_t), ("X-learner", behavior_x, shuffle_x),
        ):
            values = {key: value for key, value in combined_values.items()
                      if key.endswith(estimator)}
            values.update({"full-text/direct": text_values,
                           "oracle/direct": gold_values})
            bootstraps[estimator] = {
                "behavior": paired_user_bootstrap(
                    values, behavior_key, bootstrap_draws, seed=117),
                "shuffled": paired_user_bootstrap(
                    values, shuffle_key, bootstrap_draws, seed=117),
                "oracle": paired_user_bootstrap(
                    values, "oracle/direct", bootstrap_draws, seed=117),
            }
        effects = {}
        for row in exact:
            if row["user_id"] in test_ids:
                effects.setdefault(row["user_id"], {})[row["ad_id"]] = (
                    row[f"p1_{world}"] - row["p0"])
        qini = {arm: paired_qini_bootstrap(scores, effects, bootstrap_draws, seed=117)
                for arm, scores in combined_scores.items()}
        labels = {key: f"{arm} ({estimator})" for arm in STAGE2_ARMS
                  for key, estimator in ((f"{arm}/T-learner", "T-learner"),
                                         (f"{arm}/X-learner", "X-learner"))}
        labels.update({"full-text/direct": "Full-Text LLM Ceiling",
                       "oracle/direct": "Bayes State Oracle"})
        full_text_lift = float(np.mean(list(text_values.values())))
        oracle_lift = float(np.mean(list(gold_values.values())))
        for key, display in labels.items():
            estimator = key.rsplit("/", 1)[-1]
            estimator_group = "X-learner" if estimator == "X-learner" else "T-learner"
            baseline_key = behavior_x if estimator_group == "X-learner" else behavior_t
            policy = bootstraps[estimator_group]["behavior"]["arms"][key]
            shuffled = bootstraps[estimator_group]["shuffled"]["arms"][key]
            oracle = bootstraps[estimator_group]["oracle"]["arms"][key]
            regret_ci = [-oracle["delta_ci95"][1], -oracle["delta_ci95"][0]]
            qini_row = qini[key]
            policy_lift = float(np.mean(list(combined_values[key].values())))
            baseline_lift = float(np.mean(list(combined_values[baseline_key].values())))
            summary.append({
                "world": world, "arm": display, "estimator": estimator,
                "policy_lift_per_user": policy_lift,
                "delta_vs_behavior": policy["delta_vs_baseline"],
                "delta_vs_behavior_ci_low": policy["delta_ci95"][0],
                "delta_vs_behavior_ci_high": policy["delta_ci95"][1],
                "delta_vs_shuffled": shuffled["delta_vs_baseline"],
                "delta_vs_shuffled_ci_low": shuffled["delta_ci95"][0],
                "delta_vs_shuffled_ci_high": shuffled["delta_ci95"][1],
                "policy_regret_vs_oracle": -oracle["delta_vs_baseline"],
                "regret_vs_oracle_ci_low": regret_ci[0],
                "regret_vs_oracle_ci_high": regret_ci[1],
                "oracle_capture_ratio": _ratio(
                    policy_lift - baseline_lift, oracle_lift - baseline_lift),
                "full_text_retention_ratio": _ratio(
                    policy_lift - baseline_lift, full_text_lift - baseline_lift),
                "auuc_macro": qini_row["auuc_macro"],
                "auuc_ci_low": qini_row["auuc_ci95"][0],
                "auuc_ci_high": qini_row["auuc_ci95"][1],
                "qini_macro": qini_row["qini_macro"],
                "qini_ci_low": qini_row["qini_ci95"][0],
                "qini_ci_high": qini_row["qini_ci95"][1],
                "normalized_qini_macro": qini_row["normalized_qini_macro"],
                "normalized_qini_ci_low": (
                    qini_row["normalized_qini_ci95"][0]
                    if qini_row["normalized_qini_ci95"] else None),
                "normalized_qini_ci_high": (
                    qini_row["normalized_qini_ci95"][1]
                    if qini_row["normalized_qini_ci95"] else None),
            })
        all_model_details[world] = {
            "stage2_models": details,
            "paired_policy_bootstraps": bootstraps,
            "qini_bootstrap": qini,
        }
    return summary, all_model_details, score_records
