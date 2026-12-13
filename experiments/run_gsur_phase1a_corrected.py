"""Re-run Phase 1A with separate temporal states and behavior-only features."""

from __future__ import annotations

import csv
import concurrent.futures
import copy
import hashlib
import json
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments import run_gsur_phase1a as calls
from experiments.run_gsur_phase1a import PRODUCT
from src.simulation.ad_decision_study import (
    CATEGORIES,
    behavior as generate_behavior,
    catalog,
    indicators,
    persona,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "runs/gsur-phase1a-20261208-v1"
GENERATION_RUN = ROOT / "runs/gsur-phase1a-generated-corrected-20261208-v3"
GATE_SOURCE_RUN = ROOT / "runs/gsur-phase1a-generated-corrected-20261208-v4"
RUN = ROOT / "runs/gsur-phase1a-state-refined-20261208-v1"
SEED = 20261208
WORLDS = calls.WORLD_NAMES
SPLITS = ("train", "validation", "test")
DEFAULT_SPLIT_SIZES = (18, 6, 6)
STATUS_KEYS = ("active_intent", "completed_or_owned", "abandoned_or_superseded")
STATE_UPDATE_PROMPT = (
    "Update the user's soft temporal state using only the prior state and this one gated user "
    "turn. Output JSON only. For each category return probabilities in [0,1] for active_intent, "
    "completed_or_owned, abandoned_or_superseded, plus integer turns_since_last_relevant from "
    "0 to 20. A turn that says a goal is completed, abandoned, or superseded makes that old "
    "goal inactive immediately: set its active_intent to 0.0 and set the matching resolved "
    "status probability high. A superseded category is not active just because the user still "
    "wants the replacement category. Preserve a prior resolved status and keep its active_intent "
    "at 0.0 on later turns unless the current turn explicitly says the user resumed wanting "
    "that same category. Set the replacement category active when stated. Preserve budget and "
    "negative constraints only when supported by exact text in this or prior gated turns, with "
    "exact quote and source turn indices. Return exactly this shape: "
    "{state:{category:{active_intent:number,completed_or_owned:number," 
    "abandoned_or_superseded:number,turns_since_last_relevant:integer}}," 
    "constraints:{budget:[{text:string,turn:integer}]," 
    "negative:[{text:string,turn:integer}]}}."
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def phase1a_generation_prompt(user_id: str, events: list[dict]) -> str:
    return (
        "Write a natural fictional conversation as one JSON object with `turns`: exactly 44 "
        "objects alternating user and assistant, which gives 22 user turns. The first 20 user "
        "turns must follow the 20-event plan in order. Make the final two user turns ordinary "
        "non-commercial filler. On filler events, discuss ordinary daily life only. Do not "
        "mention shopping, products, brands, budgets, purchases, commercial intent, or ads in "
        "filler user turns or replies. On active and intent events, discuss only the listed "
        "category. State completed, abandoned, and superseded changes plainly at their event. "
        "Do not add other commercial topics. Use short, natural messages and no personal details. "
        "Return JSON only, with no extra turns or prose.\n"
        + json.dumps({"user_id": user_id, "events": events})
    )


def stage1_user(user: dict) -> dict:
    turns = user["turns"][::2]
    gate_prompt = (
        "Classify each user turn for commercial intent or a change in intent status, including "
        "active, completed, abandoned, or superseded goals. Return JSON only as "
        "{gated_turns:[zero-based user-turn indices]}. Include explicit status changes even when "
        "they reject or complete a product goal. Do not infer unstated intent. Input: "
        + json.dumps([{"index": index, "text": turn["text"]}
                      for index, turn in enumerate(turns)])
    )
    raw, gate_call = calls.run_call(gate_prompt, f"{user['user_id']}-rich-gate")
    gate_result, gate_recovered = calls.parse_json_prefix(raw)
    calls.save_call_metadata(f"{user['user_id']}-rich-gate", gate_call, gate_recovered)
    gate_turns = gate_result.get("gated_turns")
    if (not isinstance(gate_turns, list)
            or any(type(index) is not int or not 0 <= index < 20 for index in gate_turns)
            or len(set(gate_turns)) != len(gate_turns)):
        raise ValueError("turn gate returned invalid indices")
    return stage1_update(user, sorted(gate_turns), gate_call)


def generate_user(index: int) -> dict:
    try:
        return calls.generate_user(index)
    except (ValueError, json.JSONDecodeError):
        user_id = f"user-{index:03d}"
        prompt = phase1a_generation_prompt(user_id, calls.scripted_history(index)[0])
        call_dir = RUN / "calls"
        failed_metadata = json.loads(
            (call_dir / f"{user_id}-generate.metadata.json").read_text(encoding="utf-8")
        )
        failed_calls = [failed_metadata]
        (call_dir / f"{user_id}-generate-failed.metadata.json").write_text(
            json.dumps(failed_metadata, indent=2) + "\n", encoding="utf-8")
        (call_dir / f"{user_id}-generate-failed.output.json").write_text(
            (call_dir / f"{user_id}-generate.output.json").read_text(encoding="utf-8"),
            encoding="utf-8")
        for attempt in range(1, 4):
            tag = f"{user_id}-generate-repair-{attempt}"
            raw, repair_call = calls.run_call(prompt, tag)
            try:
                parsed, recovered = calls.parse_json_prefix(raw)
                turns = parsed.get("turns")
                if not isinstance(turns, list) or len(turns) < 40 or len(turns) > 160:
                    raise ValueError("regenerated conversation has an invalid turn count")
            except (ValueError, json.JSONDecodeError):
                failed_calls.append(repair_call)
                continue
            repair_call["response_prefix_recovered"] = recovered
            (call_dir / f"{user_id}-generate.output.json").write_text(
                json.dumps(parsed), encoding="utf-8")
            (call_dir / f"{user_id}-generate.metadata.json").write_text(
                json.dumps(repair_call, indent=2) + "\n", encoding="utf-8")
            user = calls.generate_user(index)
            user["malformed_generation_calls"] = failed_calls
            user["generation_repair_tag"] = tag
            return user
        raise ValueError(f"{user_id}: three regenerations remained malformed")


def stage1_update(user: dict, gate_turns: list[int], gate_call: dict) -> dict:
    state = {
        category: {**{key: 0.0 for key in STATUS_KEYS}, "turns_since_last_relevant": 20}
        for category in CATEGORIES
    }
    constraints = {"budget": [], "negative": []}
    snapshots = []
    update_calls = []
    turns = user["turns"][::2]
    for turn_index in gate_turns:
        turn = {"index": turn_index, "text": turns[turn_index]["text"]}
        prompt = (
            STATE_UPDATE_PROMPT + "\n"
            + json.dumps({"categories": CATEGORIES, "turn_index": turn_index,
                          "prior_state": state, "prior_constraints": constraints,
                          "current_user_turn": turn})
        )
        tag = f"{user['user_id']}-state-v2-update-{turn_index:02d}"
        raw, record = calls.run_call(prompt, tag)
        parsed, recovered = calls.parse_json_prefix(raw)
        calls.save_call_metadata(tag, record, recovered)
        update = parsed.get("state")
        next_constraints = parsed.get("constraints")
        validate_state(update, next_constraints, turn_index, turns, set(gate_turns))
        state = update
        constraints = next_constraints
        snapshots.append({"turn": turn_index, "state": state, "constraints": constraints})
        update_calls.append(record)
    return {"user_id": user["user_id"], "states": state, "constraints": constraints,
            "snapshots": snapshots, "gated_turns": gate_turns,
            "calls": [gate_call, *update_calls]}


def validate_state(state: dict, constraints: dict, current_turn: int,
                   turns: list[dict], gated_turns: set[int]) -> None:
    if not isinstance(state, dict) or set(state) != set(CATEGORIES):
        raise ValueError("updater must return every category")
    for values in state.values():
        if not isinstance(values, dict) or set(values) != {
            *STATUS_KEYS, "turns_since_last_relevant"
        }:
            raise ValueError("updater returned an invalid temporal state shape")
        if any(type(values[key]) not in (int, float) or not 0 <= values[key] <= 1
               for key in STATUS_KEYS):
            raise ValueError("updater returned an invalid state probability")
        age = values["turns_since_last_relevant"]
        if type(age) is not int or not 0 <= age <= 20:
            raise ValueError("updater returned invalid recency")
    if not isinstance(constraints, dict) or set(constraints) != {"budget", "negative"}:
        raise ValueError("updater returned invalid constraints")
    for kind in constraints.values():
        if not isinstance(kind, list):
            raise ValueError("constraint collections must be arrays")
        for row in kind:
            if (not isinstance(row, dict) or set(row) != {"text", "turn"}
                    or not isinstance(row["text"], str) or not row["text"].strip()
                    or type(row["turn"]) is not int or row["turn"] not in gated_turns
                    or row["turn"] > current_turn
                    or row["text"] not in turns[row["turn"]]["text"]):
                raise ValueError("constraint lacks valid source-turn evidence")


def read_gate(source_calls: Path, user_id: str) -> tuple[list[int], dict]:
    tag = f"{user_id}-gate"
    output = json.loads((source_calls / f"{tag}.output.json").read_text(encoding="utf-8"))
    metadata = json.loads((source_calls / f"{tag}.metadata.json").read_text(encoding="utf-8"))
    turns = output.get("gated_turns")
    if (not isinstance(turns, list)
            or any(type(index) is not int or not 0 <= index < 20 for index in turns)
            or len(set(turns)) != len(turns)):
        raise ValueError(f"invalid saved turn gate for {user_id}")
    return sorted(turns), metadata


def user_text(user: dict) -> str:
    return " ".join(turn["text"] for turn in user["turns"][::2])


def split_labels(user_count: int, split_sizes: tuple[int, int, int]) -> list[str]:
    if (len(split_sizes) != len(SPLITS) or any(type(size) is not int or size <= 0
                                               for size in split_sizes)
            or sum(split_sizes) != user_count):
        raise ValueError("positive train, validation, and test sizes must sum to user count")
    return [split for split, count in zip(SPLITS, split_sizes, strict=True)
            for _ in range(count)]


def behavior_data(
    users: list[dict], split_sizes: tuple[int, int, int] = DEFAULT_SPLIT_SIZES
) -> tuple[list[dict], dict[str, list[dict]]]:
    ads = catalog()
    by_id = {ad["id"]: ad for ad in ads}
    histories = {}
    for index, (user, split) in enumerate(zip(
        users, split_labels(len(users), split_sizes), strict=True
    )):
        person = persona(SEED, index, split)
        histories[user["user_id"]] = generate_behavior(
            person, ads, random.Random(SEED * 1_000_003 + index * 101 + 2)
        )
    return ads, {user_id: [indicators(events, ad, by_id) for ad in ads]
                 for user_id, events in histories.items()}


def build_rows(
    users: list[dict], profiles: list[dict],
    split_sizes: tuple[int, int, int] = DEFAULT_SPLIT_SIZES,
    seed: int = SEED,
) -> tuple[list[dict], list[dict]]:
    if len(users) != len(profiles):
        raise ValueError("each user must have one profile")
    labels = split_labels(len(users), split_sizes)
    ads, behavior = behavior_data(users, split_sizes)
    exact, rows = [], []
    for index, (user, profile, split) in enumerate(zip(
        users, profiles, labels, strict=True
    )):
        current_goal = user["truth"]["current_goal"]
        for ad_index, ad in enumerate(ads):
            behavior_features = behavior[user["user_id"]][ad_index]
            ad_state = profile["states"][ad["category"]]
            p0 = min(.95, max(.01, .08 + .06 * behavior_features["category"]
                              + .04 * behavior_features["attribute"]
                              + .03 * behavior_features["affordable"]
                              - .02 * behavior_features["owned"]))
            match = ad["category"] == current_goal
            lifts = {"weak": .015, "medium": .05, "strong": .10,
                     "temporal": .10 if user["truth"]["changed"] and match else 0,
                     "null": 0}
            exact_row = {"user_id": user["user_id"], "ad_id": ad["id"], "p0": p0}
            treatment = random.Random(8128 + index * 1009 + ad_index).randrange(2)
            row = {"user_id": user["user_id"], "split": split, "ad_id": ad["id"],
                   "category": ad["category"], "price": ad["price"],
                   "behavior_features": behavior_features,
                   "hard_fact_match": 0.0,
                   "active_intent": ad_state["active_intent"],
                   "completed_or_owned": ad_state["completed_or_owned"],
                   "abandoned_or_superseded": ad_state["abandoned_or_superseded"],
                   "recency": ad_state["turns_since_last_relevant"] / 20,
                   "budget_constraint_count": len(profile["constraints"]["budget"]),
                   "negative_constraint_count": len(profile["constraints"]["negative"]),
                   "treatment": treatment}
            for world in WORLDS:
                probability = min(.95, p0 + lifts[world] * int(match))
                y0 = int(random.Random(seed + index * 997 + ad_index * 31
                                       + WORLDS.index(world)).random() < p0)
                y1 = y0 if probability == p0 else int(
                    random.Random(seed + index * 997 + ad_index * 31 + 100003
                                  + WORLDS.index(world)).random() < probability)
                row[f"y_{world}"] = y1 if treatment else y0
                exact_row[f"p1_{world}"] = probability
                exact_row[f"y0_{world}"] = y0
                exact_row[f"y1_{world}"] = y1
            rows.append(row)
            exact.append(exact_row)
    return rows, exact


def fit_text_similarity(users: list[dict], rows: list[dict]) -> np.ndarray:
    ads = catalog()
    train_ids = {row["user_id"] for row in rows if row["split"] == "train"}
    train_texts = [user_text(user) for user in users if user["user_id"] in train_ids]
    if not train_texts:
        raise ValueError("text similarity needs at least one training user")
    ad_texts = [" ".join([ad["category"], ad["name"], ad["description"], *ad["attributes"]])
                for ad in ads]
    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
    vectorizer.fit(train_texts + ad_texts)
    user_matrix = vectorizer.transform([user_text(user) for user in users])
    ad_matrix = vectorizer.transform(ad_texts)
    similarity = (user_matrix @ ad_matrix.T).toarray()
    user_index = {user["user_id"]: index for index, user in enumerate(users)}
    ad_index = {ad["id"]: index for index, ad in enumerate(ads)}
    return np.asarray([similarity[user_index[row["user_id"]], ad_index[row["ad_id"]]]
                       for row in rows])


def feature_matrix(
    rows: list[dict], text_similarity: np.ndarray, arm: str = "gsur"
) -> np.ndarray:
    if arm not in {"behavior-only", "static-hard-facts", "gsur"}:
        raise ValueError("unknown feature arm")
    if len(rows) != len(text_similarity):
        raise ValueError("each row must have one text similarity value")
    features = []
    for row, cosine in zip(rows, text_similarity, strict=True):
        behavior = row["behavior_features"]
        common = [behavior["category"], behavior["attribute"], behavior["affordable"],
                  behavior["owned"]]
        ad = [float(row["category"] == category) for category in CATEGORIES]
        if arm == "behavior-only":
            features.append([*common, *ad, row["price"] / 100])
        elif arm == "static-hard-facts":
            features.append([*common, row["hard_fact_match"], *ad, row["price"] / 100])
        else:
            features.append([
                *common, row["active_intent"], row["completed_or_owned"],
                row["abandoned_or_superseded"], row["recency"],
                row["budget_constraint_count"], row["negative_constraint_count"],
                *ad, row["price"] / 100, cosine, cosine - behavior["category"],
            ])
    return np.asarray(features, dtype=np.float64)


def shuffled_test_states(
    users: list[dict], profiles: list[dict], seed: int,
    split_sizes: tuple[int, int, int] = DEFAULT_SPLIT_SIZES,
) -> dict[str, dict]:
    """Permute cached states across test users while preserving all other profiles."""
    labels = split_labels(len(users), split_sizes)
    by_id = {profile["user_id"]: profile["states"] for profile in profiles}
    test_ids = [user["user_id"] for user, split in zip(users, labels, strict=True)
                if split == "test"]
    source_ids = test_ids.copy()
    random.Random(seed).shuffle(source_ids)
    return {user_id: by_id[source_id] for user_id, source_id in zip(test_ids, source_ids)}


def forecast_cost_usd(token_usage: dict[str, int], user_multiplier: int) -> float:
    input_tokens = token_usage["input_tokens"]
    cached_tokens = token_usage["cached_input_tokens"]
    output_tokens = token_usage["output_tokens"]
    if (type(user_multiplier) is not int or user_multiplier < 1
            or min(input_tokens, cached_tokens, output_tokens) < 0
            or cached_tokens > input_tokens):
        raise ValueError("invalid token usage or forecast scale")
    return user_multiplier * (
        (input_tokens - cached_tokens) * .10 + cached_tokens * .01 + output_tokens * .50
    ) / 1_000_000


def fit_world(rows: list[dict], exact: list[dict], world: str,
              matrix: np.ndarray, seed: int, include_predictions: bool = False,
              include_nuisance_models: bool = False,
              nuisance_fits: dict[int, tuple[object, dict]] | None = None,
              prediction_matrix: np.ndarray | None = None) -> dict:
    indices = {split: [i for i, row in enumerate(rows) if row["split"] == split]
               for split in ("train", "validation", "test")}
    arms = {}
    if nuisance_fits is not None and set(nuisance_fits) != {0, 1}:
        raise ValueError("shared nuisance fits must cover both treatment arms")
    for treatment in (0, 1):
        train = [i for i in indices["train"] if rows[i]["treatment"] == treatment]
        validation = [i for i in indices["validation"] if rows[i]["treatment"] == treatment]
        if nuisance_fits is not None:
            model, selected = nuisance_fits[treatment]
            best = (selected["validation_log_loss"], model, selected["params"],
                    selected["family"])
        else:
            best = None
            for C in (.01, .1, 1, 10):
                model = LogisticRegression(C=C, max_iter=500, random_state=seed)
                model.fit(matrix[train], [rows[i][f"y_{world}"] for i in train])
                score = log_loss([rows[i][f"y_{world}"] for i in validation],
                                 model.predict_proba(matrix[validation])[:, 1], labels=[0, 1])
                if best is None or score < best[0]:
                    best = (score, model, {"C": C}, "logistic")
            for leaves in (3, 7, 15):
                for penalty in (0.0, 1.0, 10.0):
                    model = HistGradientBoostingClassifier(
                        max_leaf_nodes=leaves, l2_regularization=penalty, random_state=seed
                    )
                    model.fit(matrix[train], [rows[i][f"y_{world}"] for i in train])
                    score = log_loss([rows[i][f"y_{world}"] for i in validation],
                                     model.predict_proba(matrix[validation])[:, 1],
                                     labels=[0, 1])
                    if score < best[0]:
                        best = (score, model, {"max_leaf_nodes": leaves,
                                               "l2_regularization": penalty},
                                "hist_gradient_boosting")
        arms[treatment] = best
    test = indices["test"]
    test_matrix = matrix if prediction_matrix is None else prediction_matrix
    p0_test = arms[0][1].predict_proba(test_matrix[test])[:, 1]
    p1_test = arms[1][1].predict_proba(test_matrix[test])[:, 1]
    test_treatment = np.asarray([rows[index]["treatment"] for index in test])
    predictions = np.where(test_treatment == 1, p1_test, p0_test)
    targets = np.asarray([rows[i][f"y_{world}"] for i in test])
    exact_by_key = {(row["user_id"], row["ad_id"]): row for row in exact}
    grouped = {}
    for offset, index in enumerate(test):
        row = rows[index]
        p0, p1 = p0_test[offset], p1_test[offset]
        grouped.setdefault(row["user_id"], []).append((
            row["ad_id"], p1 - p0, exact_by_key[(row["user_id"], row["ad_id"])]))
    policy_lift = []
    for candidates in grouped.values():
        _, score, exact_row = max(candidates, key=lambda pair: pair[1])
        value = exact_row[f"y1_{world}"] - exact_row[f"y0_{world}"] if score > 0 else 0
        policy_lift.append(value)
    result = {"selected_models": {arm: {"family": value[3], "params": value[2]}
                                  for arm, value in arms.items()},
            "validation_log_loss": {arm: value[0] for arm, value in arms.items()},
            "test_log_loss": log_loss(targets, predictions, labels=[0, 1]),
            "test_auc": roc_auc_score(targets, predictions), "test_users": len(grouped),
            "single_impression_latency_ms": calls.measure_latency(
                [arms[0][1], arms[1][1]], test_matrix[test]),
            "exact_policy_lift_per_test_user": float(np.mean(policy_lift))}
    if include_predictions:
        result["test_tau_scores"] = {
            user_id: {ad_id: float(score) for ad_id, score, _ in candidates}
            for user_id, candidates in grouped.items()
        }
    if include_nuisance_models:
        result["nuisance_models"] = {arm: value[1] for arm, value in arms.items()}
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if RUN.exists() and not args.resume:
        raise FileExistsError(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "calls").mkdir(exist_ok=True)
    (RUN / "tmp").mkdir(exist_ok=True)
    prior_manifest_path = RUN / "manifest.json"
    prior_manifest = (json.loads(prior_manifest_path.read_text(encoding="utf-8"))
                      if args.resume and prior_manifest_path.is_file() else {})
    calls.RUN = RUN
    source_users = read_jsonl(SOURCE_RUN / "users.jsonl")
    generated_source_users = read_jsonl(GENERATION_RUN / "users.jsonl")
    if len(source_users) != 30:
        raise ValueError("source Phase 1A run must contain 30 users")
    if len(generated_source_users) != 30:
        raise ValueError("conversation source run must contain 30 users")
    started = time.monotonic()
    calls.generation_prompt = phase1a_generation_prompt
    for index in range(30):
        user_id = f"user-{index:03d}"
        for suffix in ("txt", "output.json", "metadata.json", "events.jsonl"):
            shutil.copy2(
                GENERATION_RUN / "calls" / f"{user_id}-generate.{suffix}",
                RUN / "calls" / f"{user_id}-generate.{suffix}",
            )
        for suffix in ("txt", "output.json", "metadata.json", "events.jsonl"):
            shutil.copy2(
                GATE_SOURCE_RUN / "calls" / f"{user_id}-rich-gate.{suffix}",
                RUN / "calls" / f"{user_id}-rich-gate.{suffix}",
            )
    users = [None] * len(source_users)
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = {pool.submit(generate_user, index): index
                   for index in range(len(source_users))}
        for future in concurrent.futures.as_completed(futures):
            users[futures[future]] = future.result()
    users.sort(key=lambda user: user["user_id"])
    generated_by_id = {user["user_id"]: user for user in generated_source_users}
    for user in users:
        source_user = generated_by_id[user["user_id"]]
        if "malformed_generation_calls" in source_user:
            user["malformed_generation_calls"] = source_user["malformed_generation_calls"]
    profiles = [None] * len(users)
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = {pool.submit(stage1_user, user): index
                   for index, user in enumerate(users)}
        for future in concurrent.futures.as_completed(futures):
            profiles[futures[future]] = future.result()
    rows, exact = build_rows(users, profiles)
    cosine = fit_text_similarity(users, rows)
    matrix = feature_matrix(rows, cosine)
    analysis_started = time.monotonic()
    metrics = {}
    with threadpool_limits(limits=1):
        for world in WORLDS:
            metrics[world] = fit_world(rows, exact, world, matrix, seed=17)
    all_calls = [user["calls"][0] for user in users] + [
        call for user in users for call in user.get("malformed_generation_calls", [])] + [
        call for profile in profiles for call in profile["calls"]]
    generation_wall = max(call["latency_seconds"] for user in users for call in user["calls"])
    stage1_wall = max(sum(call["latency_seconds"] for call in profile["calls"])
                      for profile in profiles)
    analysis_seconds = time.monotonic() - analysis_started
    pipeline_wall = generation_wall + stage1_wall + analysis_seconds
    token_totals = {key: sum(call["usage"][key] for call in all_calls)
                    for key in ("input_tokens", "output_tokens", "cached_input_tokens")}
    token_totals["total_tokens"] = token_totals["input_tokens"] + token_totals["output_tokens"]
    RUN.joinpath("profiles.jsonl").write_text(
        "".join(json.dumps(profile) + "\n" for profile in profiles), encoding="utf-8")
    RUN.joinpath("users.jsonl").write_text(
        "".join(json.dumps(user) + "\n" for user in users), encoding="utf-8")
    RUN.joinpath("potential-outcomes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in exact), encoding="utf-8")
    source_snapshot = RUN / "source_snapshot"
    source_snapshot.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(calls.__file__),
                 ROOT / "src/simulation/ad_decision_study.py"):
        shutil.copy2(path, source_snapshot / path.name)
    lifecycle_summary = {}
    for status in ("active", "completed", "abandoned", "superseded"):
        selected = [(user, profile) for user, profile in zip(users, profiles, strict=True)
                    if user["truth"]["status"] == status]
        old_scores = [profile["states"][user["truth"]["goals"][0]]["active_intent"]
                      for user, profile in selected]
        current_scores = [profile["states"][user["truth"]["current_goal"]]["active_intent"]
                          for user, profile in selected]
        lifecycle_summary[status] = {
            "users": len(selected), "mean_old_goal_active": float(np.mean(old_scores)),
            "mean_current_goal_active": float(np.mean(current_scores))}
    gate_skip_rates = [1 - len(profile["gated_turns"]) / 20 for profile in profiles]
    gate_tp = gate_fp = gate_fn = planned_filler_turns = 0
    for user, profile in zip(users, profiles, strict=True):
        planned_relevant = {event["turn"] for event in user["events"]
                            if event["kind"] != "filler"}
        gated = set(profile["gated_turns"])
        gate_tp += len(planned_relevant & gated)
        gate_fp += len(gated - planned_relevant)
        gate_fn += len(planned_relevant - gated)
        planned_filler_turns += 20 - len(planned_relevant)
    new_gates = len(profiles)
    new_updates = sum(len(profile["calls"]) - 1 for profile in profiles)
    regenerated = sum(len(user.get("malformed_generation_calls", [])) for user in users)
    source_manifest = SOURCE_RUN / "manifest.json"
    manifest = {
        "status": "completed", "phase": "1A-corrected", "source_run": SOURCE_RUN.name,
        "users": 30, "ads": 48, "worlds": list(WORLDS), "fit_seed": 17,
        "split_users": {"train": 18, "validation": 6, "test": 6},
        "conversation_source_run": GENERATION_RUN.name,
        "gate_source_run": GATE_SOURCE_RUN.name,
        "state_prompt_refinement": "explicit inactive status and carry-forward unless resumed",
        "calls": {"generation_calls_reused": 30, "gates_reused": new_gates,
                  "new_state_updates": new_updates,
                  "malformed_generation_regenerations": regenerated,
                  "total_logical_calls": 30 + new_gates + new_updates + regenerated},
        "token_usage_including_reused_calls": token_totals,
        "measured_token_cost_usd": forecast_cost_usd(token_totals, 1),
        "forecast_3000_user_token_cost_usd": forecast_cost_usd(token_totals, 100),
        "elapsed_seconds": prior_manifest.get(
            "initial_end_to_end_elapsed_seconds",
            prior_manifest.get("elapsed_seconds", time.monotonic() - started)),
        "initial_end_to_end_elapsed_seconds": prior_manifest.get(
            "initial_end_to_end_elapsed_seconds",
            prior_manifest.get("elapsed_seconds", time.monotonic() - started)),
        "estimated_full_phase1a_wall_seconds": pipeline_wall,
        "forecast_3000_user_wall_seconds": pipeline_wall * 100,
        "analysis_seconds": analysis_seconds,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "sklearn": sklearn.__version__},
        "code_version": subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "source_sha256": {
            "phase1a_corrected": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "phase1a_helpers": hashlib.sha256(Path(calls.__file__).read_bytes()).hexdigest(),
            "ad_decision_study": hashlib.sha256(
                (ROOT / "src/simulation/ad_decision_study.py").read_bytes()).hexdigest(),
            "source_run_manifest": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        },
        "source_inputs_sha256": {
            "users_jsonl": hashlib.sha256((SOURCE_RUN / "users.jsonl").read_bytes()).hexdigest(),
            "conversation_users_jsonl": hashlib.sha256(
                (GENERATION_RUN / "users.jsonl").read_bytes()).hexdigest()},
        "conversation_normalization": {
            "user_turns": 20, "filler_turns_per_user": 16,
            "active_and_lifecycle_turns_controlled": True,
            "generated_user_turns_retained_mean": float(np.mean([
                20 - 1 - int(user["truth"]["changed"]) for user in users]))},
        "behavior_features": "independent simulated search/view/cart/purchase history",
        "text_features_fit_on": "training user texts plus fixed ad catalog",
        "prediction_thread_limit": 1,
        "features_exclude_outcomes_and_world_labels": True,
        "lifecycle_state_summary": lifecycle_summary,
        "gate_metrics": {
            "planned_filler_share": planned_filler_turns / (20 * len(users)),
            "gate_skip_rate_mean": float(np.mean(gate_skip_rates)),
            "gate_skip_rate_min": float(np.min(gate_skip_rates)),
            "gate_skip_rate_max": float(np.max(gate_skip_rates)),
            "planned_relevant_true_positive": gate_tp,
            "planned_relevant_false_positive": gate_fp,
            "planned_relevant_missed": gate_fn,
            "planned_relevant_precision": gate_tp / (gate_tp + gate_fp),
            "planned_relevant_recall": gate_tp / (gate_tp + gate_fn),
        },
        "stage2": metrics,
    }
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (ROOT / "results/gsur-phase1a-corrected-20261208-v3.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("world", "test_log_loss", "test_auc",
                                                "exact_policy_lift_per_test_user"))
        writer.writeheader()
        for world, result in metrics.items():
            writer.writerow({"world": world, **{key: result[key] for key in writer.fieldnames[1:]}})
    shutil.rmtree(RUN / "tmp")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
