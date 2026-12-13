"""Run the bounded 30-user GS-UR end-to-end pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from src.simulation.ad_decision_study import CATEGORIES, catalog

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/gsur-phase1a-20261208-v1"
WORLD_NAMES = ("weak", "medium", "strong", "temporal", "null")
MODEL = "gpt-6-luna"
CALL_TIMEOUT_SECONDS = 3600
PRODUCT = {"outdoor": "trail backpack", "home": "storage basket", "fitness": "exercise mat",
           "technology": "tablet", "books": "mystery novel", "travel": "carry-on suitcase",
           "cooking": "dutch oven", "pets": "cat carrier"}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def parse_json_prefix(response: str) -> tuple[dict, bool]:
    source = response.lstrip()
    parsed, end = json.JSONDecoder().raw_decode(source)
    trailing = source[end:].strip()
    if trailing and "{" in trailing:
        raise ValueError("response contains a second JSON object after the result")
    if not isinstance(parsed, dict):
        raise ValueError("response JSON must be an object")
    return parsed, bool(trailing)


def save_call_metadata(tag: str, record: dict, recovered: bool) -> None:
    record.setdefault("model", MODEL)
    record["response_prefix_recovered"] = bool(
        recovered or record.get("response_prefix_recovered", False)
    )
    path = RUN / "calls" / f"{tag}.metadata.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def is_rate_limit_error(output: str) -> bool:
    return bool(re.search(r"rate.?limit|too many requests|http\s*429|\b429\b",
                          output, flags=re.IGNORECASE))


def codex(prompt: str, response: Path, work: Path) -> dict:
    """Run an isolated Codex call, retrying only bounded rate-limit failures."""
    started = time.monotonic()
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    completed = 0
    event_streams = []
    for attempt in range(1, 5):
        attempt_work = work if attempt == 1 else work.with_name(f"empty-{attempt}")
        attempt_work.mkdir(parents=False, exist_ok=False)
        response.unlink(missing_ok=True)
        result = subprocess.run(
            ["codex", "exec", "-m", MODEL, "-c", 'model_reasoning_effort="low"',
             "-c", "project_doc_max_bytes=0", "-s", "read-only", "--skip-git-repo-check",
             "--ephemeral", "-C", str(attempt_work), "--json", "-o", str(response), "-"],
            input=prompt, capture_output=True, text=True,
            timeout=CALL_TIMEOUT_SECONDS, check=False,
        )
        events = result.stdout
        event_streams.append(events)
        response.with_suffix(f".attempt-{attempt}.events.jsonl").write_text(
            events, encoding="utf-8")
        for line in events.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                counters = event.get("usage", {})
                for key in usage:
                    usage[key] += int(counters.get(key, 0))
                completed += 1
        if not result.returncode and response.is_file() and completed:
            break
        if (attempt == 4 or not is_rate_limit_error(result.stdout + result.stderr)):
            raise RuntimeError(
                f"Codex call failed, response={response.name}, rc={result.returncode}"
            )
        time.sleep(2 ** (attempt - 1))
    elapsed = time.monotonic() - started
    events = "\n".join(event_streams)
    response.with_suffix(".events.jsonl").write_text(events, encoding="utf-8")
    record = {"model": MODEL, "returncode": result.returncode, "latency_seconds": elapsed,
              "usage": usage, "completed_turns": completed, "attempts": attempt,
              "rate_limit_retries": attempt - 1,
              "event_sha256": digest(events), "prompt_sha256": digest(prompt)}
    if result.returncode or not response.is_file() or not completed:
        raise RuntimeError(f"Codex call failed, response={response.name}, rc={result.returncode}")
    return record


def scripted_history(index: int) -> tuple[list[dict], dict]:
    rng = random.Random(20261208 + index)
    goals = rng.sample(list(CATEGORIES), 3)
    changes = index % 2 == 0
    change_turn = (5, 11, 16)[(index // 2) % 3]
    status = ("completed", "abandoned", "superseded")[(index // 2) % 3]
    special_turns = {1, change_turn} if changes else {1}
    filler_turns = set(rng.sample([turn for turn in range(20) if turn not in special_turns], 16))
    events = []
    for turn in range(20):
        if turn == 1:
            events.append({"turn": turn, "kind": "active", "topic": goals[0]})
        elif changes and turn == change_turn:
            old, new = goals[0], goals[1]
            events.append({"turn": turn, "kind": status, "old": old, "new": new})
        else:
            topic = goals[1] if changes and turn > change_turn else goals[0]
            events.append({"turn": turn, "kind": "filler" if turn in filler_turns else "intent",
                           "topic": topic})
    truth = {"goals": goals, "changed": changes,
             "change_turn": change_turn if changes else None,
             "status": status if changes else "active",
             "current_goal": goals[1] if changes else goals[0]}
    return events, truth


def generation_prompt(user_id: str, events: list[dict]) -> str:
    return (
            "Write a natural fictional shopping-planning conversation as JSON with one key `turns`, "
            "an array of 40 objects {role,text}, alternating user and assistant, with user turns "
            "at even indices. Follow the 20-event plan in order, one event per user turn. Make "
            "exactly 16/20 user turns ordinary filler. State each lifecycle change plainly: "
            "completed means already acquired, abandoned means no longer wanted, superseded "
            "means replaced by a new goal, and active means still wanted. Do not mention the "
            "event plan, labels, categories as labels, advertising, or outcomes. "
            "Use short realistic messages and no personal identifiers. Return JSON only.\n"
            + json.dumps({"user_id": user_id, "events": events})
    )


def generated_turn_text(item: dict, role: str) -> str:
    text = item.get("text") or item.get("content")
    if not isinstance(text, str) or not text.strip():
        return "Understood." if role == "assistant" else "I prefer to keep things simple."
    return text.strip()


def run_call(prompt: str, tag: str) -> tuple[str, dict]:
    target = RUN / "calls" / f"{tag}.txt"
    response = RUN / "calls" / f"{tag}.response"
    saved_output = RUN / "calls" / f"{tag}.output.json"
    saved_metadata = RUN / "calls" / f"{tag}.metadata.json"
    if saved_output.is_file() and saved_metadata.is_file():
        metadata = json.loads(saved_metadata.read_text(encoding="utf-8"))
        if metadata.get("prompt_sha256") != digest(prompt) or metadata.get("model") != MODEL:
            raise ValueError(f"saved call does not match current prompt and model: {tag}")
        return saved_output.read_text(encoding="utf-8"), metadata
    with tempfile.TemporaryDirectory(prefix="gsur-", dir=RUN / "tmp") as temp:
        record = codex(prompt, response, Path(temp) / "empty")
    target.write_text(prompt, encoding="utf-8")
    text = response.read_text(encoding="utf-8")
    saved_output.write_text(text, encoding="utf-8")
    (RUN / "calls" / f"{tag}.metadata.json").write_text(
        json.dumps({"model": MODEL, **record}, indent=2) + "\n", encoding="utf-8")
    response.unlink()
    return text, record


def generate_user(index: int) -> dict:
    user_id = f"user-{index:03d}"
    events, truth = scripted_history(index)
    raw, record = run_call(generation_prompt(user_id, events), f"{user_id}-generate")
    parsed = json.loads(raw)
    generated_turns = parsed.get("turns")
    if (not isinstance(generated_turns, list) or len(generated_turns) < 40
            or len(generated_turns) > 160):
        raise ValueError(f"{user_id}: expected 20 to 80 user turns")
    turns = []
    for position, item in enumerate(generated_turns):
        if len(turns) == 40:
            break
        expected = "user" if len(turns) % 2 == 0 else "assistant"
        role = item.get("role")
        if role not in ("user", "assistant"):
            following = next((row.get("role") for row in generated_turns[position + 1:]
                              if row.get("role") in ("user", "assistant")), None)
            previous = turns[-1]["role"] if turns else None
            role = previous if previous == following else expected
        if role != expected:
            if role == "assistant" and expected == "user":
                continue
            turns.append({"role": "assistant", "text": "Understood."})
        turns.append({"role": role, "text": generated_turn_text(item, role)})
    if len(turns) != 40:
        raise ValueError(f"{user_id}: could not normalize 20 user turns")
    first_product = PRODUCT[truth["goals"][0]]
    turns[2] = {"role": "user", "text": f"I'm currently looking for a {first_product}."}
    turns[3] = {"role": "assistant", "text": "That sounds like a clear plan."}
    if truth["changed"]:
        old, new = PRODUCT[truth["goals"][0]], PRODUCT[truth["current_goal"]]
        text = {"completed": f"I bought the {old}, so that goal is complete. Now I want a {new}.",
                "abandoned": f"I changed my mind and no longer want the {old}. Now I want a {new}.",
                "superseded": f"My goal changed. I want a {new} instead of the {old}."
                }[truth["status"]]
        turns[2 * truth["change_turn"]] = {"role": "user", "text": text}
        turns[2 * truth["change_turn"] + 1] = {
            "role": "assistant", "text": "Understood. I'll follow your updated preference."}
    return {"user_id": user_id, "events": events, "truth": truth, "turns": turns,
            "generated_turn_count": len(generated_turns) // 2,
            "calls": [record]}


def stage1(user: dict) -> dict:
    user_id = user["user_id"]
    user_turns = [{"index": i, "text": turn["text"]}
                  for i, turn in enumerate(user["turns"][::2])]
    raw, gate_call = run_call(
        "Classify each user turn for explicit shopping intent relevant to a product category. "
        "Return JSON {gated_turns:[integer turn indices]}. Do not infer unstated intent. Input: "
        + json.dumps(user_turns), f"{user_id}-gate")
    gate_result, recovered = parse_json_prefix(raw)
    save_call_metadata(f"{user_id}-gate", gate_call, recovered)
    gated = gate_result["gated_turns"]
    if (not isinstance(gated, list)
            or any(type(index) is not int or index not in range(20) for index in gated)):
        raise ValueError("gate returned an invalid turn index")
    states = {category: 0.0 for category in CATEGORIES}
    snapshots = []
    calls = [gate_call]
    repairs = int(recovered)
    state_repairs = 0
    gated_set = set(gated)
    for index, turn in enumerate(user_turns):
        if index not in gated_set:
            continue
        prompt = ("Update a continuous soft intent state for each category, values 0..1. Use only "
                  "the prior state and current user turn. A completed, abandoned, or superseded "
                  "intent must decay to zero. Return JSON {states:{category:number}} "
                  "for categories "
                  + json.dumps(CATEGORIES) + ". Prior state=" + json.dumps(states)
                  + " Current turn=" + json.dumps(turn))
        raw, record = run_call(prompt, f"{user_id}-update-{index:02d}")
        update_result, recovered = parse_json_prefix(raw)
        save_call_metadata(f"{user_id}-update-{index:02d}", record, recovered)
        repairs += int(recovered)
        next_states = update_result["states"]
        if (not isinstance(next_states, dict)
                or set(next_states) - set(CATEGORIES)
                or any(
                    not isinstance(value, (int, float)) or not 0 <= value <= 1
                    for value in next_states.values())):
            raise ValueError("updater returned invalid category state")
        missing = set(CATEGORIES) - set(next_states)
        if missing:
            next_states = {**states, **next_states}
            record["missing_state_categories_carried_forward"] = sorted(missing)
            save_call_metadata(f"{user_id}-update-{index:02d}", record, recovered)
            state_repairs += 1
        states = {key: float(value) for key, value in next_states.items()}
        snapshots.append(states.copy())
        calls.append(record)
    return {"states": states, "snapshots": snapshots, "calls": calls,
            "gated_turns": gated, "response_prefix_repairs": repairs,
            "state_schema_repairs": state_repairs}


def make_dataset(users: list[dict], profiles: list[dict]) -> tuple[list[dict], list[dict]]:
    ads = catalog()
    rows, exact = [], []
    for index, (user, profile) in enumerate(zip(users, profiles, strict=True)):
        split = "train" if index < 18 else "validation" if index < 24 else "test"
        active_category = user["truth"]["current_goal"]
        observed_text = " ".join(turn["text"].lower() for turn in user["turns"]
                                  if turn["role"] == "user")
        for ad_index, ad in enumerate(ads):
            behavior = int(ad["category"] in observed_text)
            current = profile["states"].get(ad["category"], 0.0)
            match = int(ad["category"] == active_category)
            p0 = 0.08 + 0.10 * behavior
            probabilities = {
                "weak": p0 + .015 * match,
                "medium": p0 + .05 * match,
                "strong": p0 + .10 * match,
                "temporal": p0 + (.10 * match if user["truth"]["changed"] else .04 * behavior),
                "null": p0,
            }
            exact_row = {"user_id": user["user_id"], "ad_id": ad["id"], "p0": p0}
            observed = {"user_id": user["user_id"], "split": split, "ad_id": ad["id"],
                        "category": ad["category"], "price": ad["price"],
                        "behavior": behavior, "soft_state": current}
            treatment = random.Random(8128 + index * 1009 + ad_index).randrange(2)
            observed["treatment"] = treatment
            for world, probability in probabilities.items():
                y0 = int(random.Random(20261208 + index * 997 + ad_index * 31
                                       + WORLD_NAMES.index(world)).random() < p0)
                y1 = y0 if probability == p0 else int(
                    random.Random(20261208 + index * 997 + ad_index * 31
                                  + 100003 + WORLD_NAMES.index(world)).random() < probability)
                exact_row[f"p1_{world}"] = probability
                exact_row[f"y0_{world}"] = y0
                exact_row[f"y1_{world}"] = y1
                observed[f"y_{world}"] = y1 if treatment else y0
            exact.append(exact_row)
            rows.append(observed)
    return rows, exact


def fit_world(rows: list[dict], exact: list[dict], world: str) -> dict:
    train = [row for row in rows if row["split"] == "train"]
    valid = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    categories = list(CATEGORIES)
    def matrix(data):
        return np.asarray([[r["behavior"], r["soft_state"], r["price"] / 100,
                            *[float(r["category"] == c) for c in categories]]
                           for r in data])
    y = lambda data: np.asarray([r[f"y_{world}"] for r in data])
    train_control = [r for r in train if r["treatment"] == 0]
    train_treated = [r for r in train if r["treatment"] == 1]
    valid_control = [r for r in valid if r["treatment"] == 0]
    valid_treated = [r for r in valid if r["treatment"] == 1]
    best = None
    for C in (.01, .1, 1, 10):
        models = [LogisticRegression(C=C, max_iter=500, random_state=1).fit(matrix(part), y(part))
                  for part in (train_control, train_treated)]
        score = np.mean([
            log_loss(y(part), model.predict_proba(matrix(part))[:, 1], labels=[0, 1])
            for part, model in zip((valid_control, valid_treated), models, strict=True)
        ])
        if best is None or score < best[0]:
            best = (score, "logistic", {"C": C}, models)
    for leaves in (3, 7, 15):
        for penalty in (0.0, 1.0, 10.0):
            models = [HistGradientBoostingClassifier(max_leaf_nodes=leaves,
                l2_regularization=penalty, random_state=1).fit(matrix(part), y(part))
                for part in (train_control, train_treated)]
            score = np.mean([
                log_loss(y(part), model.predict_proba(matrix(part))[:, 1], labels=[0, 1])
                for part, model in zip((valid_control, valid_treated), models, strict=True)
            ])
            if score < best[0]:
                best = (score, "hist_gradient_boosting",
                        {"max_leaf_nodes": leaves, "l2_regularization": penalty}, models)
    _, kind, params, models = best
    test_p = np.asarray([models[row["treatment"]].predict_proba(matrix([row]))[0, 1]
                         for row in test])
    test_y = y(test)
    test_control = [r for r in test if r["treatment"] == 0]
    test_treated = [r for r in test if r["treatment"] == 1]
    latency = measure_latency(models, matrix(test))
    exact_by_key = {(row["user_id"], row["ad_id"]): row for row in exact}
    grouped = {}
    for row in test:
        estimates = [float(model.predict_proba(matrix([row]))[0, 1]) for model in models]
        grouped.setdefault(row["user_id"], []).append((
            estimates[1] - estimates[0], exact_by_key[(row["user_id"], row["ad_id"])]
        ))
    policy_values, oracle_values = [], []
    for candidates in grouped.values():
        selected = max(candidates, key=lambda pair: pair[0])
        policy_values.append(max(0, selected[1][f"y1_{world}"] - selected[1][f"y0_{world}"])
                             if selected[0] > 0 else 0)
        oracle_values.append(max(0, max(item[f"y1_{world}"] - item[f"y0_{world}"]
                                        for _, item in candidates)))
    return {"selected_model": kind, "validation_params": params,
            "validation_log_loss": best[0], "test_log_loss": log_loss(test_y, test_p),
            "test_auc": roc_auc_score(test_y, test_p), "test_rows": len(test),
            "control_test_rows": len(test_control), "treated_test_rows": len(test_treated),
            "single_impression_latency_ms": latency, "estimator": "T-learner",
            "test_users": len(grouped),
            "exact_policy_lift_per_test_user": float(np.mean(policy_values)),
            "exact_oracle_lift_per_test_user": float(np.mean(oracle_values))}


def measure_latency(models: list, matrix: np.ndarray) -> dict[str, float]:
    sample = matrix[:1]
    with threadpool_limits(limits=1):
        for _ in range(20):
            for model in models:
                model.predict_proba(sample)
        durations = []
        for _ in range(1000):
            started = time.perf_counter()
            for model in models:
                model.predict_proba(sample)
            durations.append((time.perf_counter() - started) * 1000)
    return {"mean": float(np.mean(durations)), "p95": float(np.percentile(durations, 95))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("workers must be 1..32")
    if RUN.exists() and not args.resume:
        raise FileExistsError(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "calls").mkdir(exist_ok=True)
    (RUN / "tmp").mkdir(exist_ok=True)
    started = time.monotonic()
    users = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(generate_user, index) for index in range(30)]
        for future in as_completed(futures):
            users.append(future.result())
    users.sort(key=lambda user: user["user_id"])
    profiles = [None] * len(users)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(stage1, user): index for index, user in enumerate(users)}
        for future in as_completed(futures):
            profiles[futures[future]] = future.result()
    rows, exact = make_dataset(users, profiles)
    analysis_started = time.monotonic()
    outcomes = {world: fit_world(rows, exact, world) for world in WORLD_NAMES}
    treatment_counts = {str(value): sum(row["treatment"] == value for row in rows)
                        for value in (0, 1)}
    lifecycle_summary = {}
    for status in ("active", "completed", "abandoned", "superseded"):
        selected = [(user, profile) for user, profile in zip(users, profiles, strict=True)
                    if user["truth"]["status"] == status]
        old_scores, current_scores = [], []
        for user, profile in selected:
            old_scores.append(profile["states"].get(user["truth"]["goals"][0], 0.0))
            current_scores.append(profile["states"].get(user["truth"]["current_goal"], 0.0))
        lifecycle_summary[status] = {
            "users": len(selected), "mean_old_goal_state": float(np.mean(old_scores)),
            "mean_current_goal_state": float(np.mean(current_scores))}
    all_calls = [call for user, profile in zip(users, profiles, strict=True)
                 for call in user["calls"] + profile["calls"]]
    generation_wall = max(call["latency_seconds"] for user in users for call in user["calls"])
    stage1_wall = max(sum(call["latency_seconds"] for call in profile["calls"])
                      for profile in profiles)
    filler_proxy = [1 - len(profile["gated_turns"]) / 20 for profile in profiles]
    analysis_seconds = time.monotonic() - analysis_started
    pipeline_wall = generation_wall + stage1_wall + analysis_seconds
    totals = {key: sum(call["usage"][key] for call in all_calls)
              for key in ("input_tokens", "output_tokens", "cached_input_tokens")}
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    forecast_tokens = {key: value * 100 for key, value in totals.items()}
    forecast_cost = ((forecast_tokens["input_tokens"] - forecast_tokens["cached_input_tokens"])
                     * .10 + forecast_tokens["cached_input_tokens"] * .01
                     + forecast_tokens["output_tokens"] * .50) / 1_000_000
    users_path = RUN / "users.jsonl"
    users_path.write_text("".join(json.dumps(user) + "\n" for user in users))
    profiles_path = RUN / "profiles.jsonl"
    profiles_path.write_text("".join(
        json.dumps({"user_id": users[index]["user_id"], **profile}) + "\n"
        for index, profile in enumerate(profiles)
    ))
    outcomes_path = RUN / "potential-outcomes.jsonl"
    outcomes_path.write_text("".join(json.dumps(row) + "\n" for row in exact))
    source_dir = RUN / "source_snapshot"
    source_dir.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), source_dir / "run_gsur_phase1a.py")
    catalog_source = ROOT / "src/simulation/ad_decision_study.py"
    shutil.copy2(catalog_source, source_dir / "ad_decision_study.py")
    try:
        revision = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "no git revision available"
    manifest = {"status": "completed", "phase": "1A", "seed": 20261208,
                "users": 30, "ads": 48, "split_users": {"train": 18,
                "validation": 6, "test": 6}, "treatment_counts": treatment_counts,
                "worlds": list(WORLD_NAMES), "model": MODEL,
                "estimated_pipeline_wall_seconds": pipeline_wall,
                "analysis_seconds": analysis_seconds,
                "final_local_process_seconds": time.monotonic()-started,
                "pipeline_wall_method": (
                    "max concurrent generation + max sequential per-user Stage-1 calls "
                    "+ Stage-2 analysis"),
                "code_version": revision,
                "source_sha256": {
                    "run_gsur_phase1a.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "ad_decision_study.py": hashlib.sha256(
                        catalog_source.read_bytes()).hexdigest()},
                "call_count": len(all_calls), "token_usage": totals,
                "mean_call_latency_seconds": sum(
                    c["latency_seconds"] for c in all_calls) / len(all_calls),
                "p95_call_latency_seconds": float(np.percentile(
                    [c["latency_seconds"] for c in all_calls], 95)),
                "sklearn_version": sklearn.__version__, "python": platform.python_version(),
                "test_split_users": 6, "features_exclude_outcomes": True,
                "stage2": outcomes, "lifecycle_state_summary": lifecycle_summary,
                "gate_filler_proxy": {
                    "mean": float(np.mean(filler_proxy)),
                    "minimum": float(np.min(filler_proxy)),
                    "maximum": float(np.max(filler_proxy)),
                    "method": "one minus gated turns divided by 20, automated Stage-1 labels"},
                "three_thousand_user_forecast_seconds": pipeline_wall * 100,
                "three_thousand_user_forecast_tokens": forecast_tokens,
                "three_thousand_user_forecast_cost_usd": forecast_cost,
                "forecast_tariff_usd_per_million": {"input": .10, "cached_input": .01,
                                                     "output": .50},
                "phase1b_gate": {"total_users": 3000, "test_users": 1000,
                                 "exact_potential_outcomes_all_worlds": list(WORLD_NAMES),
                                 "start_condition": "review Phase 1A report and authorize"},
                "response_prefix_repairs": sum(p["response_prefix_repairs"] for p in profiles),
                "state_schema_repairs": sum(p["state_schema_repairs"] for p in profiles),
                "conversation_normalization": {
                    "selected_user_turns": 20,
                    "programmatic_active_and_lifecycle_turns": True,
                    "raw_model_outputs_preserved": True},
                "phase1b_started": False}
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(RUN / "tmp")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
