"""Run the 3,000-user matched-arm GS-UR benchmark."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sklearn
import tiktoken

from experiments import run_gsur_phase1a as calls
from experiments import run_gsur_phase1a_corrected as phase1a
from src.evaluation.gsur_phase1b import (
    STAGE2_ARMS,
    fit_x_world,
    run_analysis as _run_analysis,
)
from src.simulation.ad_decision_study import CATEGORIES, PRODUCTS, catalog

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/gsur-phase1b-3000-v1"
SPLIT_SIZES = (1500, 500, 1000)
FIT_SEEDS = (17, 29, 43)
BOOTSTRAP_DRAWS = 10_000
WORKERS = 32
PRODUCT = calls.PRODUCT
BATCH_SIZE = 4
TOKEN_ENCODING = tiktoken.get_encoding("o200k_base")
MONTHLY_IMPRESSIONS = (50, 100, 150, 200, 250)
STAGE2_WORKERS = min(os.cpu_count() or 1, len(STAGE2_ARMS) * len(phase1a.WORLDS) * len((17, 29, 43)))
HARD_DEADLINE = float("inf")
MAX_HARD_CAP_SECONDS = 57_600


def _remaining_hard_cap_seconds(started_at: float, cap_seconds: int,
                               now: float | None = None) -> float:
    if not np.isfinite(started_at) or type(cap_seconds) is not int or cap_seconds < 1:
        raise ValueError("invalid Phase 1B start time or hard cap")
    remaining = started_at + cap_seconds - (time.time() if now is None else now)
    if remaining <= 0:
        raise TimeoutError("Phase 1B hard cap was reached")
    return remaining


def _load_or_start_run_clock(run_dir: Path, requested_cap: int) -> tuple[float, int]:
    marker = run_dir / "phase1b-run-clock.json"
    try:
        with marker.open("x", encoding="utf-8") as stream:
            started_at = time.time()
            json.dump({"started_at_epoch": started_at,
                       "hard_cap_seconds": requested_cap}, stream)
            stream.write("\n")
            return started_at, requested_cap
    except FileExistsError:
        settings = json.loads(marker.read_text(encoding="utf-8"))
        started_at = float(settings["started_at_epoch"])
        original_cap = settings["hard_cap_seconds"]
        if (not np.isfinite(started_at) or type(original_cap) is not int
                or not 1 <= original_cap <= MAX_HARD_CAP_SECONDS):
            raise ValueError("invalid persisted Phase 1B start time")
        return started_at, min(original_cap, requested_cap)


def _enforce_process_deadline() -> None:
    os._exit(124)


def _run_call(prompt: str, tag: str) -> tuple[str, dict]:
    remaining = int(HARD_DEADLINE - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("Phase 1B hard cap reached")
    calls.CALL_TIMEOUT_SECONDS = max(1, min(3600, remaining))
    return calls.run_call(prompt, tag)


def static_facts_prompt(user: dict) -> str:
    turns = [{"role": turn["role"], "text": turn["text"]} for turn in user["turns"]]
    return (
        "Extract a static hard-fact profile from this conversation. Return JSON only as "
        "{categories:[category strings]}. Include a category only when the user states a "
        "product interest or ownership. Ignore timing, completion, abandonment, and goal "
        "changes. Use only these categories: " + json.dumps(CATEGORIES) + ". Conversation: "
        + json.dumps(turns)
    )


def full_text_prompt(user: dict, ads: list[dict]) -> str:
    turns = [{"role": turn["role"], "text": turn["text"]} for turn in user["turns"]]
    catalog_view = [{key: ad[key] for key in
                     ("id", "category", "name", "description", "attributes", "price")}
                    for ad in ads]
    return (
        "Score the incremental purchase relevance of each ad using this entire conversation. "
        "Return JSON only as {scores:[{ad_id:string,score:number}]}. Include every supplied "
        "ad exactly once and use a score from 0 to 1. Score current intent, reduce relevance "
        "for completed, abandoned, or superseded goals, and do not infer outcomes or use "
        "behavioral history. Conversation: " + json.dumps(turns) + " Catalog: "
        + json.dumps(catalog_view)
    )


def validate_static_facts(value: dict) -> list[str]:
    facts = value.get("categories")
    if (not isinstance(facts, list)
            or any(not isinstance(category, str) or category not in CATEGORIES
                   for category in facts)
            or len(set(facts)) != len(facts)):
        raise ValueError("static facts must be unique known categories")
    return facts


def validate_full_text_scores(value: dict, ads: list[dict]) -> dict[str, float]:
    scores = value.get("scores")
    ad_ids = {ad["id"] for ad in ads}
    if not isinstance(scores, list) or len(scores) != len(ad_ids):
        raise ValueError("full-text scorer must return one score per ad")
    result = {}
    for row in scores:
        if not isinstance(row, dict) or set(row) != {"ad_id", "score"}:
            raise ValueError("invalid full-text score row")
        ad_id, score = row["ad_id"], row["score"]
        if (not isinstance(ad_id, str) or ad_id not in ad_ids or ad_id in result
                or type(score) not in (int, float)
                or not np.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("full-text scores must cover known ads with values in [0,1]")
        result[ad_id] = float(score)
    if set(result) != ad_ids:
        raise ValueError("full-text scores omitted an ad")
    return result


def exact_rows_by_user(exact: list[dict], world: str) -> dict[str, dict[str, dict[str, int]]]:
    result: dict[str, dict[str, dict[str, int]]] = {}
    for row in exact:
        result.setdefault(row["user_id"], {})[row["ad_id"]] = {
            "y0": row[f"y0_{world}"], "y1": row[f"y1_{world}"]}
    return result


def oracle_scores(exact: list[dict], world: str) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for row in exact:
        result.setdefault(row["user_id"], {})[row["ad_id"]] = (
            float(row[f"p1_{world}"] - row["p0"])
        )
    return result


def _generation_validator(value: dict) -> list[dict]:
    turns = value.get("turns")
    if (not isinstance(turns, list) or not 40 <= len(turns) <= 160
            or any(not isinstance(turn, dict) or turn.get("role") not in
                   ("user", "assistant") or not isinstance(turn.get("text"), str)
                   or not turn["text"].strip() for turn in turns)
            or any(turn["role"] != ("user" if i % 2 == 0 else "assistant")
                   for i, turn in enumerate(turns))):
        raise ValueError("conversation must contain 20 to 80 alternating user-assistant turns")
    return turns


def _set_payload_usage(tag: str, prompt: str, raw: str, record: dict) -> dict:
    record["call_id"] = tag
    record["payload_tokens"] = {
        "input_tokens": len(TOKEN_ENCODING.encode(prompt, disallowed_special=())),
        "output_tokens": len(TOKEN_ENCODING.encode(raw, disallowed_special=())),
        "encoding": TOKEN_ENCODING.name,
    }
    return record


def _reuse_valid_json_call(prompt: str, tag: str, validator):
    call_dir = RUN / "calls"
    attempt_records = []
    pattern = re.compile(re.escape(tag) + r"-attempt-(\d+)\.output\.json")
    for output_path in call_dir.glob(f"{tag}-attempt-*.output.json"):
        match = pattern.fullmatch(output_path.name)
        if match:
            attempt_records.append((int(match.group(1)), output_path))
    expected_prompt_hash = calls.digest(prompt)
    for _, output_path in sorted(attempt_records, reverse=True):
        metadata_path = output_path.with_name(
            output_path.name.removesuffix(".output.json") + ".metadata.json")
        if not metadata_path.is_file():
            continue
        try:
            raw = output_path.read_text(encoding="utf-8")
            record = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (record.get("model") != calls.MODEL
                    or record.get("prompt_sha256") != expected_prompt_hash
                    or not record.get("payload_tokens")):
                continue
            parsed, recovered = calls.parse_json_prefix(raw)
            if recovered:
                continue
            result = validator(parsed)
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
        record["reused_saved_response"] = True
        calls.save_call_metadata(record["call_id"], record, False)
        return result, record
    return None


def _json_call(prompt: str, tag: str, validator) -> tuple[object, list[dict]]:
    cached = _reuse_valid_json_call(prompt, tag, validator)
    if cached is not None:
        result, record = cached
        return result, [record]
    failures = []
    attempts = [
        int(match.group(1))
        for path in (RUN / "calls").glob(f"{tag}-attempt-*.metadata.json")
        if (match := re.fullmatch(
            re.escape(tag) + r"-attempt-(\d+)\.metadata\.json", path.name))
    ]
    first_attempt = max(attempts, default=0) + 1
    for attempt in range(first_attempt, first_attempt + 3):
        call_tag = f"{tag}-attempt-{attempt}"
        raw, record = _run_call(prompt, call_tag)
        _set_payload_usage(call_tag, prompt, raw, record)
        recovered = False
        try:
            parsed, recovered = calls.parse_json_prefix(raw)
            if recovered:
                raise ValueError("response contains trailing prose")
            result = validator(parsed)
        except (ValueError, json.JSONDecodeError) as error:
            record["invalid_response"] = str(error)
            record["response_prefix_recovered"] = recovered
            calls.save_call_metadata(f"{tag}-attempt-{attempt}", record, recovered)
            failures.append(record)
            continue
        record["retry_count"] = len(failures)
        calls.save_call_metadata(f"{tag}-attempt-{attempt}", record, recovered)
        return result, [*failures, record]
    raise ValueError(f"{tag}: three responses were malformed or invalid")


def _batch_json_call(users: list[dict], tag: str, prompt: str, validator,
                     single_prompt) -> tuple[dict[str, object], dict[str, list[dict]]]:
    expected = {user["user_id"]: user for user in users}
    raw, shared_record = _run_call(prompt, tag)
    _set_payload_usage(tag, prompt, raw, shared_record)
    parsed_items: dict[str, list[dict]] = {user_id: [] for user_id in expected}
    invalid = set()
    item_errors = {}
    structural_error = None
    try:
        parsed, recovered = calls.parse_json_prefix(raw)
        if recovered or set(parsed) != {"items"} or not isinstance(parsed["items"], list):
            raise ValueError("batch response must be strict JSON with an items array")
        for item in parsed["items"]:
            if not isinstance(item, dict) or not isinstance(item.get("user_id"), str):
                invalid.update(expected)
                structural_error = "batch item is missing a user_id"
                continue
            user_id = item["user_id"]
            if user_id not in expected:
                invalid.update(expected)
                structural_error = "batch response contains an unexpected user_id"
                continue
            parsed_items[user_id].append(item)
        for user_id, items in parsed_items.items():
            if len(items) != 1:
                invalid.add(user_id)
                item_errors[user_id] = "batch response omitted or duplicated this user"
                structural_error = "batch response omitted or duplicated a user"
    except (ValueError, json.JSONDecodeError) as error:
        recovered = False
        invalid.update(expected)
        structural_error = str(error)

    values = {}
    for user_id, user in expected.items():
        if user_id not in invalid:
            try:
                values[user_id] = validator(user, parsed_items[user_id][0])
            except (TypeError, ValueError, KeyError) as error:
                invalid.add(user_id)
                item_errors[user_id] = str(error)
                structural_error = str(error)
    if invalid:
        shared_record["invalid_items"] = sorted(invalid)
        shared_record["invalid_response"] = structural_error or "invalid batch item"
    calls.save_call_metadata(tag, shared_record, False)

    call_records = {user_id: [shared_record] for user_id in expected}
    for user_id in sorted(invalid):
        user = expected[user_id]
        cached = _reuse_validated_repair(tag, user, validator)
        if cached is not None:
            values[user_id], record = cached
            call_records[user_id].append(record)
            continue
        def validate_single(item, current=user):
            return validator(current, _single_repair_item(item, current["user_id"]))
        value, repairs = _json_call(
            single_prompt(user, item_errors.get(user_id, structural_error)),
            f"{tag}-repair-v8-{user_id}",
            validate_single)
        values[user_id] = value
        call_records[user_id].extend(repairs)
    return values, call_records


def _reuse_validated_repair(tag: str, user: dict, validator):
    call_dir = RUN / "calls"
    output_paths = sorted(
        call_dir.glob(f"{tag}-repair-v*-{user['user_id']}-attempt-*.output.json"),
        key=lambda path: path.stat().st_mtime, reverse=True)
    for output_path in output_paths:
        metadata_path = output_path.with_name(
            output_path.name.removesuffix(".output.json") + ".metadata.json")
        if not metadata_path.is_file():
            continue
        try:
            item = json.loads(output_path.read_text(encoding="utf-8"))
            record = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (not isinstance(item, dict) or record.get("model") != calls.MODEL
                    or not record.get("payload_tokens")):
                continue
            value = validator(user, _single_repair_item(item, user["user_id"]))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        previous_error = record.pop("invalid_response", None)
        if previous_error:
            record["previous_validation_error"] = previous_error
        record["reused_saved_response"] = True
        calls.save_call_metadata(record["call_id"], record,
                                 bool(record.get("response_prefix_recovered")))
        return value, record
    return None


def _validate_gate(value: dict, turn_count: int) -> list[int]:
    gated = value.get("gated_turns")
    if not isinstance(gated, list):
        raise ValueError("turn gate returned invalid indices")
    indices = []
    for candidate in gated:
        if isinstance(candidate, dict):
            candidate = candidate.get("index", candidate.get("turn_index"))
        if type(candidate) is not int or not 0 <= candidate < turn_count:
            raise ValueError("turn gate returned invalid indices")
        indices.append(candidate)
    if len(set(indices)) != len(indices):
        raise ValueError("turn gate returned invalid indices")
    return sorted(indices)


def _validate_state_update(value: dict, user: dict, turn_index: int,
                           gate_turns: list[int]) -> dict:
    state = value.get("state")
    constraints = value.get("constraints")
    phase1a.validate_state(state, constraints, turn_index, user["turns"][::2],
                           set(gate_turns))
    return {"state": state, "constraints": constraints}


def _generation_plan(index: int) -> dict:
    user_id = f"user-{index:03d}"
    events, truth = calls.scripted_history(index)
    return {"user_id": user_id, "events": events, "truth": truth}


def _mentions_topic(text: str, category: str) -> bool:
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    index = CATEGORIES.index(category)
    aliases = {
        "outdoor": ("hike", "camping", "trail", "backpack", "outdoors", "tent"),
        "home": ("room", "bedroom", "organize", "storage", "decor", "furniture", "shoe rack", "lamp", "rug"),
        "fitness": ("exercise", "workout", "gym", "dumbbell", "weights", "yoga"),
        "technology": ("computer", "laptop", "tablet", "keyboard", "electronics",
                       "device", "monitor", "workstation", "phone"),
        "books": ("book", "novel", "reading", "reader", "literature"),
        "travel": ("trip", "vacation", "luggage", "suitcase", "flight"),
        "cooking": ("cook", "cookbook", "kitchen", "recipe", "baking", "oven",
                    "chef", "knife"),
        "pets": ("pet", "dog", "cat", "leash", "carrier"),
    }
    candidates = (category, *PRODUCTS[index], *aliases[category])
    return any(re.search(rf"\b{re.escape(candidate.lower())}(?:s|es|ing|ed)?\b",
                         normalized) for candidate in candidates)


def _has_status_cue(text: str, status: str) -> bool:
    normalized = text.lower()
    cues = {
        "completed": r"\b(completed|finished|done|acquired|bought|purchased|picked up|got my|got the|already have|"
                     r"already own|arrived|delivered|all set|sorted|checked off)\b",
        "abandoned": r"\b(abandoned|no longer|don't want|do not want|changed my mind|"
                     r"decided against|gave up|not looking|won't be getting|"
                     r"stopped looking|not pursuing|moving on from|dropped|let go of)\b",
        "superseded": r"\b(instead|rather than|switching to|switched to|"
                      r"new plan|went with|moving on to|changed to|replaced|"
                      r"change of plans|new direction|superseded)\b",
    }
    return re.search(cues[status], normalized) is not None


def _find_lifecycle_turn(user: dict, turns: list[dict]) -> int:
    event = next(event for event in user["events"]
                 if event["kind"] in ("completed", "abandoned", "superseded"))
    start_turn = max(0, event["turn"] - 2)
    for turn in range(start_turn, len(turns) // 2):
        text = turns[turn * 2]["text"]
        if (all(_mentions_topic(text, topic) for topic in (event["old"], event["new"]))
                and _has_status_cue(text, event["kind"])):
            return turn
    raise ValueError(
        f"no {event['kind']} transition mentioning {event['old']} and {event['new']} "
        f"was found near or after turn {event['turn']}")


def _find_active_turn(user: dict, turns: list[dict]) -> int:
    topic = user["truth"]["goals"][0]
    for turn in range(min(4, len(turns) // 2)):
        if _mentions_topic(turns[turn * 2]["text"], topic):
            return turn
    raise ValueError(f"initial active topic {topic} is missing from the opening turns")


def _validate_generated_item(user: dict, item: dict) -> list[dict]:
    if item.get("user_id") != user["user_id"]:
        raise ValueError("generated item user_id does not match its plan")
    turns = _generation_validator(item)
    _find_active_turn(user, turns)
    if user["truth"]["changed"]:
        _find_lifecycle_turn(user, turns)
    return turns


def _align_lifecycle_to_dialogue(user: dict, turns: list[dict]) -> list[dict]:
    original_events = {event["turn"]: event for event in user["events"]}
    truth = user["truth"]
    active_turn = _find_active_turn(user, turns)
    if truth["changed"]:
        lifecycle = next(event for event in user["events"]
                        if event["kind"] in ("completed", "abandoned", "superseded"))
        lifecycle_turn = _find_lifecycle_turn(user, turns)
        prior_turns = list(range(lifecycle_turn))
        important_prior = {0, active_turn}
        important_prior.update(
            event["turn"] for event in user["events"]
            if event["kind"] == "intent" and event["turn"] < lifecycle_turn
            and _mentions_topic(turns[event["turn"] * 2]["text"], event["topic"]))
        prior_limit = min(18, lifecycle_turn)
        retained_prior = sorted(important_prior)
        for turn in prior_turns:
            if len(retained_prior) >= prior_limit:
                break
            if turn not in important_prior:
                retained_prior.append(turn)
        selected = sorted(set(retained_prior) | {lifecycle_turn})
        for turn in range(lifecycle_turn + 1, len(turns) // 2):
            if len(selected) == 20:
                break
            selected.append(turn)
        for turn in reversed(prior_turns):
            if len(selected) == 20:
                break
            if turn not in selected:
                selected.append(turn)
        selected.sort()
        new_change_turn = selected.index(lifecycle_turn)
    else:
        selected = list(range(20))
        lifecycle = None
        new_change_turn = None

    selected_turns = [turn for source_turn in selected
                      for turn in turns[source_turn * 2:source_turn * 2 + 2]]
    new_events = []
    for turn, source_turn in enumerate(selected):
        if truth["changed"] and source_turn == lifecycle_turn:
            event = {**lifecycle, "turn": turn}
        elif source_turn == active_turn:
            event = {"turn": turn, "kind": "active", "topic": truth["goals"][0]}
        elif source_turn in original_events:
            source_event = original_events[source_turn]
            if source_event["kind"] in (
                    "active", "completed", "abandoned", "superseded"):
                topic = (truth["goals"][0] if truth["changed"]
                         and turn < new_change_turn else truth["current_goal"])
                event = {"turn": turn, "kind": "filler", "topic": topic}
            elif (source_event["kind"] == "intent"
                  and not _mentions_topic(
                      turns[source_turn * 2]["text"], source_event["topic"])):
                topic = (truth["goals"][0] if truth["changed"]
                         and turn < new_change_turn else truth["current_goal"])
                event = {"turn": turn, "kind": "filler", "topic": topic}
            elif source_event["kind"] == "filler":
                topic = (truth["goals"][0] if truth["changed"]
                         and turn < new_change_turn else truth["current_goal"])
                event = {"turn": turn, "kind": "filler", "topic": topic}
            else:
                event = {**source_event, "turn": turn}
        else:
            topic = (truth["goals"][0] if not truth["changed"]
                     or turn < new_change_turn else truth["current_goal"])
            event = {"turn": turn, "kind": "filler", "topic": topic}
        new_events.append(event)
    user["turns"] = selected_turns
    user["events"] = new_events
    truth["change_turn"] = new_change_turn
    return selected_turns


def _generation_batch_prompt(users: list[dict]) -> str:
    return (
        "Write one natural fictional conversation per supplied plan. Each has "
        "exactly 40 alternating user and assistant turns. Follow every event at its user-turn "
        "index. Ordinary filler events must stay noncommercial. On active and intent events, "
        "naturally express the listed topic. For completed, abandoned, and superseded events, "
        "naturally mention both the old and replacement topics and make the status clear. Vary "
        "the wording and context across users. Do not copy a template, repeat the event labels, "
        "mention advertising, or add unplanned product interests. Return strict JSON only as "
        "{items:[{user_id:string,turns:[{role:string,text:string}]}]}. Input plans: "
        + json.dumps([{"user_id": row["user_id"], "events": row["events"]}
                      for row in users])
    )


def _generation_single_prompt(user: dict, issue: str | None = None) -> str:
    prompt = calls.generation_prompt(user["user_id"], user["events"])
    feedback = f" Previous validation issue: {issue}. Correct that issue." if issue else ""
    constraints = []
    for event in user["events"]:
        if event["kind"] == "active":
            products = PRODUCTS[CATEGORIES.index(event["topic"])]
            constraints.append(
                f"At user turn {event['turn']}, mention the active {event['topic']} goal, "
                f"for example with an ordinary reference to {products[0]}.")
        elif event["kind"] in ("completed", "abandoned", "superseded"):
            old_products = PRODUCTS[CATEGORIES.index(event["old"])]
            new_products = PRODUCTS[CATEGORIES.index(event["new"])]
            constraints.append(
                f"At user turn {event['turn']}, naturally refer to both the old "
                f"{event['old']} goal (such as {old_products[0]}) and the replacement "
                f"{event['new']} goal (such as {new_products[0]}), and clearly express "
                f"that it was {event['kind']}. Use different natural wording, not a fixed "
                "sentence. Do not use two examples from the same category.")
    return (prompt + "\nReturn strict JSON without trailing prose. The turns array must "
            "contain exactly 40 objects alternating user, assistant, starting with user. "
            "That is 20 user turns, not 20 total messages. Satisfy these exact-turn "
            "consistency requirements: " + json.dumps(constraints) + feedback
            + " Return one item object with exactly these keys: "
            + json.dumps({"user_id": user["user_id"], "turns": "40 alternating turns"}))


def _single_repair_item(item: dict, user_id: str) -> dict:
    if not isinstance(item, dict):
        raise ValueError("single-user repair must return a JSON object")
    if set(item) == {"items"}:
        items = item["items"]
        if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            raise ValueError("single-user repair wrapper must contain exactly one item")
        item = items[0]
    if "user_id" not in item:
        item = {**item, "user_id": user_id}
    return item


def _generate_users_batch(plans: list[dict], batch_index: int) -> list[dict]:
    tag = f"generation-batch-{batch_index:04d}"
    generated, records = _batch_json_call(
        plans, tag, _generation_batch_prompt(plans), _validate_generated_item,
        _generation_single_prompt)
    for plan in plans:
        _align_lifecycle_to_dialogue(plan, generated[plan["user_id"]])
    return [{"user_id": plan["user_id"], "events": plan["events"],
             "truth": plan["truth"], "turns": plan["turns"],
             "generated_turn_count": 20, "calls": records[plan["user_id"]]}
            for plan in plans]


def _initial_state() -> dict:
    return {
        category: {**{key: 0.0 for key in phase1a.STATUS_KEYS},
                   "turns_since_last_relevant": 20}
        for category in CATEGORIES
    }


def _gate_batch_prompt(users: list[dict]) -> str:
    return (
        "Classify each supplied user's turns for commercial intent or intent-status changes, "
        "including active, completed, abandoned, or superseded goals. Include status changes "
        "even when the user rejects or completes a goal. Do not infer unstated intent. Return "
        "strict JSON only as {items:[{user_id:string,gated_turns:[integer]}]}. Input turns: "
        + json.dumps([{"user_id": user["user_id"], "turns": [
            {"index": index, "text": turn["text"]}
            for index, turn in enumerate(user["turns"][::2])]} for user in users])
    )


def _gate_single_prompt(user: dict, issue: str | None = None) -> str:
    return (
        "Classify this user's turns for commercial intent or a status change. Return one JSON "
        "object with user_id and gated_turns. Use zero-based user-turn indices. Do not infer "
        "unstated intent. Correct this validation issue: " + str(issue) + ". Input: " + json.dumps({
            "user_id": user["user_id"],
            "turns": [{"index": index, "text": turn["text"]}
                      for index, turn in enumerate(user["turns"][::2])],
        })
    )


def _validate_gate_item(user: dict, item: dict) -> list[int]:
    if item.get("user_id") != user["user_id"]:
        raise ValueError("gate item user_id does not match")
    return _validate_gate(item, len(user["turns"]) // 2)


def _state_update_batch_prompt(users: list[dict], gates: dict[str, list[int]]) -> str:
    input_users = []
    for user in users:
        turns = user["turns"][::2]
        gated = gates[user["user_id"]]
        input_users.append({
            "user_id": user["user_id"], "initial_state": _initial_state(),
            "initial_constraints": {"budget": [], "negative": []},
            "gated_turns": [{"index": index, "text": turns[index]["text"]}
                            for index in gated],
        })
    return (
        "For each user, apply the gated turns one at a time in ascending turn index, starting "
        "from the supplied initial state. Each snapshot must use only the initial state and "
        "gated turns up to and including its own turn. Never use a later gated turn to revise "
        "an earlier snapshot. Return a snapshot after every gated turn and no other snapshot. "
        "Use the state update rules below. Return strict JSON only as "
        "{items:[{user_id:string,snapshots:[{turn:integer,state:object,constraints:object}]}]}.\n"
        + phase1a.STATE_UPDATE_PROMPT + "\nInput: " + json.dumps(input_users)
    )


def _state_update_single_prompt(user: dict, gated_turns: list[int],
                               issue: str | None = None) -> str:
    return (_state_update_batch_prompt([user], {user["user_id"]: gated_turns}) +
            "\nReturn the one user's item object directly, without an items wrapper. "
            + f"Correct this validation issue: {issue}")


def _validate_state_item(user: dict, gate_turns: list[int], item: dict) -> list[dict]:
    if item.get("user_id") != user["user_id"]:
        raise ValueError("state item user_id does not match")
    snapshots = item.get("snapshots")
    if (not isinstance(snapshots, list)
            or [snapshot.get("turn") for snapshot in snapshots
                if isinstance(snapshot, dict)] != gate_turns
            or len(snapshots) != len(gate_turns)):
        raise ValueError("state snapshots must match gated turns in chronological order")
    turns = user["turns"][::2]
    for snapshot in snapshots:
        if not isinstance(snapshot, dict) or set(snapshot) != {
            "turn", "state", "constraints"
        }:
            raise ValueError("invalid state snapshot shape")
        phase1a.validate_state(snapshot["state"], snapshot["constraints"],
                               snapshot["turn"], turns, set(gate_turns))
    return snapshots


def stage1_user(users: list[dict], batch_index: int) -> list[dict]:
    tag = f"stage1-{batch_index:04d}"
    gates, gate_records = _batch_json_call(
        users, f"{tag}-gate", _gate_batch_prompt(users), _validate_gate_item,
        _gate_single_prompt)
    states, state_records = _batch_json_call(
        users, f"{tag}-state", _state_update_batch_prompt(users, gates),
        lambda user, item: _validate_state_item(user, gates[user["user_id"]], item),
        lambda user, issue=None: _state_update_single_prompt(
            user, gates[user["user_id"]], issue))
    profiles = []
    for user in users:
        snapshots = states[user["user_id"]]
        final = snapshots[-1] if snapshots else {
            "state": _initial_state(), "constraints": {"budget": [], "negative": []}}
        profiles.append({
            "user_id": user["user_id"], "states": final["state"],
            "constraints": final["constraints"], "snapshots": snapshots,
            "gated_turns": gates[user["user_id"]],
            "calls": [*gate_records[user["user_id"]],
                      *state_records[user["user_id"]]],
        })
    return profiles


def generate_user(index: int) -> dict:
    return _generate_users_batch([_generation_plan(index)], index // BATCH_SIZE)[0]


def extract_static_facts_batch(users: list[dict], batch_index: int) -> list[dict]:
    prompt = ("Extract unique stated product categories for each user. Return strict JSON as "
              "{items:[{user_id:string,categories:[string]}]}. Allowed categories: "
              + json.dumps(CATEGORIES) + ". Conversations: " + json.dumps([
                  {"user_id": user["user_id"], "turns": user["turns"]}
                  for user in users]))
    def validate(user, item):
        if item.get("user_id") != user["user_id"]:
            raise ValueError("static fact user_id does not match")
        return validate_static_facts(item)
    def single(user, issue=None):
        return (static_facts_prompt(user) + "\nInclude user_id in the JSON object. "
                + f"Correct this validation issue: {issue}")
    values, records = _batch_json_call(
        users, f"static-facts-batch-{batch_index:04d}", prompt, validate, single)
    return [{"user_id": user["user_id"], "categories": values[user["user_id"]],
             "calls": records[user["user_id"]]} for user in users]


def score_full_text(user: dict, ads: list[dict]) -> dict:
    scores, model_calls = _json_call(
        full_text_prompt(user, ads), f"{user['user_id']}-full-text",
        lambda value: validate_full_text_scores(value, ads))
    return {"user_id": user["user_id"], "scores": scores, "calls": model_calls}


def shuffled_test_inputs(
    users: list[dict], profiles: list[dict], rows: list[dict], cosine: np.ndarray,
    seed: int, split_sizes: tuple[int, int, int] = SPLIT_SIZES,
) -> tuple[list[dict], np.ndarray]:
    labels = phase1a.split_labels(len(users), split_sizes)
    if len(profiles) != len(users) or len(rows) != len(cosine):
        raise ValueError("users, profiles, rows, and text similarities must align")
    profile_by_id = {profile["user_id"]: profile for profile in profiles}
    test_ids = [user["user_id"] for user, split in zip(users, labels, strict=True)
                if split == "test"]
    if len(test_ids) != split_sizes[2] or set(profile_by_id) != {
        user["user_id"] for user in users
    }:
        raise ValueError("test users and cached profiles must match the configured split")
    source_ids = test_ids.copy()
    random.Random(seed).shuffle(source_ids)
    source_by_target = dict(zip(test_ids, source_ids, strict=True))
    row_index = {(row["user_id"], row["ad_id"]): index
                 for index, row in enumerate(rows)}
    shuffled_rows = [row.copy() for row in rows]
    shuffled_cosine = cosine.copy()
    for index, row in enumerate(rows):
        target = row["user_id"]
        if row["split"] != "test":
            continue
        source = source_by_target[target]
        profile = profile_by_id[source]
        state = profile["states"][row["category"]]
        shuffled_rows[index].update({
            "active_intent": state["active_intent"],
            "completed_or_owned": state["completed_or_owned"],
            "abandoned_or_superseded": state["abandoned_or_superseded"],
            "recency": state["turns_since_last_relevant"] / 20,
            "budget_constraint_count": len(profile["constraints"]["budget"]),
            "negative_constraint_count": len(profile["constraints"]["negative"]),
        })
        shuffled_cosine[index] = cosine[row_index[(source, row["ad_id"])]]
    return shuffled_rows, shuffled_cosine


def _collect(function, items: list) -> list:
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(function, item) for item in items]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda row: int(row["user_id"].split("-")[-1]))


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n"
                             for row in rows), encoding="utf-8")


def _token_usage(groups: dict[str, list[dict]]) -> dict:
    totals = {key: 0 for key in ("input_tokens", "cached_input_tokens", "output_tokens")}
    count = 0
    payload_input = payload_output = 0
    seen = set()
    for records in groups.values():
        for record in records:
            call_id = record.get("call_id")
            if call_id and call_id in seen:
                continue
            if call_id:
                seen.add(call_id)
            payload = record.get("payload_tokens", {})
            payload_input += int(payload.get("input_tokens", 0))
            payload_output += int(payload.get("output_tokens", 0))
            usage = record.get("usage", {})
            for key in totals:
                totals[key] += int(usage.get(key, 0))
            count += 1
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    totals["calls"] = count
    totals["payload_input_tokens"] = payload_input
    totals["payload_output_tokens"] = payload_output
    totals["payload_total_tokens"] = payload_input + payload_output
    totals["estimated_cost_usd"] = phase1a.forecast_cost_usd(totals, 1)
    return totals


def _payload_cost_usd(usage: dict) -> float:
    return (usage["payload_input_tokens"] * .10
            + usage["payload_output_tokens"] * .50) / 1_000_000


def _billed_cost_usd(usage: dict) -> float:
    return phase1a.forecast_cost_usd(usage, 1)


def monthly_serving_costs(stage1_usage: dict, full_text_usage: dict,
                          users: int) -> list[dict]:
    if type(users) is not int or users < 1:
        raise ValueError("monthly serving cost requires a positive user count")
    stage1_payload_cost = _payload_cost_usd(stage1_usage) / users
    full_text_payload_cost = _payload_cost_usd(full_text_usage) / users
    stage1_billed_cost = _billed_cost_usd(stage1_usage) / users
    full_text_billed_cost = _billed_cost_usd(full_text_usage) / users
    return [{
        "impressions_per_month": frequency,
        "gsur_payload_cost_per_user_month_usd": stage1_payload_cost,
        "gsur_payload_cost_per_impression_usd": stage1_payload_cost / frequency,
        "gsur_raw_billed_cost_per_user_month_usd": stage1_billed_cost,
        "gsur_raw_billed_cost_per_impression_usd": stage1_billed_cost / frequency,
        "full_text_payload_cost_per_user_month_usd": full_text_payload_cost * frequency,
        "full_text_payload_cost_per_impression_usd": full_text_payload_cost,
        "full_text_raw_billed_cost_per_user_month_usd": full_text_billed_cost * frequency,
        "full_text_raw_billed_cost_per_impression_usd": full_text_billed_cost,
    } for frequency in MONTHLY_IMPRESSIONS]


def _all_call_groups(call_dir: Path) -> dict[str, list[dict]]:
    groups = {name: [] for name in ("generation", "stage1", "static_facts", "full_text")}
    for path in call_dir.glob("*.metadata.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        call_id = record.get("call_id", path.name.removesuffix(".metadata.json"))
        if call_id.startswith("generation-batch-"):
            groups["generation"].append(record)
        elif call_id.startswith("stage1-") and ("-gate" in call_id or "-state" in call_id):
            groups["stage1"].append(record)
        elif call_id.startswith("static-facts-batch-"):
            groups["static_facts"].append(record)
        elif call_id.endswith("-full-text-attempt-1") or "-full-text-attempt-" in call_id:
            groups["full_text"].append(record)
    return groups


def _write_summary(path: Path, rows: list[dict]) -> None:
    fields = ("world", "arm", "estimator", "policy_lift_per_user", "delta_vs_behavior",
              "policy_regret_vs_oracle", "regret_vs_oracle_ci_low",
              "regret_vs_oracle_ci_high",
              "delta_vs_behavior_ci_low", "delta_vs_behavior_ci_high",
              "delta_vs_shuffled", "delta_vs_shuffled_ci_low",
              "delta_vs_shuffled_ci_high",
              "oracle_capture_ratio", "full_text_retention_ratio",
              "auuc_macro", "auuc_ci_low", "auuc_ci_high", "qini_macro",
              "qini_ci_low", "qini_ci_high", "normalized_qini_macro",
              "normalized_qini_ci_low", "normalized_qini_ci_high")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_analysis(users: list[dict], profiles: list[dict], facts: list[dict],
                 full_text: list[dict], split_sizes: tuple[int, int, int] = SPLIT_SIZES,
                 fit_seeds: tuple[int, ...] = FIT_SEEDS,
                 worlds: tuple[str, ...] = phase1a.WORLDS,
                 bootstrap_draws: int = BOOTSTRAP_DRAWS,
                 stage2_workers: int | None = None) -> tuple[list[dict], dict, list[dict]]:
    workers = stage2_workers or min(STAGE2_WORKERS, len(STAGE2_ARMS) * len(fit_seeds)
                                    * len(worlds))
    return _run_analysis(
        users, profiles, facts, full_text, phase1a, shuffled_test_inputs,
        split_sizes, fit_seeds, worlds, bootstrap_draws, workers)


def _model_calls(users: list[dict], ads: list[dict]):
    profiles, facts, full_text = {}, {}, {}
    batches = [users[i:i + BATCH_SIZE] for i in range(0, len(users), BATCH_SIZE)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {}
        for batch_index, batch in enumerate(batches):
            futures[pool.submit(stage1_user, batch, batch_index)] = ("profile", batch)
            futures[pool.submit(extract_static_facts_batch, batch, batch_index)] = ("facts", batch)
        for user in users:
            futures[pool.submit(score_full_text, user, ads)] = ("full_text", user["user_id"])
        for future in concurrent.futures.as_completed(futures):
            kind, key = futures[future]
            result = future.result()
            if kind == "full_text":
                full_text[key] = result
            else:
                target = profiles if kind == "profile" else facts
                target.update({row["user_id"]: row for row in result})
    order = [user["user_id"] for user in users]
    return ([profiles[user] for user in order], [facts[user] for user in order],
            [full_text[user] for user in order])


def stage1_diagnostics(users: list[dict], profiles: list[dict]) -> dict:
    true_positive = false_positive = false_negative = total_turns = skipped = 0
    missed_transition_count = 0
    transition = {status: [] for status in ("completed", "abandoned", "superseded")}
    lifecycle_counts = {status: 0 for status in ("active", "completed", "abandoned", "superseded")}
    for user, profile in zip(users, profiles, strict=True):
        planned = {event["turn"] for event in user["events"] if event["kind"] != "filler"}
        gated = set(profile["gated_turns"])
        total_turns += len(user["turns"]) // 2
        skipped += len(user["turns"]) // 2 - len(gated)
        true_positive += len(planned & gated)
        false_positive += len(gated - planned)
        false_negative += len(planned - gated)
        status = user["truth"]["status"]
        lifecycle_counts[status] += 1
        if user["truth"]["changed"]:
            transition_snapshot = next(
                (snapshot for snapshot in profile["snapshots"]
                 if snapshot["turn"] == user["truth"]["change_turn"]), None)
            if transition_snapshot is None:
                missed_transition_count += 1
                continue
            old_goal = user["truth"]["goals"][0]
            new_goal = user["truth"]["current_goal"]
            transition[status].append({
                "old_active": transition_snapshot["state"][old_goal]["active_intent"],
                "old_resolved": transition_snapshot["state"][old_goal][
                    "completed_or_owned" if status == "completed"
                    else "abandoned_or_superseded"],
                "replacement_active": transition_snapshot["state"][new_goal]["active_intent"],
            })
    return {
        "gate": {
            "turns": total_turns, "skipped_turns": skipped,
            "skip_rate": skipped / total_turns,
            "precision_vs_scripted_event_labels": true_positive / max(
                1, true_positive + false_positive),
            "recall_vs_scripted_event_labels": true_positive / max(
                1, true_positive + false_negative),
            "true_positive": true_positive, "false_positive": false_positive,
            "false_negative": false_negative,
            "label_limit": "scripted event labels are automated, not independent annotation",
        },
        "missed_transition_count": missed_transition_count,
        "transition_capture_rate": (sum(len(values) for values in transition.values()) /
                                    max(1, sum(lifecycle_counts[s] for s in
                                               ("completed", "abandoned", "superseded")))),
        "lifecycle_user_counts": lifecycle_counts,
        "transition_state_means": {
            status: {
                key: float(np.mean([row[key] for row in values])) if values else None
                for key in ("old_active", "old_resolved", "replacement_active")
            }
            for status, values in transition.items()
        },
    }


def evaluate_stop_gates(summary: list[dict], stage1_cost: float,
                        full_text_cost: float) -> dict:
    target_arms = {"gsur (T-learner)", "gsur (X-learner)"}
    required = {(world, arm) for world in phase1a.WORLDS
                for arm in target_arms}
    present = {(row["world"], row["arm"]) for row in summary}
    if not required.issubset(present):
        raise ValueError("stop gates require both GS-UR estimators in all five worlds")
    for pair in required:
        matches = [row for row in summary if (row["world"], row["arm"]) == pair]
        if len(matches) != 1:
            raise ValueError("stop gates require exactly one row per GS-UR world and estimator")
        for low_key, high_key in (("delta_vs_behavior_ci_low", "delta_vs_behavior_ci_high"),
                                  ("delta_vs_shuffled_ci_low", "delta_vs_shuffled_ci_high")):
            low, high = matches[0][low_key], matches[0][high_key]
            if (not np.isfinite(low) or not np.isfinite(high) or low > high):
                raise ValueError("GS-UR comparison intervals must be finite and ordered")
    if (not np.isfinite(stage1_cost) or stage1_cost < 0
            or not np.isfinite(full_text_cost) or full_text_cost < 0):
        raise ValueError("token costs must be finite and nonnegative")
    statistical_failures = []
    for world in ("medium", "temporal"):
        for row in summary:
            if row["world"] != world or row["arm"] not in (
                "gsur (T-learner)", "gsur (X-learner)"):
                continue
            for baseline, low, high in (
                ("behavior", row["delta_vs_behavior_ci_low"],
                 row["delta_vs_behavior_ci_high"]),
                ("shuffled", row["delta_vs_shuffled_ci_low"],
                 row["delta_vs_shuffled_ci_high"]),
            ):
                if low <= 0 <= high:
                    statistical_failures.append(
                        {"world": world, "estimator": row["estimator"],
                         "comparison": baseline})
    null_gains = [
        {"estimator": row["estimator"], "comparison": baseline}
        for row in summary
        if row["world"] == "null"
        and row["arm"] in ("gsur (T-learner)", "gsur (X-learner)")
        for baseline, low in (("behavior", row["delta_vs_behavior_ci_low"]),
                              ("shuffled", row["delta_vs_shuffled_ci_low"]))
        if low > 0
    ]
    retention = [row for row in summary
                 if row["world"] == "medium"
                 and row["arm"] in ("gsur (T-learner)", "gsur (X-learner)")]
    retention_failures = [
        row["estimator"] for row in retention
        if row["full_text_retention_ratio"] is None
        or not np.isfinite(row["full_text_retention_ratio"])
        or row["full_text_retention_ratio"] < .70
    ]
    token_ratio = stage1_cost / full_text_cost if full_text_cost > 0 else None
    token_cost_failure = token_ratio is not None and token_ratio > .25
    return {
        "medium_temporal_ci_contains_zero": statistical_failures,
        "conditional_null_reliable_gain": null_gains,
        "medium_full_text_retention_under_70_percent": retention_failures,
        "gsur_to_full_text_payload_token_ratio": token_ratio,
        "gsur_to_full_text_token_cost_ratio": token_ratio,
        "gsur_token_cost_over_25_percent": token_cost_failure,
        "token_cost_unavailable": token_ratio is None,
        "pass": not statistical_failures and not null_gains and not retention_failures
        and not token_cost_failure and token_ratio is not None,
    }


def main() -> None:
    global WORKERS, RUN, SPLIT_SIZES, FIT_SEEDS, BOOTSTRAP_DRAWS, HARD_DEADLINE
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick-check", action="store_true")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--hard-cap-seconds", type=int, default=21_600)
    args = parser.parse_args()
    if type(args.workers) is not int or not 1 <= args.workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    WORKERS = args.workers
    if not 1 <= args.hard_cap_seconds <= MAX_HARD_CAP_SECONDS:
        raise ValueError("hard cap must be between 1 second and 16 hours")
    if args.quick_check:
        RUN = ROOT / "runs/gsur-phase1b-30-check-v1"
        SPLIT_SIZES, FIT_SEEDS, BOOTSTRAP_DRAWS = (18, 6, 6), (17,), 100
    if RUN.exists() and not args.resume:
        raise FileExistsError(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "calls").mkdir(exist_ok=True)
    (RUN / "tmp").mkdir(exist_ok=True)
    calls.RUN = RUN
    started = time.monotonic()
    run_started_at, hard_cap_seconds = _load_or_start_run_clock(
        RUN, args.hard_cap_seconds)
    remaining = _remaining_hard_cap_seconds(run_started_at, hard_cap_seconds)
    deadline = started + remaining
    hard_stop = threading.Timer(remaining, _enforce_process_deadline)
    hard_stop.daemon = True
    hard_stop.start()
    HARD_DEADLINE = deadline
    plans = [_generation_plan(index) for index in range(sum(SPLIT_SIZES))]
    batches = [plans[i:i + BATCH_SIZE] for i in range(0, len(plans), BATCH_SIZE)]
    users = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_generate_users_batch, batch, batch_index)
                   for batch_index, batch in enumerate(batches)]
        for future in concurrent.futures.as_completed(futures):
            users.extend(future.result())
    users.sort(key=lambda row: int(row["user_id"].split("-")[-1]))
    ads = catalog()
    profiles, facts, full_text = _model_calls(users, ads)
    _jsonl(RUN / "users.jsonl", users)
    _jsonl(RUN / "profiles.jsonl", profiles)
    _jsonl(RUN / "static-facts.jsonl", facts)
    _jsonl(RUN / "full-text-scores.jsonl", full_text)
    rows, exact = phase1a.build_rows(users, profiles, split_sizes=SPLIT_SIZES)
    fact_by_id = {record["user_id"]: set(record["categories"]) for record in facts}
    for row in rows:
        row["hard_fact_match"] = float(row["category"] in fact_by_id[row["user_id"]])
    _jsonl(RUN / "observations.jsonl", rows)
    _jsonl(RUN / "potential-outcomes.jsonl", exact)
    if time.monotonic() >= deadline:
        raise TimeoutError("hard cap reached before Stage 2")
    stage2_started = time.monotonic()
    stage2_worker_count = min(
        STAGE2_WORKERS, len(STAGE2_ARMS) * len(FIT_SEEDS) * len(phase1a.WORLDS))
    summary, details, scores = run_analysis(
        users, profiles, facts, full_text, split_sizes=SPLIT_SIZES,
        fit_seeds=FIT_SEEDS, worlds=phase1a.WORLDS,
        bootstrap_draws=BOOTSTRAP_DRAWS, stage2_workers=stage2_worker_count)
    stage2_elapsed_seconds = time.monotonic() - stage2_started
    _write_summary(RUN / "summary.csv", summary)
    _jsonl(RUN / "test-tau-scores.jsonl", scores)
    (RUN / "metrics.json").write_text(
        json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    summary_name = ("gsur-phase1b-30-check-v1.csv" if args.quick_check
                    else "gsur-phase1b-3000-v1.csv")
    _write_summary(result_dir / summary_name, summary)
    call_groups = _all_call_groups(RUN / "calls")
    usage = {key: _token_usage({key: value}) for key, value in call_groups.items()}
    total = _token_usage({"all": [call for records in call_groups.values()
                                  for call in records]})
    stop_gates = evaluate_stop_gates(
        summary, usage["stage1"]["payload_total_tokens"],
        usage["full_text"]["payload_total_tokens"])
    stop_gates["raw_billed_cli_token_ratio"] = (
        usage["stage1"]["total_tokens"] / usage["full_text"]["total_tokens"]
        if usage["full_text"]["total_tokens"] else None)
    stop_gates["raw_billed_cli_cost_ratio"] = (
        usage["stage1"]["estimated_cost_usd"] / usage["full_text"]["estimated_cost_usd"]
        if usage["full_text"]["estimated_cost_usd"] else None)
    unique_records = {}
    for records in call_groups.values():
        for record in records:
            identity = record.get("call_id", id(record))
            unique_records[identity] = record
    latencies = [record["latency_seconds"] for record in unique_records.values()]
    latency_by_group = {}
    for name, records in call_groups.items():
        selected_records = {
            record.get("call_id", id(record)): record for record in records
        }
        latency_by_group[name] = {
            "mean": float(np.mean([row["latency_seconds"]
                                   for row in selected_records.values()])),
            "p95": float(np.percentile([row["latency_seconds"]
                                        for row in selected_records.values()], 95)),
            "max": float(np.max([row["latency_seconds"]
                                 for row in selected_records.values()])),
        }
    stage1_calls = [row for row in unique_records.values()
                    if "-gate" in row.get("call_id", "")
                    or "-state" in row.get("call_id", "")]
    latency_by_group["stage1_gate"] = {
        "mean": float(np.mean([row["latency_seconds"] for row in stage1_calls
                               if "-gate" in row.get("call_id", "")])),
        "p95": float(np.percentile([row["latency_seconds"] for row in stage1_calls
                                    if "-gate" in row.get("call_id", "")], 95)),
    }
    latency_by_group["stage1_state_update"] = {
        "mean": float(np.mean([row["latency_seconds"] for row in stage1_calls
                               if "-state" in row.get("call_id", "")])),
        "p95": float(np.percentile([row["latency_seconds"] for row in stage1_calls
                                    if "-state" in row.get("call_id", "")], 95)),
    }
    sources = (Path(__file__), Path(phase1a.__file__), Path(calls.__file__),
               ROOT / "src/simulation/ad_decision_study.py",
               ROOT / "src/evaluation/gsur_phase1b.py",
               ROOT / "src/evaluation/uplift_ranking.py")
    snapshot = RUN / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    hashes = {}
    for source in sources:
        shutil.copy2(source, snapshot / source.name)
        hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    code_version = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                                  cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    manifest = {
        "status": "completed", "phase": "1B", "users": sum(SPLIT_SIZES),
        "hard_cap_seconds": hard_cap_seconds,
        "stage2_elapsed_seconds": stage2_elapsed_seconds,
        "stage2_worker_count": stage2_worker_count,
        "ads": len(ads), "worlds": list(phase1a.WORLDS),
        "split_users": dict(zip(("train", "validation", "test"), SPLIT_SIZES, strict=True)),
        "fit_seeds": list(FIT_SEEDS), "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": 117, "shuffle_seed": 29,
        "conversation_seed": 20261208, "outcome_seed": 20261208,
        "treatment_assignment_seed_rule": "8128 + user_index*1009 + ad_index",
        "command": ["uv", "run", "--no-project", "python", "-m",
                    "experiments.run_gsur_phase1b", *sys.argv[1:]],
        "arms": ["Behavior-Only", "Behavior + Static Hard Facts",
                 "Behavior + Shuffled Chat State", "GS-UR",
                 "Full-Text LLM Ceiling", "Bayes State Oracle"],
        "estimators": ["T-learner", "X-learner"],
        "calls": {key: usage[key]["calls"] for key in call_groups},
        "call_usage": usage, "total_call_usage": total,
        "monthly_serving_costs": monthly_serving_costs(
            usage["stage1"], usage["full_text"], sum(SPLIT_SIZES)),
        "monthly_serving_costs_basis": (
            "per-user API token cost: one Stage-1 refresh per synthetic user-month "
            "and one full-text request per impression"),
        "stop_gate_result": stop_gates,
        "malformed_attempts": sum(bool(record.get("invalid_response"))
                                   for record in unique_records.values()),
        "calls_with_recovered_prefix": sum(bool(record.get("response_prefix_recovered"))
                                            for record in unique_records.values()),
        "call_latency_seconds": {
            "mean": float(np.mean(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "max": float(np.max(latencies)),
        },
        "call_latency_seconds_by_group": latency_by_group,
        "elapsed_seconds": time.time() - run_started_at,
        "run_started_at_epoch": run_started_at,
        "elapsed_seconds_current_process": time.monotonic() - started,
        "stage1_diagnostics": stage1_diagnostics(users, profiles),
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "sklearn": sklearn.__version__},
        "code_version": code_version, "source_sha256": hashes,
        "token_price_basis_usd_per_million": {
            "input": .10, "cached_input": .01, "output": .50},
        "synthetic_value_units": "one paired binary outcome difference, not dollars",
        "user_month_assumption": "one 20-turn synthetic conversation represents one user-month",
        "validation_policy": "all Stage 2 model and regularization choices use validation rows only",
        "rate_limit_retry_policy": "up to three retries with 1, 2, and 4 second backoff",
    }
    (RUN / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hard_stop.cancel()


if __name__ == "__main__":
    main()

