"""Deterministic synthetic users for the conversation and advertising study."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from datetime import datetime, timezone

CATEGORIES = ("outdoor", "home", "fitness", "technology", "books", "travel", "cooking", "pets")
ATTRIBUTES = ("lightweight", "durable", "compact", "reusable", "colorful", "adjustable")
PRODUCTS = (
    ("trail backpack", "camping lantern", "walking poles", "rain jacket", "water bottle", "camping mat"),
    ("desk lamp", "storage basket", "shelf organizer", "throw blanket", "wall clock", "plant pot"),
    ("exercise mat", "resistance band", "jump rope", "foam roller", "gym bag", "fitness towel"),
    ("wireless mouse", "keyboard", "laptop stand", "USB hub", "desk charger", "webcam"),
    ("history book", "mystery novel", "cookbook", "field guide", "notebook", "book light"),
    ("travel pillow", "luggage tag", "packing cubes", "travel adapter", "weekender bag", "map case"),
    ("mixing bowl", "cutting board", "measuring cups", "baking pan", "spatula", "food container"),
    ("dog lead", "pet bowl", "pet brush", "pet toy", "pet bed", "treat pouch"),
)


def catalog() -> list[dict]:
    """Create a small, fixed product catalog with non-identifying content."""
    result = []
    for cat_index, category in enumerate(CATEGORIES):
        for index, name in enumerate(PRODUCTS[cat_index]):
            result.append({
                "id": f"{category}-{index}",
                "category": category,
                "name": name,
                "price": 15 + 10 * index + 5 * (cat_index % 3),
                "attributes": [ATTRIBUTES[index], ATTRIBUTES[(index + 2) % len(ATTRIBUTES)]],
                "description": f"A {ATTRIBUTES[index]} {name} for everyday use.",
            })
    return result


class _TracedRandom(random.Random):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.draws: list[dict] = []

    def random(self) -> float:
        value = super().random()
        self.draws.append({"method": "random", "value": value})
        return value

    def getrandbits(self, bits: int) -> int:
        value = super().getrandbits(bits)
        self.draws.append({"method": "getrandbits", "bits": bits, "value": value})
        return value


def _stream_seed(seed: int, user_index: int, stream: int) -> int:
    return seed * 1_000_003 + user_index * 101 + stream


def _rng(seed: int, user_index: int, stream: int) -> _TracedRandom:
    return _TracedRandom(_stream_seed(seed, user_index, stream))


def persona(seed: int, index: int, split: str) -> dict:
    rng = _rng(seed, index, 1)
    interests = rng.sample(list(CATEGORIES), 3)
    first_goal = rng.choice(CATEGORIES)
    changes_goal = rng.random() < 0.5
    current_goal = (
        rng.choice([c for c in CATEGORIES if c != first_goal])
        if changes_goal else first_goal
    )
    return {
        "user_id": f"user-{index:05d}",
        "split": split,
        "interests": interests,
        "first_goal": first_goal,
        "current_goal": current_goal,
        "goal_change_month": 5 if changes_goal else None,
        "monthly_budget": rng.choice([50, 75, 100, 150]),
        "random_draws": rng.draws.copy(),
    }


def behavior(person: dict, items: list[dict], rng: random.Random) -> list[dict]:
    history = []
    owned: set[str] = set()
    order = 0
    for month in range(1, 7):
        remaining = person["monthly_budget"]
        for _ in range(2):
            category = rng.choice(person["interests"] if rng.random() < 0.7 else CATEGORIES)
            history.append({
                "month": month, "order": order,
                "timestamp": datetime(2026, month, 1 + order // 24,
                                      order % 24, tzinfo=timezone.utc).isoformat(),
                "action": "search", "category": category,
            })
            order += 1
        for _ in range(4):
            category = rng.choice(person["interests"] if rng.random() < 0.7 else CATEGORIES)
            item = rng.choice([p for p in items if p["category"] == category])
            for action in ("view", "cart", "purchase"):
                if action == "cart" and rng.random() >= 0.35:
                    break
                if action == "purchase":
                    if rng.random() >= 0.35 or item["price"] > remaining or item["id"] in owned:
                        break
                    remaining -= item["price"]
                    owned.add(item["id"])
                history.append({
                    "month": month,
                    "order": order,
                    "timestamp": datetime(2026, month, 1 + order // 24,
                                           order % 24, tzinfo=timezone.utc).isoformat(),
                    "action": action,
                    "category": category,
                    "product_id": item["id"],
                })
                order += 1
    return history


def indicators(history: list[dict], item: dict, by_id: dict[str, dict]) -> dict[str, int]:
    views = [by_id[e["product_id"]] for e in history if e["action"] == "view"]
    categories = Counter(p["category"] for p in views)
    attributes = Counter(a for p in views for a in p["attributes"])
    top_category = min(categories, key=lambda x: (-categories[x], x)) if categories else None
    top_attribute = min(attributes, key=lambda x: (-attributes[x], x)) if attributes else None
    purchased = {e["product_id"] for e in history if e["action"] == "purchase"}
    return {
        "category": int(item["category"] == top_category),
        "attribute": int(top_attribute in item["attributes"]),
        "affordable": int(bool(views) and item["price"] <= statistics.median(p["price"] for p in views)),
        "owned": int(item["id"] in purchased),
    }


def probability(features: dict, goal_match: int) -> float:
    score = (-2.2 + features["category"] + 0.7 * features["attribute"]
             + 0.5 * features["affordable"] - features["owned"] + 0.8 * goal_match)
    return 1 / (1 + math.exp(-score))


def generate(seed: int, splits: dict[str, int]) -> tuple[list[dict], list[dict]]:
    items = catalog()
    by_id = {item["id"]: item for item in items}
    users = []
    index = 0
    for split, count in splits.items():
        if count <= 0:
            raise ValueError("Each split must have at least one user")
        for _ in range(count):
            person = persona(seed, index, split)
            behavior_rng = _rng(seed, index, 2)
            history = behavior(person, items, behavior_rng)
            exposure_rng = _rng(seed, index, 3)
            signal_rng = _rng(seed, index, 4)
            null_rng = _rng(seed, index, 5)
            impressions = []
            for item in exposure_rng.sample(items, 4):
                flags = indicators(history, item, by_id)
                goal = int(item["category"] == person["current_goal"])
                p_signal = probability(flags, goal)
                p_null = probability(flags, 0)
                signal_draw = signal_rng.random()
                null_draw = null_rng.random()
                impressions.append({
                    "ad_id": item["id"],
                    "features": flags,
                    "signal_label": int(signal_draw < p_signal),
                    "null_label": int(null_draw < p_null),
                    "signal_draw": signal_draw,
                    "null_draw": null_draw,
                    "signal_oracle": p_signal,
                    "null_oracle": p_null,
                })
            users.append({
                "persona": person,
                "history": history,
                "impressions": impressions,
                "random_streams": {
                    "persona_seed": _stream_seed(seed, index, 1),
                    "persona_draws": person["random_draws"],
                    "behavior_seed": _stream_seed(seed, index, 2),
                    "behavior_draws": behavior_rng.draws.copy(),
                    "exposure_seed": _stream_seed(seed, index, 3),
                    "signal_label_seed": _stream_seed(seed, index, 4),
                    "null_label_seed": _stream_seed(seed, index, 5),
                    "signal_label_draws": signal_rng.draws.copy(),
                    "null_label_draws": null_rng.draws.copy(),
                    "exposure_draws": exposure_rng.draws.copy(),
                },
            })
            index += 1
    return items, users


def validate_history(user: dict, by_id: dict[str, dict]) -> None:
    person = user["persona"]
    balance = person["monthly_budget"]
    month = 0
    seen_views: set[tuple[int, str]] = set()
    seen_carts: set[tuple[int, str]] = set()
    owned: set[str] = set()
    for order, event in enumerate(user["history"]):
        if (event["order"] != order or event["month"] < 1
                or event["month"] < month or event["month"] > 6):
            raise ValueError("history is not chronological")
        expected_time = datetime(
            2026, event["month"], 1 + order // 24, order % 24, tzinfo=timezone.utc
        ).isoformat()
        if event.get("timestamp") != expected_time:
            raise ValueError("event timestamp disagrees with its month and order")
        if event["month"] != month:
            month, balance = event["month"], person["monthly_budget"]
        if event["action"] == "search":
            if "product_id" in event:
                raise ValueError("search unexpectedly references a product")
            continue
        if event["product_id"] not in by_id:
            raise ValueError("event references an unknown product")
        item = by_id[event["product_id"]]
        if event["category"] != item["category"]:
            raise ValueError("event product and category disagree")
        key = (month, item["id"])
        if event["action"] == "view":
            seen_views.add(key)
        elif event["action"] == "cart":
            if key not in seen_views:
                raise ValueError("cart without view")
            seen_carts.add(key)
        elif event["action"] == "purchase":
            if key not in seen_carts or item["id"] in owned or item["price"] > balance:
                raise ValueError("purchase violates history, ownership, or budget")
            balance -= item["price"]
            owned.add(item["id"])
        else:
            raise ValueError("unknown action")


def validate_users(users: list[dict], by_id: dict[str, dict]) -> None:
    """Check split sizes, user identity, impressions, and coherent histories."""
    seen_ids: set[str] = set()
    split_ids: dict[str, set[str]] = {}
    for user in users:
        person = user["persona"]
        user_id, split = person["user_id"], person["split"]
        if user_id in seen_ids:
            raise ValueError("user IDs must be unique across splits")
        seen_ids.add(user_id)
        split_ids.setdefault(split, set()).add(user_id)
        if person["first_goal"] not in CATEGORIES or person["current_goal"] not in CATEGORIES:
            raise ValueError("user goal is outside the catalog categories")
        change_month = person["goal_change_month"]
        if change_month not in (None, 5):
            raise ValueError("goal change must occur in month five")
        if (change_month is None) != (person["first_goal"] == person["current_goal"]):
            raise ValueError("goal history disagrees with the current goal")
        validate_history(user, by_id)
        impressions = user["impressions"]
        if len(impressions) != 4 or len({row["ad_id"] for row in impressions}) != 4:
            raise ValueError("each user must have four distinct ad impressions")
        streams = user["random_streams"]
        seed_names = ("persona_seed", "behavior_seed", "exposure_seed",
                      "signal_label_seed", "null_label_seed")
        if any(not isinstance(streams.get(name), int) for name in seed_names):
            raise ValueError("random stream seeds are missing")
        if streams["signal_label_seed"] == streams["null_label_seed"]:
            raise ValueError("signal and null worlds require independent label seeds")
        if len(streams["signal_label_draws"]) != 4 or len(streams["null_label_draws"]) != 4:
            raise ValueError("all ad-label random draws must be recorded")
        for impression in impressions:
            if impression["ad_id"] not in by_id:
                raise ValueError("impression references an unknown product")
            if set(impression["features"]) != {"category", "attribute", "affordable", "owned"}:
                raise ValueError("impression has an invalid behavior feature set")
            if any(value not in (0, 1) for value in impression["features"].values()):
                raise ValueError("behavior features must be binary")
            if not 0 <= impression["signal_draw"] < 1 or not 0 <= impression["null_draw"] < 1:
                raise ValueError("label draws are outside the unit interval")
            if impression["signal_label"] != int(impression["signal_draw"] < impression["signal_oracle"]):
                raise ValueError("signal label does not match its recorded draw")
            if impression["null_label"] != int(impression["null_draw"] < impression["null_oracle"]):
                raise ValueError("null label does not match its recorded draw")
    if sum(map(len, split_ids.values())) != len(users):
        raise ValueError("split membership is inconsistent")
