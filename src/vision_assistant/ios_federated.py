"""Federated aggregation for iOS token-weight personalization updates."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class IOSGlobalIntentState:
    intent_token_weights: dict[str, dict[str, float]]
    total_examples: int


def load_global_state(path: str) -> IOSGlobalIntentState:
    if not os.path.exists(path):
        return IOSGlobalIntentState(intent_token_weights={}, total_examples=0)

    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    weights = payload.get("intent_token_weights", {})
    total = int(payload.get("total_examples", 0))
    normalized = {
        str(intent): {str(token): float(weight) for token, weight in token_map.items()}
        for intent, token_map in weights.items()
    }
    return IOSGlobalIntentState(intent_token_weights=normalized, total_examples=max(0, total))


def save_global_state(path: str, state: IOSGlobalIntentState) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    payload = {
        "intent_token_weights": state.intent_token_weights,
        "total_examples": state.total_examples,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def aggregate_update(
    state: IOSGlobalIntentState,
    local_weights: dict[str, dict[str, float]],
    local_examples: int,
) -> IOSGlobalIntentState:
    local_examples = int(local_examples)
    if local_examples <= 0:
        return state

    old_total = state.total_examples
    new_total = old_total + local_examples
    merged: dict[str, dict[str, float]] = {}

    intent_names = set(state.intent_token_weights.keys()) | set(local_weights.keys())
    for intent in intent_names:
        global_map = state.intent_token_weights.get(intent, {})
        local_map = local_weights.get(intent, {})
        token_names = set(global_map.keys()) | set(local_map.keys())

        merged_tokens: dict[str, float] = {}
        for token in token_names:
            global_weight = float(global_map.get(token, 0.0))
            local_weight = float(local_map.get(token, 0.0))
            averaged = ((global_weight * old_total) + (local_weight * local_examples)) / new_total
            merged_tokens[token] = averaged
        merged[intent] = merged_tokens

    return IOSGlobalIntentState(intent_token_weights=merged, total_examples=new_total)
