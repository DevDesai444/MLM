"""Federated learning utilities for personalization head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .personalization import InteractionExample, PersonalizationHead


@dataclass
class LocalUpdateResult:
    parameters: list[np.ndarray]
    num_examples: int
    metrics: dict[str, float]


def deserialize_parameters(raw_parameters: list[Any]) -> list[np.ndarray]:
    if len(raw_parameters) != 2:
        raise ValueError("Expected two arrays [weights, bias]")
    weights = np.array(raw_parameters[0], dtype=np.float32)
    bias = np.array(raw_parameters[1], dtype=np.float32)
    return [weights, bias]


def serialize_parameters(parameters: list[np.ndarray]) -> list[Any]:
    return [parameters[0].tolist(), parameters[1].tolist()]


def local_train_round(
    model: PersonalizationHead,
    interactions: list[InteractionExample],
    global_parameters: list[np.ndarray] | None = None,
    epochs: int = 1,
) -> LocalUpdateResult:
    if global_parameters is not None:
        model.set_parameters(global_parameters)

    metrics = model.train(interactions, epochs=epochs)
    return LocalUpdateResult(
        parameters=model.get_parameters(),
        num_examples=len(interactions),
        metrics=metrics,
    )


def fedavg(client_updates: list[tuple[list[np.ndarray], int]]) -> list[np.ndarray]:
    if not client_updates:
        raise ValueError("client_updates must not be empty")

    total_examples = sum(num_examples for _, num_examples in client_updates)
    if total_examples <= 0:
        raise ValueError("total client examples must be > 0")

    aggregate = [np.zeros_like(client_updates[0][0][0]), np.zeros_like(client_updates[0][0][1])]

    for params, num_examples in client_updates:
        weight = num_examples / total_examples
        aggregate[0] += params[0] * weight
        aggregate[1] += params[1] * weight

    return aggregate


def build_flower_numpy_client(
    model: PersonalizationHead,
    interactions: list[InteractionExample],
    local_epochs: int = 1,
) -> Any:
    """
    Optional Flower integration.

    Install with: `pip install "vision-federated-assistant[fl]"`.
    """

    import flwr as fl  # type: ignore

    class PersonalizationClient(fl.client.NumPyClient):
        def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
            return model.get_parameters()

        def fit(
            self,
            parameters: list[np.ndarray],
            config: dict[str, Any],
        ) -> tuple[list[np.ndarray], int, dict[str, float]]:
            model.set_parameters(parameters)
            epochs = int(config.get("local_epochs", local_epochs))
            metrics = model.train(interactions, epochs=epochs)
            updated = model.get_parameters()
            return updated, len(interactions), metrics

        def evaluate(
            self,
            parameters: list[np.ndarray],
            config: dict[str, Any],
        ) -> tuple[float, int, dict[str, float]]:
            model.set_parameters(parameters)
            accuracy = model.evaluate(interactions)
            loss = 1.0 - accuracy
            return float(loss), len(interactions), {"accuracy": float(accuracy)}

    return PersonalizationClient()
