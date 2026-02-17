"""On-device personalization head for intent routing."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class InteractionExample:
    command: str
    intent: str


class HashingTextFeaturizer:
    """Deterministic hashing trick featurizer for text commands."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def transform(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[A-Za-z0-9']+", text.lower())
        if not tokens:
            tokens = ["<empty>"]

        for token in tokens:
            digest = hashlib.blake2s(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], byteorder="little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class PersonalizationHead:
    """
    Lightweight softmax classifier that can be trained on-device quickly.

    This acts as an intent router in front of the VLM prompt builder.
    """

    def __init__(
        self,
        intents: tuple[str, ...],
        feature_dim: int = 256,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> None:
        if not intents:
            raise ValueError("intents must not be empty")
        self.intents = intents
        self.intent_to_idx = {intent: idx for idx, intent in enumerate(intents)}
        self.featurizer = HashingTextFeaturizer(dim=feature_dim)
        self.lr = float(learning_rate)
        rng = np.random.default_rng(seed)
        self.weights = (0.01 * rng.standard_normal((len(intents), feature_dim))).astype(np.float32)
        self.bias = np.zeros(len(intents), dtype=np.float32)

    def predict_intent(self, command: str) -> str:
        x = self.featurizer.transform(command)
        probs = self._softmax(self.weights @ x + self.bias)
        idx = int(np.argmax(probs))
        return self.intents[idx]

    def train(self, examples: Iterable[InteractionExample], epochs: int = 1) -> dict[str, float]:
        filtered = [ex for ex in examples if ex.intent in self.intent_to_idx]
        if not filtered:
            return {"num_examples": 0.0, "accuracy": 0.0}

        for _ in range(max(1, int(epochs))):
            for ex in filtered:
                x = self.featurizer.transform(ex.command)
                y = self.intent_to_idx[ex.intent]
                logits = self.weights @ x + self.bias
                probs = self._softmax(logits)
                grad = probs
                grad[y] -= 1.0
                self.weights -= self.lr * np.outer(grad, x)
                self.bias -= self.lr * grad

        return {
            "num_examples": float(len(filtered)),
            "accuracy": float(self.evaluate(filtered)),
        }

    def evaluate(self, examples: Iterable[InteractionExample]) -> float:
        filtered = [ex for ex in examples if ex.intent in self.intent_to_idx]
        if not filtered:
            return 0.0
        correct = 0
        for ex in filtered:
            predicted = self.predict_intent(ex.command)
            correct += int(predicted == ex.intent)
        return correct / len(filtered)

    def get_parameters(self) -> list[np.ndarray]:
        return [self.weights.copy(), self.bias.copy()]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        if len(parameters) != 2:
            raise ValueError("Expected exactly 2 parameters [weights, bias]")
        w, b = parameters
        if w.shape != self.weights.shape:
            raise ValueError(f"weights shape mismatch: expected {self.weights.shape}, got {w.shape}")
        if b.shape != self.bias.shape:
            raise ValueError(f"bias shape mismatch: expected {self.bias.shape}, got {b.shape}")
        self.weights = w.astype(np.float32)
        self.bias = b.astype(np.float32)

    def save(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(path, weights=self.weights, bias=self.bias, intents=np.array(self.intents))

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        payload = np.load(path, allow_pickle=False)
        intents = tuple(str(v) for v in payload["intents"])
        if intents != self.intents:
            raise ValueError("Saved intents do not match current model intents")
        self.weights = payload["weights"].astype(np.float32)
        self.bias = payload["bias"].astype(np.float32)
        return True

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values)
        exp = np.exp(shifted)
        return exp / np.sum(exp)
