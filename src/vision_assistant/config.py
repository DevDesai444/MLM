"""Application configuration."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    fastvlm_backend: str = os.getenv("FASTVLM_BACKEND", "mock").lower()
    fastvlm_endpoint: str = os.getenv("FASTVLM_ENDPOINT", "http://127.0.0.1:9000/generate")
    fastvlm_model: str = os.getenv("FASTVLM_MODEL", "fastvlm-local")
    device_id: str = os.getenv("DEVICE_ID", socket.gethostname())
    feature_dim: int = int(os.getenv("FED_FEATURE_DIM", "256"))
    learning_rate: float = float(os.getenv("FED_LR", "0.08"))
    state_dir: str = os.getenv("STATE_DIR", "data")
    model_state_path: str = os.getenv("MODEL_STATE_PATH", "data/personalization_head.npz")
    ios_federated_state_path: str = os.getenv(
        "IOS_FEDERATED_STATE_PATH", "data/ios_global_intent_weights.json"
    )
    default_intents: tuple[str, ...] = (
        "describe_scene",
        "read_text",
        "find_object",
        "answer_question",
        "general_chat",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
