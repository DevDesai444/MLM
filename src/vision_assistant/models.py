"""Pydantic API models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "vision-federated-assistant"


class VisionQueryResponse(BaseModel):
    device_id: str
    intent: str
    response: str


class InteractionPayload(BaseModel):
    command: str = Field(min_length=1)
    intent: str = Field(min_length=1)


class FederatedLocalTrainRequest(BaseModel):
    global_parameters: list[Any] | None = None
    interactions: list[InteractionPayload] = Field(default_factory=list)
    epochs: int = 1


class FederatedLocalTrainResponse(BaseModel):
    device_id: str
    num_examples: int
    metrics: dict[str, float]
    parameters: list[Any]


class ClientUpdatePayload(BaseModel):
    parameters: list[Any]
    num_examples: int = Field(gt=0)


class FederatedAggregateRequest(BaseModel):
    client_updates: list[ClientUpdatePayload] = Field(min_length=1)


class FederatedAggregateResponse(BaseModel):
    parameters: list[Any]


class IOSFederatedIntentUpdateRequest(BaseModel):
    device_id: str = Field(min_length=1)
    example_count: int = Field(ge=0)
    intent_token_weights: dict[str, dict[str, float]]
    sent_at: str | None = None


class IOSFederatedGlobalModel(BaseModel):
    intent_token_weights: dict[str, dict[str, float]]
    total_examples: int
    generated_at: str


class IOSFederatedPushResponse(BaseModel):
    accepted: bool
    message: str
    global_model: IOSFederatedGlobalModel | None = None
