"""FastAPI application."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from .assistant import VisionAssistant
from .config import get_settings
from .federated import (
    deserialize_parameters,
    fedavg,
    local_train_round,
    serialize_parameters,
)
from .ios_federated import aggregate_update, load_global_state, save_global_state
from .models import (
    ClientUpdatePayload,
    FederatedAggregateRequest,
    FederatedAggregateResponse,
    FederatedLocalTrainRequest,
    FederatedLocalTrainResponse,
    HealthResponse,
    IOSFederatedGlobalModel,
    IOSFederatedIntentUpdateRequest,
    IOSFederatedPushResponse,
    VisionQueryResponse,
)
from .personalization import InteractionExample

settings = get_settings()
assistant = VisionAssistant(settings=settings)
app = FastAPI(title="Vision Federated Assistant", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/vision-query", response_model=VisionQueryResponse)
async def vision_query(query: str = Form(...), image: UploadFile = File(...)) -> VisionQueryResponse:
    try:
        data = await image.read()
        pil_image = Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    result = assistant.handle_query(image=pil_image, query=query)
    return VisionQueryResponse(device_id=result.device_id, intent=result.intent, response=result.response)


@app.post("/federated/local-train", response_model=FederatedLocalTrainResponse)
def federated_local_train(payload: FederatedLocalTrainRequest) -> FederatedLocalTrainResponse:
    global_params = None
    if payload.global_parameters is not None:
        try:
            global_params = deserialize_parameters(payload.global_parameters)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Invalid global parameters: {exc}") from exc

    interactions = [
        InteractionExample(command=item.command, intent=item.intent) for item in payload.interactions
    ]

    result = local_train_round(
        model=assistant.personalization,
        interactions=interactions,
        global_parameters=global_params,
        epochs=payload.epochs,
    )
    assistant.save_personalization_state()

    return FederatedLocalTrainResponse(
        device_id=settings.device_id,
        num_examples=result.num_examples,
        metrics=result.metrics,
        parameters=serialize_parameters(result.parameters),
    )


@app.post("/federated/aggregate", response_model=FederatedAggregateResponse)
def federated_aggregate(payload: FederatedAggregateRequest) -> FederatedAggregateResponse:
    updates: list[tuple[list[Any], int]] = []
    for update in payload.client_updates:
        parsed = _parse_client_update(update)
        updates.append(parsed)

    try:
        aggregated = fedavg(updates)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Aggregation failed: {exc}") from exc

    return FederatedAggregateResponse(parameters=serialize_parameters(aggregated))


def _parse_client_update(update: ClientUpdatePayload) -> tuple[list[Any], int]:
    params = deserialize_parameters(update.parameters)
    return params, update.num_examples


@app.post("/ios/federated/intent-update", response_model=IOSFederatedPushResponse)
def ios_federated_intent_update(payload: IOSFederatedIntentUpdateRequest) -> IOSFederatedPushResponse:
    try:
        state = load_global_state(settings.ios_federated_state_path)
        updated = aggregate_update(
            state=state,
            local_weights=payload.intent_token_weights,
            local_examples=payload.example_count,
        )
        save_global_state(settings.ios_federated_state_path, updated)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"iOS federated aggregation failed: {exc}") from exc

    generated_at = datetime.now(timezone.utc).isoformat()
    return IOSFederatedPushResponse(
        accepted=True,
        message=f"Accepted update from {payload.device_id}. total_examples={updated.total_examples}",
        global_model=IOSFederatedGlobalModel(
            intent_token_weights=updated.intent_token_weights,
            total_examples=updated.total_examples,
            generated_at=generated_at,
        ),
    )
