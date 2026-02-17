"""Core assistant orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .config import Settings
from .fastvlm_adapter import FastVLMAdapter
from .personalization import PersonalizationHead


@dataclass
class AssistantResult:
    device_id: str
    intent: str
    response: str


class VisionAssistant:
    """Local-first assistant that routes and answers camera-aware queries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.fastvlm = FastVLMAdapter(settings=settings)
        self.personalization = PersonalizationHead(
            intents=settings.default_intents,
            feature_dim=settings.feature_dim,
            learning_rate=settings.learning_rate,
        )
        try:
            self.personalization.load(settings.model_state_path)
        except ValueError:
            # Ignore incompatible saved head and start with fresh weights.
            pass

    def handle_query(self, image: Image.Image, query: str) -> AssistantResult:
        intent = self.personalization.predict_intent(query)
        prompt = self._build_prompt(query=query, intent=intent)
        response = self.fastvlm.infer(image=image, prompt=prompt)
        return AssistantResult(device_id=self.settings.device_id, intent=intent, response=response)

    def save_personalization_state(self) -> None:
        self.personalization.save(self.settings.model_state_path)

    @staticmethod
    def _build_prompt(query: str, intent: str) -> str:
        intent_instruction = {
            "describe_scene": "Describe the scene in concise spoken-language style.",
            "read_text": "Read and summarize visible text.",
            "find_object": "Locate and describe the requested object if visible.",
            "answer_question": "Answer the visual question using what the camera sees.",
            "general_chat": "Respond conversationally with camera context when relevant.",
        }.get(intent, "Respond usefully based on the camera input.")
        return f"Intent={intent}. {intent_instruction} UserQuery={query}"
