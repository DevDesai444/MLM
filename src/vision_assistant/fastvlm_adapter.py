"""FastVLM adapter abstraction."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
from PIL import Image

from .config import Settings


@dataclass
class FastVLMAdapter:
    """
    Adapter with pluggable inference backends.

    - mock: deterministic local fallback for development
    - http: call a local FastVLM inference service
    - fastvlm: direct package integration if installed
    """

    settings: Settings
    _native_model: Any = None

    def infer(self, image: Image.Image, prompt: str) -> str:
        backend = self.settings.fastvlm_backend.lower()

        if backend == "http":
            return self._infer_http(image=image, prompt=prompt)
        if backend == "fastvlm":
            return self._infer_native(image=image, prompt=prompt)
        return self._infer_mock(image=image, prompt=prompt)

    def _infer_http(self, image: Image.Image, prompt: str) -> str:
        payload = {
            "prompt": prompt,
            "image_base64": self._image_to_base64(image),
            "model": self.settings.fastvlm_model,
        }
        response = requests.post(
            self.settings.fastvlm_endpoint,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=45,
        )
        response.raise_for_status()
        body = response.json()
        return str(body.get("text") or body.get("response") or "")

    def _infer_native(self, image: Image.Image, prompt: str) -> str:
        # FastVLM package APIs differ by distribution, so this uses a minimal
        # reflective call pattern.
        try:
            import fastvlm  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "FASTVLM_BACKEND=fastvlm requires the 'fastvlm' package."
            ) from exc

        if self._native_model is None:
            loader = getattr(fastvlm, "load", None)
            if callable(loader):
                self._native_model = loader(self.settings.fastvlm_model)
            else:
                self._native_model = fastvlm

        for candidate in ("generate", "infer", "chat"):
            fn = getattr(self._native_model, candidate, None)
            if callable(fn):
                try:
                    output = fn(image=image, prompt=prompt)
                except TypeError:
                    output = fn(prompt=prompt, image=image)
                return str(output)

        raise RuntimeError(
            "Unable to find a usable inference function on fastvlm backend."
        )

    @staticmethod
    def _infer_mock(image: Image.Image, prompt: str) -> str:
        np_img = np.array(image.convert("L"), dtype=np.float32)
        brightness = float(np_img.mean()) if np_img.size > 0 else 0.0
        density = "bright" if brightness > 150 else "dark" if brightness < 70 else "balanced"
        return (
            f"[mock-fastvlm] The scene looks {density}. "
            f"Prompt understood: '{prompt}'. "
            "Switch FASTVLM_BACKEND to 'http' or 'fastvlm' for real model output."
        )

    @staticmethod
    def _image_to_base64(image: Image.Image) -> str:
        import base64

        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
