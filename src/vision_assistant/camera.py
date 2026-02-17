"""Camera utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_image_from_path(path: str) -> Image.Image:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image not found: {file_path}")
    return Image.open(file_path).convert("RGB")


def capture_frame_from_webcam(camera_index: int = 0) -> Image.Image:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for webcam capture. Install optional dependency: "
            "pip install 'vision-federated-assistant[camera]'"
        ) from exc

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera_index}")

    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Failed to capture frame from webcam")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.array(frame_rgb), mode="RGB")
