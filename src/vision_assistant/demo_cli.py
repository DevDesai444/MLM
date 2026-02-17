"""CLI demo for local vision assistant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assistant import VisionAssistant
from .camera import capture_frame_from_webcam, load_image_from_path
from .config import get_settings
from .personalization import InteractionExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-device camera assistant demo")
    parser.add_argument("--query", required=True, help="User query text")
    parser.add_argument("--image", help="Path to an image file")
    parser.add_argument("--webcam", action="store_true", help="Capture one frame from webcam")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--feedback-intent",
        help="Optional label to train local personalization on this query (e.g., read_text)",
    )
    parser.add_argument(
        "--train-jsonl",
        help="Optional JSONL file of {'command':..., 'intent':...} for local warmup training",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Epochs for local train-jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    assistant = VisionAssistant(settings=settings)

    if args.train_jsonl:
        examples = _load_examples(args.train_jsonl)
        metrics = assistant.personalization.train(examples, epochs=args.epochs)
        assistant.save_personalization_state()
        print(f"Local train complete: {metrics}")

    if args.webcam:
        image = capture_frame_from_webcam(args.camera_index)
    elif args.image:
        image = load_image_from_path(args.image)
    else:
        raise SystemExit("Provide either --image /path/file.jpg or --webcam")

    result = assistant.handle_query(image=image, query=args.query)
    print(f"Device: {result.device_id}")
    print(f"Predicted intent: {result.intent}")
    print(f"Assistant response: {result.response}")

    if args.feedback_intent:
        feedback = [InteractionExample(command=args.query, intent=args.feedback_intent)]
        metrics = assistant.personalization.train(feedback, epochs=1)
        assistant.save_personalization_state()
        print(f"Applied feedback: {metrics}")


def _load_examples(path: str) -> list[InteractionExample]:
    rows: list[InteractionExample] = []
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(path)

    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            rows.append(
                InteractionExample(command=str(payload["command"]), intent=str(payload["intent"]))
            )
    return rows


if __name__ == "__main__":
    main()
