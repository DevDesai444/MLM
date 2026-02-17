"""Run local API server."""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run("vision_assistant.api:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    main()
