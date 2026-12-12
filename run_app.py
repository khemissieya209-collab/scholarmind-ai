"""Entrypoint to launch ScholarMind AI (FastAPI backend + modern Web UI)."""

import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scholarmind.config import get_settings


def main() -> None:
    cfg = get_settings()
    uvicorn.run(
        "scholarmind.api.server:app",
        host=cfg.scholarmind_api_host,
        port=cfg.scholarmind_api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
