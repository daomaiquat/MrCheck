"""Chạy API MrCheck: `python -X utf8 -m scripts.run_api [--host --port]`."""

import argparse
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy API MrCheck")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    env_file = Path(__file__).resolve().parents[1] / ".env"
    uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload,
                env_file=str(env_file) if env_file.is_file() else None)


if __name__ == "__main__":
    main()
