from __future__ import annotations

import argparse

import uvicorn

from ai_scientist.api.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Scientist CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI server")
    serve_parser.add_argument("--config", default=None)
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", default=8000, type=int)

    args = parser.parse_args()

    if args.command == "serve":
        app = create_app(args.config)
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
