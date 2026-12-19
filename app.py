"""Thin CLI entrypoint for the GhostWriter & AM-Sentry interactive Gradio lab."""

from __future__ import annotations

import argparse

from ghostwriter_lab.app import launch_demo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the GhostWriter & AM-Sentry interactive Gradio lab."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address to bind the web server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port number to serve the web UI (default: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public Gradio share link",
    )
    args = parser.parse_args()
    launch_demo(host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
