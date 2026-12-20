from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence

from subtitle_extractor.batch import BatchExtractor
from subtitle_extractor.config import get_settings
from subtitle_extractor.mounting import ensure_input_mount


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtitle-extractor",
        description="Scan the configured media directory once and extract source subtitles.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    subparsers = parser.add_subparsers(dest="command")
    scan = subparsers.add_parser("scan", help="Scan once, process pending media, then exit")
    scan.add_argument(
        "--status",
        action="append",
        choices=("pending", "failed", "processing", "complete", "no_speech"),
        help="Only select existing tasks with these statuses; repeat to combine",
    )
    one = subparsers.add_parser("extract-one", help="Extract exactly one media-relative path")
    one.add_argument("media_relative_path")
    detect = subparsers.add_parser("detect-speech", help="Check speech without running ASR")
    detect.add_argument("media_relative_path")
    subparsers.add_parser("api", help="Start the optional FastAPI service")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()

    try:
        ensure_input_mount(settings)
    except Exception as exc:
        logging.getLogger(__name__).exception("Input mount check failed")
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 2

    if args.command == "api":
        import uvicorn

        uvicorn.run(
            "subtitle_extractor.api:app",
            host=settings.host,
            port=settings.port,
            reload=False,
        )
        return 0

    try:
        extractor = BatchExtractor(settings)
        if args.command == "detect-speech":
            stats = extractor.detect_speech(args.media_relative_path)
            status = "speech" if stats.speech_regions else "no_speech"
            print(json.dumps({"status": status, **stats.model_dump()}))
            return 0
        if args.command == "extract-one":
            summary = extractor.run_one(args.media_relative_path)
        else:
            statuses = getattr(args, "status", None)
            summary = extractor.run(set(statuses)) if statuses else extractor.run()
    except Exception as exc:
        logging.getLogger(__name__).exception("Batch scan failed")
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 2

    print(json.dumps({"status": "complete", **summary.as_dict()}, ensure_ascii=False))
    return 1 if summary.failed else 0


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
