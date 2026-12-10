"""python -m src.web_worker [--once] [--config PATH]"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path
from typing import Optional

from .config import DEFAULT_CONFIG


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.web_worker",
        description="pdf2manim Studio render worker: claims jobs from the Studio API, runs the "
                    "pipeline on this PC and uploads the finished videos.",
    )
    parser.add_argument("--once", action="store_true",
                        help="Run one recovery + claim cycle (a claimed job runs to the end), then exit.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, metavar="PATH",
                        help="The worker.env file (default: %(default)s).")
    return parser.parse_args(argv)


def _stop(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    from .config import ConfigError, load_config
    from .ledger import LedgerError

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    # Imported here so --help doesn't pay for the pipeline's imports.
    from .scrub import close_logging, setup_logging
    from .worker import Worker, log

    try:
        worker = Worker(config)
    except LedgerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    setup_logging(config.work_dir, lambda: worker.secret_values)
    signal.signal(signal.SIGTERM, _stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _stop)
    try:
        worker.run(once=args.once)
        return 0
    except KeyboardInterrupt:
        if worker.job_id:
            log.info("Stopped; %s stays running on the site and resumes on the next start",
                     worker.job_id)
        else:
            log.info("Stopped")
        return 130
    finally:
        worker.close()
        close_logging()


if __name__ == "__main__":
    sys.exit(main())
