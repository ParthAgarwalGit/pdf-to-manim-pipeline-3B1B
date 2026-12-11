"""pdf2manim Studio render worker.

Claims jobs from the Studio API, runs the pipeline CLI on this PC, and uploads
the finished video. Run it with ``python -m src.web_worker [--once] [--config PATH]``.
See docs/web-worker.md.
"""

__version__ = "1.0.0"
