"""Quick end-to-end test runner — loads keys.env and runs the pipeline."""

import os
import sys
import time
import traceback
from pathlib import Path

# Load API keys before any agent imports
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / "keys.env", override=True)

print(f"OPENAI_API_KEY:    {'SET' if os.getenv('OPENAI_API_KEY') else 'MISSING'}")
print(f"ANTHROPIC_API_KEY: {'SET' if os.getenv('ANTHROPIC_API_KEY') else 'MISSING'}")
print()

from src.orchestrator.pipeline import Orchestrator, PipelineConfig, PipelineAbortError
from src.utils.cost_tracker import CostTracker

PDF_PATH = str(Path(__file__).parent / "test_trig_3pages.pdf")
OUTPUT_DIR = str(Path(__file__).parent / "test_output")

def main():
    print("=" * 60)
    print("PDF-to-Manim Pipeline — End-to-End Test")
    print("=" * 60)
    print(f"Input:  {PDF_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print()

    config = PipelineConfig(
        verbosity="medium",
        depth="introductory",
        audience="undergraduate",
        base_output_dir=OUTPUT_DIR,
        enable_ocr_debug=True,
        strict=False,  # APIs unreachable in sandbox; use mock fallbacks
    )

    cost_tracker = CostTracker.get_instance()
    cost_tracker.reset()

    orchestrator = Orchestrator(config=config)

    start = time.time()
    try:
        print("Running pipeline...")
        print()
        manifest = orchestrator.run_pipeline(
            pdf_file_path=PDF_PATH,
            event_source="local",
        )
        elapsed = time.time() - start

        print()
        print("=" * 60)
        print("PIPELINE COMPLETED")
        print("=" * 60)
        print(f"Status:          {manifest.status}")
        print(f"Output dir:      {manifest.output_directory}")
        print(f"Total scenes:    {manifest.total_scenes}")
        print(f"Successful:      {manifest.successful_scenes}")
        print(f"Failed:          {manifest.total_scenes - manifest.successful_scenes}")
        print(f"Success rate:    {manifest.scene_success_rate:.0%}")
        print(f"Duration:        {elapsed:.1f}s")
        print()

        if manifest.files:
            print("Generated files:")
            for f in manifest.files:
                print(f"  [{f.type:18s}] {f.path}  ({f.size_bytes:,} bytes)")
        print()

        # Cost report
        total_cost = cost_tracker.get_total_cost()
        print(f"Estimated cost: ${total_cost:.4f} USD")
        breakdown = cost_tracker.get_breakdown()
        if breakdown.get("by_model"):
            for model, cost in breakdown["by_model"].items():
                print(f"  {model}: ${cost:.4f}")
        print()

        # List actual files on disk
        out_path = Path(manifest.output_directory)
        if out_path.exists():
            print("Files on disk:")
            for p in sorted(out_path.rglob("*")):
                if p.is_file():
                    print(f"  {p.relative_to(out_path)}  ({p.stat().st_size:,} bytes)")

    except PipelineAbortError as e:
        elapsed = time.time() - start
        print()
        print(f"PIPELINE ABORTED at stage '{e.stage}' after {elapsed:.1f}s")
        print(f"  Error: [{e.error_code}] {e.message}")
        if e.context:
            for k, v in e.context.items():
                print(f"  {k}: {v}")
        sys.exit(1)

    except Exception as e:
        elapsed = time.time() - start
        print()
        print(f"PIPELINE FAILED after {elapsed:.1f}s")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
