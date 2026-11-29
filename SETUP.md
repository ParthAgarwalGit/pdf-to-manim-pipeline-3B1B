# PDF to Manim Pipeline - Setup Guide

## Overview

This guide will help you set up and run the PDF-to-Manim pipeline. The V2 pipeline (`pdf2manim convert`) calls real Gemini models when `GEMINI_API_KEY` is set; without it, every stage uses a deterministic local fallback (silent timing audio, a rule-based lesson and scaffold code) so the full flow still runs offline. `--strict-keys` turns a missing key into an error instead.

## Current Status

✅ **Fully Functional (Mock Mode)**
- Full CLI and pipeline flow available for local development
- Complete pipeline orchestration
- File validation and processing
- Scene generation and persistence
- Automated tests and coverage reports available through pytest

⚠️ **Requires API Setup (Production Mode)**
- Vision+OCR Agent: Needs multimodal vision API (GPT-4 Vision, Claude 3 Opus, or Mathpix)
- Script Architect: Needs LLM API for storyboard generation
- Animation Generator: Needs code generation API

## Quick Start (Mock Mode)

### 1. Prerequisites

- **Python 3.10+** installed
- **Git** installed (for version control)
- **pip** package manager

### 2. Installation

```bash
# Clone or navigate to the project directory
cd path/to/pdf-to-manim-pipeline

# Install package with development tools
pip install -e ".[dev]"

# Verify the CLI is installed
pdf2manim --help
```

### 3. Run Tests

```bash
# Run all tests
python -m pytest

# Run with coverage report
python -m pytest --cov-report=html

# Run specific test suite
python -m pytest tests/test_orchestrator.py -v
```

### 4. Process a PDF (Mock Mode)

```python
# example_usage.py
from src.orchestrator.pipeline import Orchestrator, PipelineConfig

# Create orchestrator with configuration
config = PipelineConfig(
    verbosity="medium",
    depth="intermediate",
    audience="undergraduate",
    base_output_dir="output"
)

orchestrator = Orchestrator(config=config)

# Process a PDF file
manifest = orchestrator.run_pipeline(
    pdf_file_path="path/to/your/document.pdf",
    event_source="local"
)

print(f"Pipeline completed with status: {manifest.status}")
print(f"Output directory: {manifest.output_directory}")
print(f"Generated {manifest.successful_scenes} scenes")
```

## Production Setup (Real LLM Integration)

### Required API key

V2 needs one key: `GEMINI_API_KEY`, created in Google AI Studio. Copy `keys.example.env` to
`keys.env` (or `.env`) in the project root; the CLI loads it automatically:

```bash
# keys.env
GEMINI_API_KEY=...
```

That key drives every paid stage. The model ids live in `src/pipeline_v2/model_config.py`:

| Stage | Constant | Model |
|---|---|---|
| Lesson, narration, narration review, brief interpretation | `TEXT_MODEL` | `gemini-4-argon` |
| Low-confidence page OCR (vision) | `OCR_MODEL` | `gemini-4-argon` |
| Manim generation, revision and screenshot-guided repair | `CODE_MODEL` | `gemini-4-argon` |
| Narration audio (Gemini TTS, default voice `Sulafat`) | `TTS_MODEL` | `gemini-3.8-flash-tts` |
| On-camera presenter | `PRESENTER_MODEL` | `gemini-omni-1.2-flash` |

Narration is recorded one beat per Gemini TTS request, so each beat's timing is measured
exactly. Gemini TTS has a small per-minute request quota (10 per model on Tier 1); every
request waits for a slot and a rate-limited request waits the delay the API asks for. On a
higher tier, set `GEMINI_TTS_RPM` in `keys.env` to your quota to record faster.

### Optional keys

```bash
# keys.env
OPENAI_API_KEY=...       # only for --tts-provider openai, or the legacy V1 pipeline
DID_API_KEY=...          # legacy D-ID talking-professor backend
ANTHROPIC_API_KEY=...    # legacy V1 only; V2 does not use Claude

# Optional: AWS S3 for cloud storage triggers
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
S3_BUCKET_NAME=pdf-uploads
```

### Optional: D-ID Talking-Professor Backend

`--render-backend did-avatar` renders each scene as a D-ID talking-avatar
clip instead of a Manim animation. Add the key to `keys.env` (loaded by the
CLI like the other keys; never commit it):

```bash
# keys.env
DID_API_KEY=...          # D_ID_API_KEY is accepted as a legacy alias
```

Then run, with a public HTTPS portrait of a **fictional or licensed** avatar
(D-ID's sample presenters qualify; never a real person's photo without consent):

```bash
pdf2manim convert notes.pdf --render-backend did-avatar \
  --avatar-image-url https://d-id-public-bucket.s3.us-west-2.amazonaws.com/alice.jpg \
  --target-minutes 2 --max-avatar-seconds 180 --strict
```

In this mode D-ID speaks the scene narration with its own native (stock)
voice, so the pipeline **skips TTS** (no OpenAI TTS call) and Manim. Clips
are written to `<run>/avatar/`, concatenated into
`final_with_narration.mp4`, and summarized in the redacted `did_avatar.json`.
Polling defaults (5 s interval, 120 polls, 60 s request timeout) are
`PipelineConfig.did_*` settings.

`--render-backend hybrid` combines both: Manim scenes for visualization, the
D-ID presenter (lip-synced to the pipeline's TTS narration) for explanation,
and split screens for concept introductions. It needs `DID_API_KEY`, an
`OPENAI_API_KEY` (TTS, frame director, comprehension verifier) and the usual
codegen key; see the README's Hybrid section.

### Update Agent Implementations

To enable real LLM calls, you'll need to update these files:

1. **`src/agents/vision_ocr.py`** - Replace mock OCR with real API calls
2. **`src/agents/script_architect.py`** - Replace mock storyboard generation with LLM
3. **`src/agents/animation_generator.py`** - Replace mock code generation with LLM

Example for Vision+OCR Agent:

```python
# In src/agents/vision_ocr.py
import openai
import os

class VisionOCRAgent(Agent):
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        openai.api_key = self.api_key
    
    def _extract_diagram_description(self, image_data):
        # Real API call instead of mock
        response = openai.ChatCompletion.create(
            model="gpt-4-vision-preview",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this diagram in detail:"},
                    {"type": "image_url", "image_url": {"url": image_data}}
                ]
            }],
            temperature=0  # Deterministic
        )
        return response.choices[0].message.content
```

## Optional Dependencies

### For Full Manim Rendering

If you want to render the generated animations:

```bash
# Install Manim Community Edition
pip install manim

# Install LaTeX (required for math rendering)
# Ubuntu/Debian:
sudo apt-get install texlive-full

# macOS:
brew install --cask mactex

# Windows:
# Download and install MiKTeX from https://miktex.org/

# Install FFmpeg (required for video rendering)
# Ubuntu/Debian:
sudo apt-get install ffmpeg

# macOS:
brew install ffmpeg

# Windows:
# Download from https://ffmpeg.org/
```

### For Cloud Storage Integration

```bash
# AWS S3
pip install boto3

# Google Cloud Storage
pip install google-cloud-storage

# Azure Blob Storage
pip install azure-storage-blob
```

## Project Structure

```
pdf-to-manim-pipeline/
├── src/                    # Source code
│   ├── agents/            # 8 agent implementations
│   ├── schemas/           # Pydantic data models
│   ├── orchestrator/      # Pipeline orchestration
│   └── utils/             # Shared utilities
├── tests/                 # Test suite (358 tests)
├── docs/                  # Documentation
├── output/                # Generated animations (runtime)
├── pyproject.toml        # Packaging, CLI, pytest, and lint configuration
├── requirements.txt      # Runtime dependency fallback
├── README.md             # Project overview
└── SETUP.md              # This file
```

## Running the Pipeline

### Choosing a mode

`pdf2manim convert` makes one of two videos. Pass `--mode`, or run it in a terminal without
`--mode` and it asks at the start:

| Mode | Label | What you get |
|---|---|---|
| `brief` (default) | Brief concept visualizer | A short overview of the module: every main concept of the document, shown visually, without full derivations. Each scene takes what its idea needs. Budget $4, up to 12 scenes, up to 60 s of presenter. |
| `deep` | In-depth lecture | Up to about 25 minutes teaching the whole document to a new student: every important concept, the intuition behind each result, its derivation step by step, and worked examples of how to use it. Prerequisites get a sentence, not a scene. Budget $20, up to 24 scenes, up to 120 s of presenter. |

`--max-cost`, `--max-scenes` and `--max-presenter-seconds` override the mode's defaults.

```bash
pdf2manim convert notes.pdf --mode deep -q high --presenter gemini --approve-bridges
```

### Command Line Interface

```bash
# Process a single PDF
pdf2manim convert document.pdf \
    --verbosity high \
    --depth advanced \
    --audience graduate \
    --output-dir ./output

# Generate planning artifacts only
pdf2manim convert document.pdf --dry-run

# Estimate cost before a full run
pdf2manim cost document.pdf
```

### Python API

```python
from src.orchestrator.pipeline import Orchestrator, PipelineConfig

# Configure pipeline
config = PipelineConfig(
    verbosity="high",          # low/medium/high
    depth="advanced",          # introductory/intermediate/advanced
    audience="graduate",       # high-school/undergraduate/graduate
    base_output_dir="output",
    enable_ocr_debug=True      # Save OCR output for debugging
)

# Create orchestrator
orchestrator = Orchestrator(config=config)

# Process PDF
try:
    manifest = orchestrator.run_pipeline(
        pdf_file_path="document.pdf",
        event_source="local"
    )
    
    print(f"✅ Success! Generated {manifest.successful_scenes} scenes")
    print(f"📁 Output: {manifest.output_directory}")
    
    # Render animations with Manim
    for file in manifest.files:
        if file.type == "animation_code":
            print(f"🎬 Render: manim -pql {file.path}")
            
except Exception as e:
    print(f"❌ Pipeline failed: {e}")
```

## Rendering Generated Animations

After the pipeline generates scene files:

```bash
# Navigate to output directory
cd output/document_name/2024-01-15T10-30-00/

# Render a single scene (preview quality, low resolution)
manim -pql scene_001.py Scene_001

# Render high quality
manim -pqh scene_001.py Scene_001

# Render all scenes
for file in scene_*.py; do
    scene_class=$(basename "$file" .py | sed 's/scene_/Scene_/')
    manim -pql "$file" "$scene_class"
done
```

## Troubleshooting

### Common Issues

**1. Import Errors**
```bash
# Ensure you're in the project root
cd path/to/pdf-to-manim-pipeline

# Install in development mode
pip install -e .
```

**2. API Rate Limits**
- The pipeline uses exponential backoff for retries
- Adjust `max_attempts` in retry policies if needed
- Consider caching LLM responses

**3. PDF Validation Failures**
- Ensure PDF is valid (not corrupted)
- Check file size (100KB - 50MB)
- Verify PDF has proper header/trailer

**4. Test Failures**
```bash
# Run tests with verbose output
pytest -vv

# Run specific failing test
pytest tests/test_determinism.py::test_name -vv

# Skip property-based tests (they can be slow)
pytest -k "not property"
```

## Development Workflow

### Running Tests During Development

```bash
# Watch mode (requires pytest-watch)
pip install pytest-watch
ptw

# Run tests on file change
pytest --looponfail

# Generate coverage report
pytest --cov=src --cov-report=html
open htmlcov/index.html
```

### Adding New Features

1. Update requirements in `.kiro/specs/pdf-to-manim-pipeline/requirements.md`
2. Update design in `.kiro/specs/pdf-to-manim-pipeline/design.md`
3. Add tasks to `.kiro/specs/pdf-to-manim-pipeline/tasks.md`
4. Implement feature with tests
5. Run full test suite

## Performance Considerations

### Current Performance (Mock Mode)
- **Ingestion**: < 1 second
- **Validation**: < 1 second
- **Vision+OCR**: < 1 second (mock)
- **Script Architect**: < 1 second (mock)
- **Scene Controller**: < 1 second per scene
- **Persistence**: < 1 second

### Expected Performance (Production Mode)
- **Vision+OCR**: 30 seconds per page (API calls)
- **Script Architect**: 2 minutes for 20-page PDF
- **Animation Generator**: 10 seconds per scene
- **Total**: ~10 minutes for 10-page PDF with 20 scenes

### Optimization Tips
- Enable caching for LLM responses
- Process pages in parallel (Vision+OCR)
- Use faster models for simple content
- Batch API requests where possible

## Cost Estimates (Production Mode)

### OpenAI GPT-4 Vision
- **Vision+OCR**: ~$0.01 per page
- **Script Architect**: ~$0.05 per PDF
- **Animation Generator**: ~$0.02 per scene
- **Total**: ~$0.50 for 10-page PDF with 20 scenes

### Anthropic Claude 3 Opus
- **Similar pricing structure**
- **Slightly lower costs for text-only operations**

## Next Steps

1. ✅ **Test the mock pipeline** - Run tests to verify everything works
2. 🔑 **Get API keys** - Sign up for OpenAI or Anthropic
3. 🔧 **Update agents** - Replace mock implementations with real API calls
4. 📄 **Test with real PDFs** - Process actual academic documents
5. 🎬 **Render animations** - Use Manim to create videos
6. 🚀 **Deploy** - Set up cloud storage triggers for production

## Support

For issues or questions:
- Check the test suite for examples: `tests/`
- Review agent implementations: `src/agents/`
- Read the design document: `.kiro/specs/pdf-to-manim-pipeline/design.md`
- Check determinism documentation: `docs/determinism.md`

## License

[Add your license here]

## Contributors

[Add contributors here]
