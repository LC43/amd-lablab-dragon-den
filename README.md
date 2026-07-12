# Dragon Commentary Studio

**AMD AI Hackathon — Track 2: Video Captioning Agent**

A Dockerized AI agent that watches video clips and generates captions in four distinct styles. Built for the AMD Developer Hackathon Act II.

## Quick Start (Docker)

```bash
# 1. Build
docker build -t dragon-commentary .

# 2. Prepare input
mkdir -p input output
cat > input/tasks.json <<EOF
[
  {
    "task_id": "v1",
    "video_url": "https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd_2560_1440_25fps.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
EOF

# 3. Run
docker run --rm \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  -e FIREWORKS_API_KEY="your-key-here" \
  dragon-commentary

# 4. Check results
cat output/results.json
```

**Required env vars:**
| Variable | Description |
|---|---|
| `FIREWORKS_API_KEY` | Fireworks AI API key |

**Model architecture (two models):**
| Role | Default | Purpose |
|---|---|---|
| Vision | `kimi-k2p6` | Frame analysis + review (vision-capable) |
| Text | `deepseek-v4-pro` | Caption generation (text-only, faster) |

Override any model with these env vars:

**Optional env vars:**
| Variable | Default | Description |
|---|---|---|
| `FIREWORKS_MODEL` | `accounts/fireworks/models/kimi-k2p6` | Default (used for both if no override) |
| `FIREWORKS_VISION_MODEL` | *(same as FIREWORKS_MODEL)* | Vision analysis + review |
| `FIREWORKS_TEXT_MODEL` | `accounts/fireworks/models/deepseek-v4-pro` | Caption generation |
| `FIREWORKS_REVIEW_MODEL` | *(same as vision model)* | Vision review pass |
| `FIREWORKS_VALIDATION_MODEL` | `accounts/fireworks/models/deepseek-v4-pro` | Caption quality validation |
| `INPUT_PATH` | `/input/tasks.json` | Task file path |
| `OUTPUT_PATH` | `/output/results.json` | Output file path |
| `CACHE_DIR` | `/cache` | Cache directory |
| `WORK_DIR` | `/work` | Working directory |
| `LOG_LEVEL` | `INFO` | Logging level |
| `ENABLE_CACHING` | `true` | Enable disk caching |
| `MAX_TOTAL_DURATION_SEC` | `600` | Hard timeout per task (10 min) |
| `MAX_VISION_FRAMES` | `24` | Max frames sent to vision model |
| `VISION_BATCH_SIZE` | `16` | Frames per vision API call |

## Input Format (`/input/tasks.json`)

```json
[
  {
    "task_id": "v1",
    "video_url": "https://example.com/clip.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

## Output Format (`/output/results.json`)

```json
[
  {
    "task_id": "v1",
    "captions": {
      "formal": "A professional, factual description of the video content.",
      "sarcastic": "A dry, lightly mocking take on what's happening.",
      "humorous_tech": "A funny caption with programming/tech references.",
      "humorous_non_tech": "Everyday humor with no technical jargon."
    }
  }
]
```

## Competition Rules

- ✅ Reads `/input/tasks.json`, writes `/output/results.json`
- ✅ Supports all four required styles (`formal`, `sarcastic`, `humorous_tech`, `humorous_non_tech`)
- ✅ Hard 10-minute timeout per task (configurable via `MAX_TOTAL_DURATION_SEC`)
- ✅ Exit code 0 on success, non-zero on failure
- ✅ Valid JSON output with all styles per clip
- ✅ Image size 1.37GB (under 10GB limit)
- ✅ Generalizes beyond example clips

## Submission

Push to GitHub Container Registry and submit the image reference:

```bash
# 1. Authenticate (create a token at github.com/settings/tokens → write:packages)
echo "ghp_your_token" | docker login ghcr.io -u your_username --password-stdin

# 2. Tag & push
docker tag dragon-commentary ghcr.io/your-username/dragon-commentary:latest
docker push ghcr.io/your-username/dragon-commentary:latest
```

Then enter `ghcr.io/your-username/dragon-commentary:latest` in the submission field.

## Architecture

```
tasks.json → Downloader → FFmpeg → Scene Detection
                                        ↓
                                  Representative Frames → Dragon A (Vision) ─┐
                                        ↓                                    │
                                     Audio Track → Whisper (Transcript) ────┤
                                                                             ↓
                                                                      Merger → Canonical JSON
                                                                             ↓
                                                                      Dragon B (Caption Gen)
                                                                             ↓
                                                                      Caption Validator (retry loop)
                                                                             ↓
                                                                     results.json
```

- **Dragon A (Vision)**: Two-model vision pipeline — **kimi-k2p6** for both initial analysis (low-detail) and review pass (high-detail). Extracts structured JSON (subjects, actions, objects, OCR, camera). Dual-pass + cross-batch OCR filter reduces hallucinations.
- **Whisper**: Audio transcription via `faster-whisper`
- **Merger**: Combines visual observations and audio transcript into a unified canonical JSON
- **Dragon B (Text)**: **deepseek-v4-pro** generates styled captions (Trí Long, Lão Quân, Gemma Trí Tech, Du Rong) from the canonical JSON, with a validator/critic loop that retries low-quality outputs
- **Validation**: Each caption is scored (0-5) by an LLM judge; captions below threshold are revised
- **Timeout**: Hard 10-minute limit enforced per task — `TimeoutError` with graceful failure

## Local Development (no Docker)

```bash
pip install -r requirements.txt

# Run the CLI agent
python -m app.main

# Or run the web UI
uvicorn app.web:app --reload --host 127.0.0.1 --port 5173
```

Create a `.env` file in the project root with your `FIREWORKS_API_KEY` to power the pipeline outside Docker.

## Testing

```bash
pytest tests/ -v
```

## Styles & Dragons

| Style | Dragon | Tone |
|---|---|---|
| `formal` | Trí Long | Professional, objective, factual data analyst |
| `sarcastic` | Lão Quân | Dry, ironic, lightly mocking ancient dragon |
| `humorous_tech` | Gemma Trí Tech | Funny, tech/programming references, dragoness engineer |
| `humorous_non_tech` | Du Rong | Funny, everyday humour, young dragon with fake ancient wisdom |

## Project Structure

```
app/              # Core pipeline components
├── main.py       # CLI entrypoint
├── pipeline.py   # Orchestrator
├── downloader.py # Video downloader
├── extractor.py  # FFmpeg frame/audio extraction
├── scenes.py     # Scene detection
├── sampler.py    # Adaptive frame sampling
├── vision.py     # Dragon A — VLM analysis
├── whisper.py    # Audio transcription
├── merger.py     # Merge vision + audio
├── caption.py    # Dragon B — style-specific caption gen
├── validator.py  # Caption quality validation
├── prompts.py    # LLM prompt templates
├── styles.py     # Dragon persona loader
├── config.py     # Configuration
├── cache.py      # Disk caching
├── utils.py      # JSON repair, helpers
├── web.py        # FastAPI web server
└── resources/    # Style reference examples
assets/dragons/   # Dragon profiles, sprites, animations
htdocs/           # Web UI frontend
tests/            # Test suite
Dockerfile        # Competition build
```
