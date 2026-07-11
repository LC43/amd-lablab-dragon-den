# Dragon Commentary Studio

Python video-captioning agent with an optional local web UI for watching generated captions as dragon commentary over the video.

## CLI Agent

The original hackathon entrypoint still reads tasks and writes results:

```bash
python -m app.main
```

By default it reads `input/tasks.json` and writes `output/results.json`.

## Web UI

Install dependencies, then run the local server:

```bash
pip install -r requirements.txt
uvicorn app.web:app --reload --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`, submit a video URL, and wait for the job to complete. The UI loads dragon names, styles, and profile images from `assets/dragons/<style>/`, plays the cached video with selected dragons stacked in the bottom-left corner, and shows timed commentary as livestream chat.

Submitting a job runs the same model-backed pipeline as the CLI, so it can use API credits configured through the existing environment variables.

## Dragon Assets

Each selectable dragon lives under `assets/dragons/<style>/`:

- `<style>/*.md` stores the dragon prompt/personality data.
- `<style>/profile/` stores the 250x250 PNG profile image used by the web UI.
- `<style>/animations/` stores animation frames for that dragon.
