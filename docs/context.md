# Dragon Commentary Studio Context & Boundary Checks

This document provides a comprehensive overview of the **Dragon Commentary Studio** pipeline architecture, focusing on the boundary verification checks implemented for **Dragon A**.

---

## 1. System Overview

The application processes video files into styled, timed commentary using a multi-stage pipeline:
1. **Downloader**: Retrieves or verifies the video resource locally.
2. **Extractor**: Splits the video into audio tracks and raw image frames.
3. **Scenes & Sampler**: Identifies scene transitions and selects a representative set of frames for vision processing.
4. **Dragon A (Vision/Observation Analyst)**: Examines each representative frame independently and emits constrained visual facts.
5. **Audio Transcriber (Whisper)**: Extracts speech text from the audio track.
6. **Deterministic Vision Normalizer + Merger**: Parses frame facts, maps them into the canonical observation schema, and combines them with Whisper transcripts.
7. **Dragon B (Caption Generator)**: Transforms the canonical JSON summary into various target styles (e.g. `formal`, `sarcastic`, `humorous_tech`, `humorous_non_tech`), verifying quality via a critic/validation loop. Dragon personas are loaded from `assets/dragons/<style>/*.md`.

---

## 2. Dragon A Boundary Verification Checks

To enhance reliability and prevent hallucinations (specifically relating to text and visual elements), the Dragon A boundary now separates perception from schema construction:

### Check 1: Single-Frame Analysis Boundary
The VLM is no longer asked to produce the final JSON for a whole batch.
* **One frame per call**: Each selected frame is analyzed independently, with no prior frames or candidate JSON in context.
* **Tagged fact protocol**: Dragon A returns constrained tagged fields (`SUBJECTS`, `ACTIONS`, `OBJECTS`, `OCR_TEXT`, `CAMERA_*`, etc.) instead of a full JSON object.
* **Deterministic normalization**: Python parses those tagged fields, applies defaults, builds frame-level observations, and merges them into the existing canonical schema. If one frame cannot be parsed, it is retried once and then replaced with an empty observation so the whole job can continue.

### Check 2: Deterministic Cross-Batch OCR Check
When a video is long enough to be processed in multiple batches, OCR hallucination from a single batch can corrupt the canonical facts.
* **Filter Strategy**: When `len(results) > 1`, a cross-batch filter processes the OCR lists.
* **Normalized Matching**: OCR strings are case-folded and stripped of whitespace to detect matching readings. 
* **Filtering Rule**: Only OCR texts appearing in **at least two** separate batches are preserved. Hallucinations that appear in only a single batch are discarded. If the video only produces a single batch, the check is skipped to preserve short-video text.

---

## 3. Caching & Cache Migration Strategy

To avoid redundant API calls and manage previously cached raw vision results, we utilize a versioned caching scheme:

* **Current Cache Format**: Deterministically merged vision results are stored under the key:
  ```json
  {
    "reviewed": true,
    "result": { ...finalized observations... }
  }
  ```
* **Raw Cache Migration**: If a cache hit is found but does not have the `"reviewed": true` wrapper, it is identified as an **old raw cache**. Existing canonical-shaped cached results are wrapped in the current cache format and reused without another VLM call.

---

## 4. Web UI Tabbed Interface

To support inspection and verification, the Local Web UI includes a clean, tabbed stage layout:
* **Commentary Player Tab**: Displays the interactive video player with selected dragons stacked in the bottom-left corner and live, timed commentary in a livestream chat overlay.
* **Frames Tab**: Automatically enabled on completion. Displays a visual grid of the representative frames selected for single-frame VLM analysis. Clicking a frame opens a fullscreen overlay lightbox.
* **Analysis Facts Tab**: Automatically enabled on completion. Displays a pretty-printed view of the unified `canonical` JSON facts generated from the video frames and audio transcript.

The FastAPI server mounts and exposes the `work/` folder as a static files mount (`/work`) to dynamically serve extracted frame files to the browser.

Dragon UI metadata is exposed through `/api/dragons`. The endpoint reads the loaded style/persona definitions and returns each dragon's key, style name, character name, description, and 250x250 profile image path from `assets/dragons/<style>/profile/`.

---

## 5. Dragon Asset Layout

Each dragon is stored under `assets/dragons/<style>/`:
* `*.md`: Persona prompt data parsed by `app.styles`.
* `profile/`: 250x250 PNG profile image used in the dragon selector, stack, caption cards, and livestream chat avatars.
* `animations/`: Animation frames reserved for animated dragon states.

---

## 6. Frame Resolution Enhancements

To optimize OCR text extraction and frontend visual clarity, the resolution of extracted video frame screenshots has been upgraded:
* **Custom scale configurable**: Added `frame_scale` setting to the pipeline configuration (`1280:-2` by default, scaling the width to 1280px and auto-scaling height).
* **Native resolution support**: If `frame_scale` is set to `""` or `None`, the frame extractor preserves the video's original, native resolution.

---

## 7. Modified & Added Files

* **[config.py](file:///work/projects/8.SideProjects/ai-amd/app/config.py)**:
  * Added `frame_scale` string setting to the configuration schema.
* **[extractor.py](file:///work/projects/8.SideProjects/ai-amd/app/extractor.py)**:
  * Added support for dynamic scaling and native resolution extraction using the custom `scale` argument in `extract_frames`.
* **[pipeline.py](file:///work/projects/8.SideProjects/ai-amd/app/pipeline.py)**:
  * Modified `process_task` output to return `canonical` observations and web-accessible `frames` paths.
  * Passed the configured `frame_scale` parameter to `extract_frames`.
* **[prompts.py](file:///work/projects/8.SideProjects/ai-amd/app/prompts.py)**: Added single-frame tagged fact extraction prompts (`DRAGON_A_FRAME_SYSTEM`, `DRAGON_A_FRAME_USER`).
* **[vision.py](file:///work/projects/8.SideProjects/ai-amd/app/vision.py)**:
  * Modified `analyze_frames` to call the VLM once per frame, parse tagged facts, normalize to the existing schema, and deterministically merge frame observations.
  * Added parse-failure retry and empty-observation fallback for individual frames.
  * Preserved legacy cache wrapping and `_apply_cross_batch_ocr_check` integration at the end of `analyze_frames_batch`.
* **[web.py](file:///work/projects/8.SideProjects/ai-amd/app/web.py)**:
  * Mounted the static `/work` directory to expose frame images.
  * Added `/api/dragons` to expose dragon profile metadata from `assets/dragons`.
  * Stored `canonical` and `frames` inside the persistent job objects on completion.
* **[styles.py](file:///work/projects/8.SideProjects/ai-amd/app/styles.py)**:
  * Loads dragon persona markdown and profile image paths from `assets/dragons/<style>/`.
* **[index.html](file:///work/projects/8.SideProjects/ai-amd/htdocs/index.html)**:
  * Integrated tab list navigation (`Commentary Player`, `Frames`, `Analysis Facts`), generated dragon selector container, and modal lightbox container.
* **[app.js](file:///work/projects/8.SideProjects/ai-amd/htdocs/app.js)**:
  * Implemented tab routing logic, dragon metadata loading, frame grid rendering, JSON pretty printing, livestream chat, and zoom lightbox interactions.
* **[styles.css](file:///work/projects/8.SideProjects/ai-amd/htdocs/styles.css)**:
  * Added styling for tab buttons, dragon selector cards, stacked dragons, livestream chat, frame cards, code block scrolling, and lightbox modal layout.
* **[test_dragon_boundary.py](file:///work/projects/8.SideProjects/ai-amd/tests/test_dragon_boundary.py)**: Covers per-frame analysis, tagged parsing, deterministic normalization, cache migration, parse-failure fallback, cross-batch OCR checks, JSON repair fallback, and dynamic/native frame scaling.
