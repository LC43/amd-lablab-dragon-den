# **Video Captioning Agent – Technical Design**

Target: AMD Hackathon Track 2

## **Objectives**

Build a Dockerized agent that reads /input/tasks.json, downloads videos, generates four caption styles, writes /output/results.json, and exits successfully within 10 minutes.

## **Architecture**

tasks.json -\> Downloader -\> FFmpeg -\> Scene Detection -\> Representative Frames -\> Single-Frame Vision Facts -\> Deterministic Normalize/Merge -\> Whisper -\> Observation Merge -\> Canonical JSON -\> Caption Generator -\> results.json

## **Video Processing**

Extract frames at 1 FPS, audio track, metadata and duration. Fall back to uniform frame sampling if needed.

## **Scene Detection**

Use PySceneDetect or OpenCV histogram differences. Analyze only representative frames.

## **Vision**

Dragon A analyzes one representative frame per VLM call and emits constrained tagged facts: subjects, actions, objects, environment, weather, OCR text, events and camera details. The VLM does not aggregate across frames and does not produce the final JSON.

## **Audio**

Use faster-whisper for transcripts and merge speech into observations.

## **Canonical Summary**

Deterministic Python parsing and normalization maps per-frame tagged facts into the canonical observation schema. Frame observations are merged with audio transcript data to produce the structured factual JSON that becomes the single source of truth.

## **Caption Generation**

Dragon B rewrites the canonical summary into formal, sarcastic, humorous\_tech and humorous\_non\_tech styles.

## **Prompt Strategy**

Separate understanding from style to maximize factual accuracy while matching tone.

## **Parallelism**

Run downloading, extraction, and model inference concurrently when possible.

## **Caching**

Cache downloads, extracted frames and inference results using URL hashes.

## **Error Handling**

Retry downloads, tolerate missing audio, retry one malformed frame analysis once, fall back to an empty observation for that frame, validate final JSON, always emit all requested styles.

## **Docker Layout**

app/\{main,pipeline,downloader,video,scenes,vision,audio,merger,caption,utils\}.py plus Dockerfile and requirements.txt.

## **Testing**

Use sample clips plus varied public videos covering sports, nature, food, cities, weather and technology.

## **Future Work**

Temporal VLMs, OCR, tracking, adaptive sampling, confidence scoring and ensembles.

## **Roadmap**

Phase 1: Docker, FFmpeg, Whisper.  
Phase 2: Dragon A and Dragon B.  
Phase 3: Parallelism, optimization, benchmarking and submission.



**Details**

**Executive Summary** 

- Goals 

- Constraints 

- Success metrics 

- Risks 

- **Competition Analysis** 

- What the LLM judge is likely scoring 

- Failure modes 

- How to optimize for both factual accuracy and style 

- **Architecture** 

- Complete system diagram 

- Data flow diagrams 

- Sequence diagrams 

- Thread/process model 

- Component responsibilities 

- **Video Processing** 

- Why 1 FPS vs adaptive sampling 

- Motion estimation 

- Scene detection algorithms 

- Frame ranking 

- OCR 

- Face detection 

- Object tracking 

- Timeline reconstruction 

- **Vision Model Design** 

- Dragon prompt templates 

- Context window budgeting 

- JSON schema 

- Confidence scoring 

- Handling conflicting observations 

- Multiple subjects 

- Camera movement 

- Temporal consistency 

- **Audio Pipeline** 

- Whisper configuration 

- VAD 

- Speaker detection 

- Music classification 

- Ambient sound extraction 

- Timestamp alignment 

- **Observation Graph**  
Instead of a flat JSON, define an intermediate representation like:

```
`Subject`

`    ↓`

`performs`

`    ↓`

`Action`

`    ↓`

`at`

`    ↓`

`Location`

`    ↓`

`during`

`    ↓`

`Time Segment`
```

- **Caption Engine** 

- Style transformation prompts 

- Negative prompts 

- Length control 

- Hallucination prevention 

- Tone calibration 

- **Evaluation Harness** 

- Automatic testing against 100+ public videos 

- Internal LLM-as-a-judge 

- BLEU 

- ROUGE 

- CLIPScore 

- Human evaluation 

- **Performance** 

- CPU vs GPU 

- VRAM estimates 

- Memory usage 

- Parallel workers 

- Cache invalidation 

- Download optimization 

- **Docker** 

- Multi-stage build 

- Layer caching 

- CUDA images 

- AMD ROCm considerations 

- Image size optimization 

- Startup latency 

- **Repository**  
Every Python file documented.

```
`app/`

`    main.py`

`    pipeline.py`

`    downloader.py`

`    extractor.py`

`    sampler.py`

`    scenes.py`

`    vision.py`

`    prompts.py`

`    whisper.py`

`    merger.py`

`    graph.py`

`    caption.py`

`    styles.py`

`    cache.py`

`    metrics.py`

`    benchmark.py`

`    config.py`

`    logger.py`

`    utils.py`
```

- **Prompts**  
Literally every prompt documented line-by-line with rationale. 

- **Hidden Dataset Strategy**  
Hundreds of edge cases:

- underwater 

- drone footage 

- skiing 

- football 

- concerts 

- protests 

- CCTV 

- cooking 

- factories 

- animals 

- rain 

- snow 

- macro photography 

- timelapses 

- dashcams 

...and how the pipeline should adapt to each.

- **Future Extensions** 

- Fine-tuning Dragons 

- Video embeddings 

- Retrieval augmentation 

- Temporal VLMs 

- Reinforcement from judge feedback
