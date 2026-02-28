# AI/ML Complaint Auto-Routing System (Offline)

This project implements a **complete local/offline AI/ML complaint routing pipeline** for multilingual complaints with optional audio/video attachments.

## What it solves

1. **Officer routing**: Suggests best officer(s) from predefined roster.
2. **Priority prediction**: Classifies complaint as `high`, `medium`, or `low`.
3. **ETA estimation**: Predicts resolution time in days.
4. **Similarity search**: Finds related historical complaints.

No external APIs are used.

## Architecture

### 1) Schemas
- `Officer` schema includes:
  - `officer_id`, `name`, `department`, `skills`, `languages`, `regions`, `max_daily_capacity`, `avg_resolution_days`, `active_cases`
- `Complaint` schema includes:
  - `complaint_id`, `user_id`, `created_at`, `text`, `language`, `department_hint`, `location`
  - `audio_path`, `video_path`, `audio_duration_sec`, `video_duration_sec`, `media_size_mb`
  - labels: `target_priority`, `target_eta_days`, `target_officer_id`

### 2) Feature Engineering (Multilingual + Multimodal)
- Text normalization and language heuristics (`en/es/hi` fallback).
- Character 3-gram hashed embeddings for multilingual robustness.
- Numeric multimodal features:
  - token/urgency features
  - audio features (existence, duration, sample rate, channels, size)
  - video features (existence, duration placeholder, size)
  - semantic decoding features from local/offline audio/video understanding

### Semantic Audio/Video Decoding (Offline)

This system supports semantic extraction from media with no external APIs:

- **Audio semantic text**:
  1) preferred: sidecar transcript file next to media (`.txt/.srt/.vtt/.json`)  
  2) optional: local `vosk` model via `VOSK_MODEL_PATH`
- **Video semantic text**:
  1) preferred: sidecar transcript/caption file  
  2) optional: frame OCR via local `opencv-python` + `pytesseract`

If optional packages/models are unavailable, pipeline falls back safely to metadata-only features.

### 3) Multi-task ML Stack
- **Semantic matching (routing + similarity)**
  - Local hashed text embedding space
  - Officer ranking via cosine similarity + load adjustment
  - Similar complaint retrieval via cosine nearest-neighbor search
- **Priority classification**
  - Class-centroid classifier over fused embeddings + numeric features
- **ETA regression**
  - Distance-weighted kNN regression over historical complaints

### 4) Training + Validation
- Stratified train/test split by priority labels (custom implementation).
- Metrics:
  - Routing: Top-1 accuracy, Top-3 accuracy
  - Priority: Accuracy, Macro F1
  - ETA: MAE, RMSE
- Trained artifacts stored locally using Python `pickle`.

## Project Structure

- `app.py` : CLI entrypoint
- `complaint_routing/schemas.py` : Officer/Complaint schemas
- `complaint_routing/features.py` : text+audio/video feature extraction
- `complaint_routing/data_generation.py` : synthetic dataset generation
- `complaint_routing/system.py` : training, inference, evaluation, persistence
- `requirements.txt` : dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional semantic packages:

```bash
pip install vosk opencv-python pytesseract
```

Optional ASR model path:

```bash
set VOSK_MODEL_PATH=C:\path\to\vosk-model-small-en-us-0.15
```

## Train + Evaluate

```bash
python app.py train --num-officers 24 --num-complaints 1500 --model-dir models --report-dir reports
```

Outputs:
- model artifact: `models/routing_system.pkl`
- evaluation report: `reports/metrics.json`

## Real-time Inference

```bash
python app.py predict --model-dir models --text "Emergency: street lights not working near school" --language en --department-hint electricity --location north_zone
```

Output JSON includes:
- `routing` (top officers + scores)
- `priority_eta`
- `similar_complaints`

## Notes on Data

No dataset was provided, so synthetic but realistic multilingual data is generated for training/evaluation.
In production, replace synthetic generation with real complaint/officer datasets while keeping the same schema and pipeline.
