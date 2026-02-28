from __future__ import annotations

import os
import re
import wave
from pathlib import Path
from typing import Dict, Optional

from .schemas import Complaint
from .semantic import extract_video_semantics_offline, transcribe_audio_offline


def normalize_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def detect_language_heuristic(text: str) -> str:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"[ñáéíóú¿¡]", text.lower()):
        return "es"
    return "en"


def _safe_file_size_mb(path: Optional[str]) -> float:
    if not path:
        return 0.0
    p = Path(path)
    if not p.exists() or not p.is_file():
        return 0.0
    return p.stat().st_size / (1024 * 1024)


def extract_audio_features(audio_path: Optional[str]) -> Dict[str, float]:
    features = {
        "audio_exists": 0.0,
        "audio_duration_sec": 0.0,
        "audio_sample_rate": 0.0,
        "audio_channels": 0.0,
        "audio_size_mb": 0.0,
    }
    if not audio_path:
        return features

    features["audio_exists"] = 1.0
    features["audio_size_mb"] = _safe_file_size_mb(audio_path)

    if not os.path.exists(audio_path):
        return features

    try:
        with wave.open(audio_path, "rb") as wav_file:
            framerate = wav_file.getframerate()
            nframes = wav_file.getnframes()
            channels = wav_file.getnchannels()
            duration = nframes / float(framerate) if framerate else 0.0
            features["audio_duration_sec"] = duration
            features["audio_sample_rate"] = float(framerate)
            features["audio_channels"] = float(channels)
    except Exception:
        pass

    return features


def extract_video_features(video_path: Optional[str]) -> Dict[str, float]:
    features = {
        "video_exists": 0.0,
        "video_duration_sec": 0.0,
        "video_size_mb": 0.0,
    }
    if not video_path:
        return features

    features["video_exists"] = 1.0
    features["video_size_mb"] = _safe_file_size_mb(video_path)
    return features


def build_multimodal_features(complaint: Complaint) -> Dict[str, float | str]:
    normalized = normalize_text(complaint.text)
    language = complaint.language or detect_language_heuristic(normalized)
    token_count = len(normalized.split())

    urgency_terms = [
        "urgent",
        "immediately",
        "critical",
        "asap",
        "emergency",
        "urgente",
        "inmediato",
        "तुरंत",
        "आपात",
    ]
    urgency_hits = sum(1 for term in urgency_terms if term in normalized)

    audio_features = extract_audio_features(complaint.audio_path)
    video_features = extract_video_features(complaint.video_path)

    audio_semantics = transcribe_audio_offline(complaint.audio_path)
    video_semantics = extract_video_semantics_offline(complaint.video_path)

    audio_text = normalize_text(str(audio_semantics["audio_semantic_text"]))
    video_text = normalize_text(str(video_semantics["video_semantic_text"]))
    semantic_text = normalize_text(" ".join([audio_text, video_text]).strip())

    model_text = normalized if not semantic_text else normalize_text(f"{normalized} {semantic_text}")

    semantic_token_count = len(semantic_text.split()) if semantic_text else 0
    audio_transcript_tokens = len(audio_text.split()) if audio_text else 0
    video_transcript_tokens = len(video_text.split()) if video_text else 0
    semantic_confidence = float(audio_semantics["audio_semantic_confidence"]) + float(video_semantics["video_semantic_confidence"])

    return {
        "text": model_text,
        "raw_text": normalized,
        "semantic_text": semantic_text,
        "language": language,
        "department_hint": complaint.department_hint.lower(),
        "token_count": float(token_count),
        "urgency_hits": float(urgency_hits),
        "semantic_token_count": float(semantic_token_count),
        "audio_transcript_tokens": float(audio_transcript_tokens),
        "video_transcript_tokens": float(video_transcript_tokens),
        "semantic_confidence": float(semantic_confidence),
        "media_size_mb": complaint.media_size_mb + float(audio_features["audio_size_mb"]) + float(video_features["video_size_mb"]),
        **audio_features,
        **video_features,
        **audio_semantics,
        **video_semantics,
    }
