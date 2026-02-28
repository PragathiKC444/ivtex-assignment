from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Optional


def _read_sidecar_text(media_path: str) -> str:
    base = Path(media_path)
    candidates = [
        base.with_suffix(base.suffix + ".txt"),
        base.with_suffix(".txt"),
        base.with_suffix(".srt"),
        base.with_suffix(".vtt"),
        base.with_suffix(".json"),
    ]

    for candidate in candidates:
        if not candidate.exists() or not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="ignore").strip()
            if candidate.suffix.lower() == ".json":
                data = json.loads(content)
                if isinstance(data, dict):
                    text = data.get("text") or data.get("transcript") or ""
                    return str(text).strip()
            if candidate.suffix.lower() in {".srt", ".vtt"}:
                content = re.sub(r"\d{2}:\d{2}:\d{2}[,\.]\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}[,\.]\d{3}", " ", content)
                content = re.sub(r"\b\d+\b", " ", content)
            return re.sub(r"\s+", " ", content).strip()
        except Exception:
            continue
    return ""


def transcribe_audio_offline(audio_path: Optional[str]) -> Dict[str, str | float]:
    result: Dict[str, str | float] = {
        "audio_semantic_text": "",
        "audio_semantic_source": "none",
        "audio_semantic_confidence": 0.0,
    }

    if not audio_path:
        return result
    if not os.path.exists(audio_path):
        return result

    sidecar_text = _read_sidecar_text(audio_path)
    if sidecar_text:
        result["audio_semantic_text"] = sidecar_text
        result["audio_semantic_source"] = "sidecar"
        result["audio_semantic_confidence"] = 0.95
        return result

    try:
        import wave
        from vosk import KaldiRecognizer, Model
    except Exception:
        return result

    model_path = os.getenv("VOSK_MODEL_PATH", "")
    if not model_path or not os.path.isdir(model_path):
        return result

    try:
        with wave.open(audio_path, "rb") as wav_file:
            if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
                return result

            sample_rate = wav_file.getframerate()
            model = Model(model_path)
            recognizer = KaldiRecognizer(model, sample_rate)

            chunks: list[str] = []
            while True:
                data = wav_file.readframes(4000)
                if len(data) == 0:
                    break
                if recognizer.AcceptWaveform(data):
                    payload = json.loads(recognizer.Result())
                    text = str(payload.get("text", "")).strip()
                    if text:
                        chunks.append(text)

            final_payload = json.loads(recognizer.FinalResult())
            final_text = str(final_payload.get("text", "")).strip()
            if final_text:
                chunks.append(final_text)

            transcript = " ".join(chunks).strip()
            if transcript:
                result["audio_semantic_text"] = transcript
                result["audio_semantic_source"] = "vosk"
                result["audio_semantic_confidence"] = 0.8
    except Exception:
        return result

    return result


def extract_video_semantics_offline(video_path: Optional[str]) -> Dict[str, str | float]:
    result: Dict[str, str | float] = {
        "video_semantic_text": "",
        "video_semantic_source": "none",
        "video_semantic_confidence": 0.0,
    }

    if not video_path:
        return result
    if not os.path.exists(video_path):
        return result

    sidecar_text = _read_sidecar_text(video_path)
    if sidecar_text:
        result["video_semantic_text"] = sidecar_text
        result["video_semantic_source"] = "sidecar"
        result["video_semantic_confidence"] = 0.95
        return result

    try:
        import cv2
        import pytesseract
    except Exception:
        return result

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return result

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(frame_count // 8, 1)
        texts: list[str] = []

        index = 0
        while index < frame_count:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                index += step
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ocr_text = pytesseract.image_to_string(gray).strip()
            if ocr_text:
                texts.append(ocr_text)
            index += step

        cap.release()

        merged = re.sub(r"\s+", " ", " ".join(texts)).strip()
        if merged:
            result["video_semantic_text"] = merged
            result["video_semantic_source"] = "ocr"
            result["video_semantic_confidence"] = 0.65
    except Exception:
        return result

    return result
