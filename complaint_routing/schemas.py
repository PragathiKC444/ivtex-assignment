from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


ALLOWED_PRIORITIES = {"low", "medium", "high"}


@dataclass
class Officer:
    officer_id: str
    name: str
    department: str
    skills: List[str]
    languages: List[str]
    regions: List[str]
    max_daily_capacity: int
    avg_resolution_days: float
    active_cases: int = 0

    def validate(self) -> None:
        if not self.officer_id.strip():
            raise ValueError("officer_id is required")
        if self.max_daily_capacity <= 0:
            raise ValueError("max_daily_capacity must be > 0")
        if self.avg_resolution_days <= 0:
            raise ValueError("avg_resolution_days must be > 0")
        if not self.skills:
            raise ValueError("skills cannot be empty")
        if not self.languages:
            raise ValueError("languages cannot be empty")

    def profile_text(self) -> str:
        return " ".join(
            [
                self.department,
                " ".join(self.skills),
                " ".join(self.languages),
                " ".join(self.regions),
            ]
        ).lower()


@dataclass
class Complaint:
    complaint_id: str
    user_id: str
    created_at: datetime
    text: str
    language: str
    department_hint: str
    location: str
    audio_path: Optional[str] = None
    video_path: Optional[str] = None
    audio_duration_sec: float = 0.0
    video_duration_sec: float = 0.0
    media_size_mb: float = 0.0
    target_priority: Optional[str] = None
    target_eta_days: Optional[float] = None
    target_officer_id: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.complaint_id.strip():
            raise ValueError("complaint_id is required")
        if not self.text.strip():
            raise ValueError("text is required")
        if self.target_priority is not None and self.target_priority not in ALLOWED_PRIORITIES:
            raise ValueError("target_priority must be one of low/medium/high")
        if self.target_eta_days is not None and self.target_eta_days <= 0:
            raise ValueError("target_eta_days must be > 0")
