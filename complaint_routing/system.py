from __future__ import annotations

from dataclasses import asdict
from math import sqrt
from typing import Dict, List, Tuple

import hashlib
import pickle
import random

from .features import build_multimodal_features
from .schemas import Complaint, Officer


NUMERIC_COLUMNS = [
    "token_count",
    "urgency_hits",
    "semantic_token_count",
    "audio_transcript_tokens",
    "video_transcript_tokens",
    "semantic_confidence",
    "media_size_mb",
    "audio_exists",
    "audio_duration_sec",
    "audio_sample_rate",
    "audio_channels",
    "audio_size_mb",
    "video_exists",
    "video_duration_sec",
    "video_size_mb",
]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: List[float]) -> float:
    return sqrt(sum(x * x for x in a))


def _cosine(a: List[float], b: List[float]) -> float:
    na = _norm(a)
    nb = _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(a, b) / (na * nb)


def _euclidean(a: List[float], b: List[float]) -> float:
    return sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _hash_ngram(ngram: str, dim: int) -> int:
    digest = hashlib.md5(ngram.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


def text_to_vector(text: str, dim: int = 768) -> List[float]:
    text = text.strip().lower()
    if not text:
        return [0.0] * dim

    vec = [0.0] * dim
    padded = f"  {text}  "
    for i in range(len(padded) - 2):
        ngram = padded[i : i + 3]
        idx = _hash_ngram(ngram, dim)
        vec[idx] += 1.0

    length = _norm(vec)
    if length > 0:
        vec = [v / length for v in vec]
    return vec


class ComplaintRoutingSystem:
    def __init__(self, random_state: int = 42, vector_dim: int = 768, eta_k: int = 9) -> None:
        self.random_state = random_state
        self.vector_dim = vector_dim
        self.eta_k = eta_k

        self.officers: List[Officer] = []
        self.officer_vectors: List[List[float]] = []

        self.historical_complaints: List[Complaint] = []
        self.historical_vectors: List[List[float]] = []
        self.historical_eta: List[float] = []

        self.priority_labels: List[str] = ["low", "medium", "high"]
        self.priority_centroids: Dict[str, List[float]] = {}

        self.numeric_min: Dict[str, float] = {k: 0.0 for k in NUMERIC_COLUMNS}
        self.numeric_max: Dict[str, float] = {k: 1.0 for k in NUMERIC_COLUMNS}

    def _extract(self, complaint: Complaint) -> Tuple[str, Dict[str, float | str]]:
        row = build_multimodal_features(complaint)
        text = f"{row['text']} dept_{row['department_hint']} lang_{row['language']}"
        return text, row

    def _fit_numeric_scaler(self, rows: List[Dict[str, float | str]]) -> None:
        for col in NUMERIC_COLUMNS:
            values = [float(r[col]) for r in rows]
            self.numeric_min[col] = min(values) if values else 0.0
            self.numeric_max[col] = max(values) if values else 1.0
            if self.numeric_max[col] == self.numeric_min[col]:
                self.numeric_max[col] = self.numeric_min[col] + 1.0

    def _scale_numeric(self, row: Dict[str, float | str]) -> List[float]:
        scaled: List[float] = []
        for col in NUMERIC_COLUMNS:
            val = float(row[col])
            lo = self.numeric_min[col]
            hi = self.numeric_max[col]
            scaled.append((val - lo) / (hi - lo))
        return scaled

    def _complaint_vector(self, complaint: Complaint) -> List[float]:
        text, row = self._extract(complaint)
        text_vec = text_to_vector(text, dim=self.vector_dim)
        numeric_vec = self._scale_numeric(row)
        return text_vec + numeric_vec

    def fit(self, officers: List[Officer], complaints: List[Complaint]) -> None:
        random.seed(self.random_state)
        self.officers = officers
        self.historical_complaints = complaints

        rows = [self._extract(c)[1] for c in complaints]
        self._fit_numeric_scaler(rows)

        self.historical_vectors = [self._complaint_vector(c) for c in complaints]
        self.historical_eta = [float(c.target_eta_days or 1.0) for c in complaints]

        self.officer_vectors = [text_to_vector(o.profile_text(), dim=self.vector_dim) for o in officers]

        per_label_vectors: Dict[str, List[List[float]]] = {k: [] for k in self.priority_labels}
        for complaint, vec in zip(complaints, self.historical_vectors):
            label = complaint.target_priority or "low"
            per_label_vectors[label].append(vec)

        self.priority_centroids = {}
        for label in self.priority_labels:
            vectors = per_label_vectors[label]
            if not vectors:
                self.priority_centroids[label] = [0.0] * (self.vector_dim + len(NUMERIC_COLUMNS))
                continue
            dim = len(vectors[0])
            centroid = [0.0] * dim
            for v in vectors:
                for i in range(dim):
                    centroid[i] += v[i]
            count = float(len(vectors))
            self.priority_centroids[label] = [x / count for x in centroid]

    def route_officers(self, complaint: Complaint, top_k: int = 3) -> List[Dict[str, float | str]]:
        if not self.officer_vectors:
            raise RuntimeError("Model not fitted")

        text, _ = self._extract(complaint)
        qvec = text_to_vector(text, dim=self.vector_dim)

        scored = []
        for officer, ovec in zip(self.officers, self.officer_vectors):
            base = _cosine(qvec, ovec)
            load_ratio = officer.active_cases / max(float(officer.max_daily_capacity), 1.0)
            load_penalty = 1.0 - min(load_ratio, 1.0) * 0.25
            adjusted = max(base * load_penalty, 0.0)
            scored.append(
                {
                    "officer_id": officer.officer_id,
                    "officer_name": officer.name,
                    "department": officer.department,
                    "similarity_score": round(base, 4),
                    "load_adjusted_score": round(adjusted, 4),
                }
            )

        scored.sort(key=lambda x: float(x["load_adjusted_score"]), reverse=True)
        return scored[:top_k]

    def predict_priority_eta(self, complaint: Complaint) -> Dict[str, float | str]:
        qvec = self._complaint_vector(complaint)

        label_scores = {label: _cosine(qvec, centroid) for label, centroid in self.priority_centroids.items()}
        predicted_priority = max(label_scores, key=label_scores.get)

        distances = [(_euclidean(qvec, vec), eta) for vec, eta in zip(self.historical_vectors, self.historical_eta)]
        distances.sort(key=lambda x: x[0])
        nearest = distances[: self.eta_k]

        numerator = 0.0
        denominator = 0.0
        for dist, eta in nearest:
            weight = 1.0 / max(dist, 1e-6)
            numerator += weight * eta
            denominator += weight
        eta_pred = numerator / denominator if denominator > 0 else 5.0

        return {
            "predicted_priority": predicted_priority,
            "predicted_eta_days": round(max(eta_pred, 0.5), 2),
        }

    def find_similar_complaints(self, complaint: Complaint, top_k: int = 5) -> List[Dict[str, float | str]]:
        qvec = self._complaint_vector(complaint)
        sims = [(_cosine(qvec, vec), i) for i, vec in enumerate(self.historical_vectors)]
        sims.sort(key=lambda x: x[0], reverse=True)

        output: List[Dict[str, float | str]] = []
        for sim, idx in sims[:top_k]:
            c = self.historical_complaints[idx]
            output.append(
                {
                    "complaint_id": c.complaint_id,
                    "department": c.department_hint,
                    "priority": c.target_priority or "unknown",
                    "eta_days": float(c.target_eta_days or 0.0),
                    "text": c.text,
                    "similarity": round(max(min(sim, 1.0), 0.0), 4),
                }
            )
        return output

    def evaluate(self, complaints_test: List[Complaint], top_k_route: int = 3) -> Dict[str, float]:
        priority_true: List[str] = []
        priority_pred: List[str] = []
        eta_true: List[float] = []
        eta_pred: List[float] = []

        top1_hits = 0
        topk_hits = 0
        valid_targets = 0

        for complaint in complaints_test:
            pred = self.predict_priority_eta(complaint)
            priority_true.append(complaint.target_priority or "low")
            priority_pred.append(str(pred["predicted_priority"]))
            eta_true.append(float(complaint.target_eta_days or 1.0))
            eta_pred.append(float(pred["predicted_eta_days"]))

            if complaint.target_officer_id:
                valid_targets += 1
                routed = self.route_officers(complaint, top_k=top_k_route)
                ids = [str(x["officer_id"]) for x in routed]
                if ids and complaint.target_officer_id == ids[0]:
                    top1_hits += 1
                if complaint.target_officer_id in ids:
                    topk_hits += 1

        accuracy = sum(1 for t, p in zip(priority_true, priority_pred) if t == p) / max(len(priority_true), 1)

        f1_values = []
        for label in self.priority_labels:
            tp = sum(1 for t, p in zip(priority_true, priority_pred) if t == label and p == label)
            fp = sum(1 for t, p in zip(priority_true, priority_pred) if t != label and p == label)
            fn = sum(1 for t, p in zip(priority_true, priority_pred) if t == label and p != label)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            f1_values.append(f1)
        f1_macro = sum(f1_values) / len(f1_values)

        mae = sum(abs(t - p) for t, p in zip(eta_true, eta_pred)) / max(len(eta_true), 1)
        mse = sum((t - p) ** 2 for t, p in zip(eta_true, eta_pred)) / max(len(eta_true), 1)
        rmse = sqrt(mse)

        routing_top1 = top1_hits / valid_targets if valid_targets else 0.0
        routing_top3 = topk_hits / valid_targets if valid_targets else 0.0

        return {
            "routing_top1_accuracy": round(routing_top1, 4),
            "routing_top3_accuracy": round(routing_top3, 4),
            "priority_accuracy": round(accuracy, 4),
            "priority_f1_macro": round(f1_macro, 4),
            "eta_mae": round(mae, 4),
            "eta_rmse": round(rmse, 4),
        }

    def save(self, model_dir: str) -> None:
        payload = {
            "random_state": self.random_state,
            "vector_dim": self.vector_dim,
            "eta_k": self.eta_k,
            "officers": [asdict(o) for o in self.officers],
            "officer_vectors": self.officer_vectors,
            "historical_complaints": [asdict(c) for c in self.historical_complaints],
            "historical_vectors": self.historical_vectors,
            "historical_eta": self.historical_eta,
            "priority_labels": self.priority_labels,
            "priority_centroids": self.priority_centroids,
            "numeric_min": self.numeric_min,
            "numeric_max": self.numeric_max,
        }
        with open(f"{model_dir}/routing_system.pkl", "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, model_dir: str) -> "ComplaintRoutingSystem":
        with open(f"{model_dir}/routing_system.pkl", "rb") as f:
            payload = pickle.load(f)

        system = cls(
            random_state=int(payload["random_state"]),
            vector_dim=int(payload["vector_dim"]),
            eta_k=int(payload["eta_k"]),
        )

        system.officers = [Officer(**d) for d in payload["officers"]]
        system.officer_vectors = payload["officer_vectors"]
        system.historical_complaints = [Complaint(**d) for d in payload["historical_complaints"]]
        system.historical_vectors = payload["historical_vectors"]
        system.historical_eta = payload["historical_eta"]
        system.priority_labels = payload["priority_labels"]
        system.priority_centroids = payload["priority_centroids"]
        system.numeric_min = payload["numeric_min"]
        system.numeric_max = payload["numeric_max"]
        return system


def split_train_test(complaints: List[Complaint], test_size: float = 0.2, random_state: int = 42) -> Tuple[List[Complaint], List[Complaint]]:
    random.seed(random_state)
    by_label: Dict[str, List[Complaint]] = {"low": [], "medium": [], "high": []}
    for complaint in complaints:
        by_label[complaint.target_priority or "low"].append(complaint)

    train: List[Complaint] = []
    test: List[Complaint] = []

    for label_group in by_label.values():
        random.shuffle(label_group)
        n_test = max(1, int(len(label_group) * test_size))
        test.extend(label_group[:n_test])
        train.extend(label_group[n_test:])

    random.shuffle(train)
    random.shuffle(test)
    return train, test
