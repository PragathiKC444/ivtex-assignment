from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

from complaint_routing.data_generation import generate_complaints, generate_officers
from complaint_routing.schemas import Complaint
from complaint_routing.system import ComplaintRoutingSystem, split_train_test


def train_command(args: argparse.Namespace) -> None:
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    officers = generate_officers(num_officers=args.num_officers, seed=args.seed)
    complaints = generate_complaints(officers=officers, num_complaints=args.num_complaints, seed=args.seed + 1)

    train_data, test_data = split_train_test(complaints, test_size=args.test_size, random_state=args.seed)

    system = ComplaintRoutingSystem(random_state=args.seed)
    system.fit(officers=officers, complaints=train_data)

    metrics = system.evaluate(test_data, top_k_route=3)
    system.save(args.model_dir)

    report_path = os.path.join(args.report_dir, "metrics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete.")
    print(f"Model saved at: {args.model_dir}")
    print(f"Metrics saved at: {report_path}")
    print(json.dumps(metrics, indent=2))


def predict_command(args: argparse.Namespace) -> None:
    system = ComplaintRoutingSystem.load(args.model_dir)

    complaint = Complaint(
        complaint_id="NEW_QUERY",
        user_id=args.user_id,
        created_at=datetime.now(timezone.utc),
        text=args.text,
        language=args.language,
        department_hint=args.department_hint,
        location=args.location,
        audio_path=args.audio_path,
        video_path=args.video_path,
        media_size_mb=args.media_size_mb,
    )
    complaint.validate()

    routes = system.route_officers(complaint, top_k=args.top_k)
    priority_eta = system.predict_priority_eta(complaint)
    similar = system.find_similar_complaints(complaint, top_k=args.similar_k)

    output = {
        "routing": routes,
        "priority_eta": priority_eta,
        "similar_complaints": similar,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI/ML Complaint Auto-Routing System (offline)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate the complaint routing system")
    train_parser.add_argument("--num-officers", type=int, default=24)
    train_parser.add_argument("--num-complaints", type=int, default=1500)
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--model-dir", type=str, default="models")
    train_parser.add_argument("--report-dir", type=str, default="reports")
    train_parser.set_defaults(func=train_command)

    predict_parser = subparsers.add_parser("predict", help="Run real-time inference")
    predict_parser.add_argument("--model-dir", type=str, default="models")
    predict_parser.add_argument("--user-id", type=str, default="U_NEW")
    predict_parser.add_argument("--text", type=str, required=True)
    predict_parser.add_argument("--language", type=str, default="en")
    predict_parser.add_argument("--department-hint", type=str, default="public_safety")
    predict_parser.add_argument("--location", type=str, default="central_zone")
    predict_parser.add_argument("--audio-path", type=str, default=None)
    predict_parser.add_argument("--video-path", type=str, default=None)
    predict_parser.add_argument("--media-size-mb", type=float, default=0.0)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.add_argument("--similar-k", type=int, default=5)
    predict_parser.set_defaults(func=predict_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
