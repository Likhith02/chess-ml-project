from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from chess_ml.features import prepare_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-off predictions for chess outcome.")
    parser.add_argument(
        "--model",
        type=str,
        default="models/chess_outcome_model.joblib",
        help="Path to model artifact.",
    )
    parser.add_argument(
        "--input-json",
        type=str,
        default="",
        help="JSON object with feature inputs.",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default="",
        help="Path to JSON file containing one feature object.",
    )
    return parser.parse_args()


def _load_input_payload(args: argparse.Namespace) -> dict:
    if args.input_json:
        return json.loads(args.input_json)

    if args.input_file:
        return json.loads(Path(args.input_file).read_text(encoding="utf-8"))

    # Default sample input so beginners can run the command instantly.
    return {
        "rated": True,
        "white_rating": 1750,
        "black_rating": 1680,
        "opening_eco": "C50",
        "opening_name": "Italian Game",
        "opening_ply": 4,
        "increment_code": "10+0",
    }


def predict() -> dict:
    args = parse_args()
    artifact = joblib.load(args.model)
    pipeline = artifact["pipeline"]

    payload = _load_input_payload(args)
    input_frame = pd.DataFrame([payload])
    features, _ = prepare_features(input_frame, require_target=False)

    predicted_label = pipeline.predict(features)[0]
    output = {
        "predicted_winner": predicted_label,
        "input": payload,
    }

    model = pipeline.named_steps["model"]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)[0]
        output["probabilities"] = {
            label: float(probability)
            for label, probability in zip(model.classes_.tolist(), probabilities)
        }

    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    predict()
