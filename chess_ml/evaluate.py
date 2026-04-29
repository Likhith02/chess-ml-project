from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from chess_ml.features import TARGET_LABELS, load_games_csv, prepare_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained chess model.")
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/sample_chess_games.csv",
        help="Path to evaluation CSV.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/chess_outcome_model.joblib",
        help="Path to saved model artifact.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default="reports/eval_metrics.json",
        help="Path to save evaluation metrics.",
    )
    return parser.parse_args()


def evaluate() -> dict:
    args = parse_args()

    artifact = joblib.load(args.model)
    pipeline = artifact["pipeline"]
    label_order = artifact.get("label_order", TARGET_LABELS)

    dataset = load_games_csv(args.data)
    features, target = prepare_features(dataset, require_target=True)
    assert target is not None

    predictions = pipeline.predict(features)

    active_labels = [label for label in label_order if label in target.unique()]
    if not active_labels:
        active_labels = sorted(target.unique())

    metrics = {
        "data_path": str(Path(args.data).resolve()),
        "model_path": str(Path(args.model).resolve()),
        "rows": int(len(features)),
        "accuracy": accuracy_score(target, predictions),
        "macro_f1": f1_score(target, predictions, average="macro", zero_division=0),
        "labels": active_labels,
        "confusion_matrix": confusion_matrix(
            target, predictions, labels=active_labels
        ).tolist(),
        "classification_report": classification_report(
            target,
            predictions,
            labels=active_labels,
            output_dict=True,
            zero_division=0,
        ),
    }

    report_out_path = Path(args.report_out)
    report_out_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved evaluation: {report_out_path.resolve()}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    return metrics


if __name__ == "__main__":
    evaluate()

