from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from chess_ml.features import TARGET_LABELS, build_preprocessor, load_games_csv, prepare_features


def _build_model(name: str, random_state: int):
    if name == "logistic":
        return LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a chess outcome prediction model.")
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/sample_chess_games.csv",
        help="Path to input CSV data.",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default="models/chess_outcome_model.joblib",
        help="Path where model artifact is saved.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default="reports/train_metrics.json",
        help="Path where training metrics JSON is saved.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["logistic", "random_forest"],
        default="logistic",
        help="Model algorithm to train.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set ratio (0-1).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def train() -> dict:
    args = parse_args()

    dataset = load_games_csv(args.data)
    features, target = prepare_features(dataset, require_target=True)
    assert target is not None

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=target,
    )

    model = _build_model(args.algorithm, args.random_state)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    label_order = [label for label in TARGET_LABELS if label in target.unique()]
    if not label_order:
        label_order = sorted(target.unique())

    metrics = {
        "algorithm": args.algorithm,
        "data_path": str(Path(args.data).resolve()),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "labels": label_order,
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=label_order
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=label_order,
            output_dict=True,
            zero_division=0,
        ),
        "train_class_distribution": y_train.value_counts().to_dict(),
        "test_class_distribution": y_test.value_counts().to_dict(),
    }

    model_out_path = Path(args.model_out)
    report_out_path = Path(args.report_out)
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": pipeline,
        "label_order": label_order,
        "algorithm": args.algorithm,
    }
    joblib.dump(artifact, model_out_path)
    report_out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model: {model_out_path.resolve()}")
    print(f"Saved metrics: {report_out_path.resolve()}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
