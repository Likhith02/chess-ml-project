# Chess Outcome Prediction (Beginner ML Project)

This project predicts a chess game outcome (`white`, `black`, or `draw`) from simple game metadata.

It is designed for beginners so you can:
- learn core ML workflow end-to-end,
- practice interview-friendly explanations,
- and quickly show a working project on GitHub/LinkedIn.

## What You Learn

- Data loading and cleaning with `pandas`
- Feature engineering (rating gap, time control split)
- Multi-class classification with `scikit-learn`
- Model evaluation (`accuracy`, `macro F1`, confusion matrix)
- Saving and reusing a trained model

## Project Structure

```text
chess-ml-project/
  chess_ml/
    __init__.py
    features.py
    train.py
    evaluate.py
    predict.py
  data/
    raw/
      sample_chess_games.csv
  models/
  reports/
  requirements.txt
  .gitignore
```

## Quick Start (PowerShell)

```powershell
cd "C:\Users\likhi\OneDrive\Documents\New project\chess-ml-project"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m chess_ml.train
python -m chess_ml.evaluate
python -m chess_ml.predict
```

## Use Your Own Dataset

Default scripts use:
- `data/raw/sample_chess_games.csv`

Required columns in your CSV:
- `rated`
- `white_rating`
- `black_rating`
- `opening_eco`
- `opening_name`
- `opening_ply`
- `increment_code` (format like `10+5`)
- `winner` (`white`, `black`, or `draw`) or `victory_status=draw`

Run with your data:

```powershell
python -m chess_ml.train --data "data/raw/your_chess_games.csv"
python -m chess_ml.evaluate --data "data/raw/your_chess_games.csv"
```

## Interview Talking Points

- Problem: multi-class prediction of game outcome.
- Features: player ratings, rating difference, opening info, time control.
- Model choice: Logistic Regression baseline, Random Forest option.
- Evaluation: macro F1 for class balance, not only accuracy.
- Improvement ideas: more data, move-level features, ELO history, better draw handling.

