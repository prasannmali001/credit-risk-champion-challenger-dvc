"""Stage 5: Dynamically pick Top-K models from leaderboard & train OOF Stacking.   


[params.yaml -> stacking]              [reports/challenger_leaderboard.json]
  ├── top_k: 3                           (Stage 4 se sorted: Best -> Worst)
  ├── cv_folds: 3                        1. lightgbm  (0.256) ◄─┐
  └── random_state: 42                   2. catboost  (0.254) ◄─┼── leaderboard[:3]
         │                               3. xgboost   (0.252) ◄─┘   (Auto-Picked!)
         │                               4. lr        (0.234)
         │                               5. rf        (0.224)
         │                                        │
         └───────────────────┬────────────────────┘
                             ▼
            Step 1: clone(joblib.load(model_path))
            (Trained models load karke unka dimaag RESET karo,
             par exact hyperparameters barkarar rakho!)
                             │
                             ▼
            Step 2: StackingClassifier(cv=3, stack_method="predict_proba")
            ├── 3-Fold OOF Probabilities on X_train (Zero Leakage!)
            └── Meta-Model (LogisticRegression) seekhta hai:
                "Kis base model par kitna bharosa karna hai?"
                             │
                             ▼
            Step 3: Predict on X_val (Test Set abhi bhi LOCKED hai!)
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
  models/challengers/stacking.joblib   reports/stacking_metrics.json
  (Trained Stacking Model)             (Stage 6 Champion Gate ke liye score)
"""
import json
from pathlib import Path
import joblib
import numpy as np
import yaml
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        p = yaml.safe_load(f)["stacking"]

    with open("reports/challenger_leaderboard.json", "r", encoding="utf-8") as f:
        leaderboard = json.load(f)

    # DYNAMIC SELECTION: Leaderboard se automatically Top-K best models uthao!
    top_k = p["top_k"]
    selected = leaderboard[:top_k]
    selected_names = [m["model_name"] for m in selected]
    print(f"[STACKING] Auto-selected Top-{top_k} base models: {selected_names}")

    # Har selected model ko load karke fresh unfitted clone() banao (OOF CV ke liye)
    base_estimators = [
        (m["model_name"], clone(joblib.load(m["model_path"])))
        for m in selected
    ]

    X_train = np.load("Data/processed/X_train.npy")
    y_train = np.load("Data/processed/y_train.npy")
    X_val = np.load("Data/processed/X_val.npy")
    y_val = np.load("Data/processed/y_val.npy")

    stack_model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=p["random_state"]
        ),
        cv=p["cv_folds"],
        stack_method="predict_proba",
        n_jobs=-1,
    )

    stack_model.fit(X_train, y_train)
    y_prob = stack_model.predict_proba(X_val)[:, 1]

    model_path = Path("models/challengers/stacking.joblib")
    joblib.dump(stack_model, model_path)

    stack_report = {
        "model_name": "stacking",
        "base_models": selected_names,
        "model_path": str(model_path),
        "val_pr_auc": round(float(average_precision_score(y_val, y_prob)), 5),
        "val_roc_auc": round(float(roc_auc_score(y_val, y_prob)), 5),
    }

    with open("reports/stacking_metrics.json", "w", encoding="utf-8") as f:
        json.dump(stack_report, f, indent=2)

    print(f"[STACKING DONE] Val PR-AUC: {stack_report['val_pr_auc']} | ROC-AUC: {stack_report['val_roc_auc']}")


if __name__ == "__main__":
    main()