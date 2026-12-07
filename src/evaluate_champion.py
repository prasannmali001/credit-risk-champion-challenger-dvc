"""Stage 7: Final unbiased evaluation of Champion model on LOCKED Test Set."""
import json
import joblib
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, confusion_matrix
)


def main() -> None:
    with open("reports/champion_info.json", "r", encoding="utf-8") as f:
        champ_info = json.load(f)

    X_test = np.load("Data/processed/X_test.npy")
    y_test = np.load("Data/processed/y_test.npy")

    model = joblib.load("models/champion_model.joblib")
    thresh = champ_info["optimal_threshold"]

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "champion_model": champ_info["champion_model"],
        "threshold": thresh,
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 5),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 5),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 5),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 5),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 5),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    with open("reports/test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[FINAL TEST METRICS] Champion: {metrics['champion_model']} | PR-AUC: {metrics['test_pr_auc']} | ROC-AUC: {metrics['test_roc_auc']} | F1: {metrics['test_f1']}")


if __name__ == "__main__":
    main()