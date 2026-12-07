"""Stage 6: Compare ALL Single Challengers + Stacking -> Promote Champion.  

[reports/challenger_leaderboard.json]       [reports/stacking_metrics.json]
  (5 Single Challengers: LR, RF,              (1 OOF Stacking Model)
   XGB, LGBM, CatBoost)                                │
            │                                          │
            └────────────────────┬─────────────────────┘
                                 ▼
              Step 1: candidates.append(stack_info)
                      Sort ALL 6 by `val_pr_auc` (High -> Low)
                      ──► champion = candidates[0] (Winner!)
                                 │
                                 ▼
              Step 2: shutil.copyfile(champion["model_path"],
                                      "models/champion_model.joblib")
                      (No Retraining — Direct Artifact Promotion!)
                                 │
                                 ▼
              Step 3: If params["evaluation"]["optimize_threshold"] == True:
                      Load X_val.npy, y_val.npy (Test Set abhi bhi LOCKED!)
                      Test cutoffs 0.10 -> 0.85 (step 0.05) -> Pick Best F1 Threshold
                                 │
                   ┌─────────────┴─────────────┐
                   ▼                           ▼
     models/champion_model.joblib    reports/champion_info.json
     (Final Production Model)        (Winner name, scores, threshold,
                                      & full 6-model ranking audit!)

"""
import json
import shutil
import joblib
import numpy as np
import yaml
from sklearn.metrics import f1_score


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        eval_params = yaml.safe_load(f)["evaluation"]

    with open("reports/challenger_leaderboard.json", "r", encoding="utf-8") as f:
        candidates = json.load(f)

    with open("reports/stacking_metrics.json", "r", encoding="utf-8") as f:
        stack_info = json.load(f)

    # Stacking ko bhi race mein shamil karo — blindly winner mat mano!
    candidates.append(stack_info)
    candidates.sort(key=lambda x: x["val_pr_auc"], reverse=True)
    champion = candidates[0]

    # Winner model ko models/champion_model.joblib par promote (copy) karo
    shutil.copyfile(champion["model_path"], "models/champion_model.joblib")

    # Best threshold SIRF Validation set par optimize karo (Zero Test Leakage!)
    best_thresh = 0.50
    if eval_params["optimize_threshold"]:
        X_val = np.load("Data/processed/X_val.npy")
        y_val = np.load("Data/processed/y_val.npy")
        champ_model = joblib.load("models/champion_model.joblib")
        y_val_prob = champ_model.predict_proba(X_val)[:, 1]

        best_f1 = 0.0
        for t in np.arange(0.10, 0.90, 0.05):
            f1 = f1_score(y_val, (y_val_prob >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = round(float(t), 2)

    champion_info = {
        "champion_model": champion["model_name"],
        "val_pr_auc": champion["val_pr_auc"],
        "val_roc_auc": champion["val_roc_auc"],
        "optimal_threshold": best_thresh,
        "all_candidates_ranked": [
            {"model": c["model_name"], "val_pr_auc": c["val_pr_auc"]} for c in candidates
        ],
    }

    with open("reports/champion_info.json", "w", encoding="utf-8") as f:
        json.dump(champion_info, f, indent=2)

    print(f"[CHAMPION PROMOTED] {champion['model_name']} | Val PR-AUC: {champion['val_pr_auc']} | Thresh: {best_thresh}")


if __name__ == "__main__":
    main()