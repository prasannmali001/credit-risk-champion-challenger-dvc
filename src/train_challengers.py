"""Stage 4: Train 5 Challenger models & rank them on Validation PR-AUC.  



 [params.yaml -> challengers]               [Data/processed/]
  ├── lr_max_iter, rf_max_depth              ├── X_train.npy, y_train.npy
  ├── xgb_*, lgbm_*, cat_*                   └── X_val.npy,   y_val.npy
  └── random_state: 42                       (Notice: X_test.npy LOAD HI NAHI HUI!)
         │                                                │
         └────────────────────────┬───────────────────────┘
                                  ▼
             Step 1: scale_weight = (y_train==0) / (y_train==1)
                     (Sirf y_train se imbalance ratio — Zero Leakage!)
                                  │
                                  ▼
             Step 2: For Loop (5 Challengers Ek-Ek Karke)
             ├── 1. logistic_regression ──► .fit(X_train) ──► .predict_proba(X_val)
             ├── 2. random_forest       ──► .fit(X_train) ──► .predict_proba(X_val)
             ├── 3. xgboost             ──► .fit(X_train) ──► .predict_proba(X_val)
             ├── 4. lightgbm            ──► .fit(X_train) ──► .predict_proba(X_val)
             └── 5. catboost            ──► .fit(X_train) ──► .predict_proba(X_val)
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
         Save 5 Trained Models        Sort by `val_pr_auc` (High -> Low)
      models/challengers/*.joblib     ──► reports/challenger_leaderboard.json
                                          (Stage 5 Stacking & Stage 6 Champion
                                           isi JSON ko padh kar faisla lenge!)

                                           
   """
import json
from pathlib import Path
import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        p = yaml.safe_load(f)["challengers"]

    X_train = np.load("Data/processed/X_train.npy")
    y_train = np.load("Data/processed/y_train.npy")
    X_val = np.load("Data/processed/X_val.npy")
    y_val = np.load("Data/processed/y_val.npy")

    # Imbalance ratio sirf y_train se (Zero Leakage!)
    scale_weight = round(float((y_train == 0).sum() / (y_train == 1).sum()), 2)
    seed = p["random_state"]

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=p["lr_max_iter"], class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=p["rf_n_estimators"], max_depth=p["rf_max_depth"],
            class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=p["xgb_n_estimators"], max_depth=p["xgb_max_depth"],
            learning_rate=p["xgb_learning_rate"], scale_pos_weight=scale_weight,
            tree_method="hist", eval_metric="aucpr", random_state=seed, n_jobs=-1
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=p["lgbm_n_estimators"], max_depth=p["lgbm_max_depth"],
            learning_rate=p["lgbm_learning_rate"], class_weight="balanced",
            random_state=seed, n_jobs=-1, verbose=-1
        ),
        "catboost": CatBoostClassifier(
            iterations=p["cat_iterations"], depth=p["cat_depth"],
            learning_rate=p["cat_learning_rate"], auto_class_weights="Balanced",
            random_seed=seed, verbose=0
        ),
    }

    out_dir = Path("models/challengers")
    out_dir.mkdir(parents=True, exist_ok=True)
    leaderboard = []

    for name, model in models.items():
        print(f"[CHALLENGER] Training {name}...")
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]

        model_path = out_dir / f"{name}.joblib"
        joblib.dump(model, model_path)

        leaderboard.append({
            "model_name": name,
            "model_path": str(model_path),
            "val_pr_auc": round(float(average_precision_score(y_val, y_prob)), 5),
            "val_roc_auc": round(float(roc_auc_score(y_val, y_prob)), 5),
        })

    # PR-AUC ke hisaab se best-to-worst sort karo
    leaderboard.sort(key=lambda x: x["val_pr_auc"], reverse=True)

    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/challenger_leaderboard.json", "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2)

    print("[CHALLENGERS DONE] Top model:", leaderboard[0]["model_name"], leaderboard[0]["val_pr_auc"])


if __name__ == "__main__":
    main()