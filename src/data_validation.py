"""Stage 2: Data Validation — Fail-fast schema, null, and target checks.




    [params.yaml]                              [Data/interim/train.csv]
  ├── required_columns (7 cols)                    (Stage 1 ka output)
  └── max_missing_ratio: 0.75                              │
         │                                                 │
         └────────────────────────┬────────────────────────┘
                                  ▼
                       [src/data_validation.py]
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼             ▼
               Check 1:       Check 2:      Check 3:
           Required Cols    TARGET {0,1}   Max Null <= 0.75
           (Sab 7 hain?)    (Sirf 0/1?)   (75% se kam?)
                    │             │             │
                    └─────────────┼─────────────┘
                                  ▼
                Save JSON ──► reports/validation_report.json
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
             `errors` KHALI HAI         `errors` MEIN BUG HAI
             (validation_passed: true)  (validation_passed: false)
                     │                         │
                     ▼                         ▼
                Exit Code 0               `sys.exit(1)`
          (DVC ko signal: "PASS!       (DVC ko signal: "FAIL!
           Stage 3 chalao!")            Pipeline yahin rok do!")    """




import json
import sys
from pathlib import Path
import pandas as pd
import yaml


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data_validation"]

    train_df = pd.read_csv("Data/interim/train.csv")
    errors = []

    # 1. Required columns check
    missing_cols = [c for c in params["required_columns"] if c not in train_df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # 2. Target binary check (sirf 0 aur 1 hone chahiye)
    unique_targets = set(train_df["TARGET"].dropna().unique())
    if not unique_targets.issubset({0, 1}):
        errors.append(f"Invalid TARGET values found: {unique_targets}")

    # 3. Max missing ratio check
    max_null = float(train_df.isnull().mean().max())
    if max_null > params["max_missing_ratio"]:
        errors.append(f"Max missing ratio {max_null:.2f} exceeds limit {params['max_missing_ratio']}")

    report = {
        "validation_passed": len(errors) == 0,
        "train_rows": int(len(train_df)),
        "train_cols": int(train_df.shape[1]),
        "max_missing_ratio_observed": round(max_null, 4),
        "default_rate_pct": round(float(train_df["TARGET"].mean() * 100), 2),
        "errors": errors,
    }

    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if errors:
        print(f"[VALIDATION FAILED] {errors}")
        sys.exit(1)  # Pipeline ko yahin rok dega!

    print(f"[VALIDATION PASSED] Rows: {report['train_rows']} | Default Rate: {report['default_rate_pct']}%")


if __name__ == "__main__":
    main()