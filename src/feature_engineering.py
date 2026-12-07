"""Stage 3: Feature Engineering & Leakage-Free Preprocessing.

     [params.yaml]                                   [Data/interim/]
  ├── numeric_imputer: "median"                   ├── train.csv (70%)
  └── categorical_imputer: "most_frequent"        ├── val.csv   (15%)
         │                                        └── test.csv  (15%)
         │                                                │
         │                                                ▼
         │                             Step 1: add_domain_features()
         │                             (Row-level bug fixes + 5 Banking Ratios)
         │                                                │
         │                                                ▼
         │                             Step 2: Drop TARGET & SK_ID_CURR
         │                             ──► (X_train, y_train), (X_val, y_val), (X_test, y_test)
         │                                                │
         └──────────────────────────┬─────────────────────┘
                                    ▼
                       Step 3: ColumnTransformer
              ├── Num Track: SimpleImputer(median) ──► StandardScaler
              └── Cat Track: SimpleImputer(mode)   ──► OneHotEncoder
                                    │
                  ┌─────────────────┼─────────────────┐
                  ▼                 ▼                 ▼
          fit_transform()      transform()       transform()
            (X_train)            (X_val)           (X_test)
           [Rules Seekhe]    [Train Rules Lagaye] [Train Rules Lagaye]
                  │                 │                 │
                  └─────────────────┼─────────────────┘
                                    ▼  .astype(np.float32)  (50% RAM/Disk Bachat!)
          ┌──────────────────────────────────────────────────────────┐
          │  Data/processed/                 models/                 │
          │  ├── X_train.npy, y_train.npy    └── preprocessor.joblib │
          │  ├── X_val.npy,   y_val.npy          (Production Brain)  │
          │  └── X_test.npy,  y_test.npy                             │
          └──────────────────────────────────────────────────────────┘

"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Safe row-level cleaning & banking ratios (Zero Data Leakage)."""
    df = df.copy()
    # 1. DAYS_EMPLOYED 365243 bug fix + flag
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)

    # 2. Banking Domain Ratios
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1e-6)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1e-6)
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1e-6)
    df["EXT_SOURCE_MEAN"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    return df


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["feature_engineering"]

    train_df = add_domain_features(pd.read_csv("Data/interim/train.csv"))
    val_df = add_domain_features(pd.read_csv("Data/interim/val.csv"))
    test_df = add_domain_features(pd.read_csv("Data/interim/test.csv"))

    drop_cols = ["TARGET", "SK_ID_CURR"]
    X_train, y_train = train_df.drop(columns=drop_cols), train_df["TARGET"].to_numpy()
    X_val, y_val = val_df.drop(columns=drop_cols), val_df["TARGET"].to_numpy()
    X_test, y_test = test_df.drop(columns=drop_cols), test_df["TARGET"].to_numpy()

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy=params["numeric_imputer"])),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy=params["categorical_imputer"])),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])

    # FIT sirf X_train par! Val aur Test par sirf transform()!
    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_proc = preprocessor.transform(X_val).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    out_dir = Path("Data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)

    # .npy format CSV se 10x fast aur light hota hai!
    np.save(out_dir / "X_train.npy", X_train_proc)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val_proc)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "X_test.npy", X_test_proc)
    np.save(out_dir / "y_test.npy", y_test)
    joblib.dump(preprocessor, "models/preprocessor.joblib")

    print(f"[FEATURES] Saved .npy matrices -> Train: {X_train_proc.shape} | Val: {X_val_proc.shape} | Test: {X_test_proc.shape}")


if __name__ == "__main__":
    main()