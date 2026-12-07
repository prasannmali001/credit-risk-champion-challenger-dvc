"""Stage 1: Data Ingestion — Stratified Train / Val / Test split



[params.yaml]                             [Data/raw/application_train.csv]
  ├── raw_path: "Data/raw/application_train.csv"      (307,511 rows × 122 cols)
  ├── test_size: 0.30                                            │
  ├── val_ratio_of_temp: 0.50                                    │
  └── random_state: 42                                           │
         │                                                       │
         └──────────────────────────┬────────────────────────────┘
                                    ▼
                       [src/data_ingestion.py]
                                    │
                  ┌─────────────────┴─────────────────┐  ◄── Cut 1 (test_size = 0.30)
                  ▼                                   ▼      stratify = df["TARGET"]
       train_df (70% = ~2,15,257 rows)      temp_df (30% = ~92,254 rows)
                  │                                   │
                  │                     ┌─────────────┴─────────────┐  ◄── Cut 2 (0.50)
                  │                     ▼                           ▼      stratify = temp_df["TARGET"]
                  │           val_df (15% = ~46,127)      test_df (15% = ~46,127)
                  │                     │                           │
                  ▼                     ▼                           ▼
         ┌─────────────────────────────────────────────────────────────────┐
         │                 Folder: Data/interim/                           │
         │   ├── train.csv  (70% rows, ~8.07% defaulters)                  │
         │   ├── val.csv    (15% rows, ~8.07% defaulters)                  │
         │   └── test.csv   (15% rows, ~8.07% defaulters)                  │
         └─────────────────────────────────────────────────────────────────┘    ."""




from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def main() -> None:
    # params.yaml se settings padh rahe hain
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data_ingestion"]

    df = pd.read_csv(params["raw_path"])

    # Stratified split: 70% Train, 15% Val, 15% Test (har split mein exact 8.07% defaulters)
    train_df, temp_df = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["TARGET"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=params["val_ratio_of_temp"],
        random_state=params["random_state"],
        stratify=temp_df["TARGET"],
    )

    out_dir = Path("Data/interim")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    print(f"[INGESTION] Train: {train_df.shape} | Val: {val_df.shape} | Test: {test_df.shape}")


if __name__ == "__main__":
    main()