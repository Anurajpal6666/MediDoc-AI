"""Clean the raw laboratory dataset and save processed CSV + label map."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "datasets" / "raw" / "laboratory__data.csv"
PROCESSED_DIR = ROOT / "datasets" / "processed"


def clean_data() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw data
    df = pd.read_csv(RAW_FILE)
    print("Original shape:", df.shape)

    # 2. Standardize column names
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(
        columns={
            "AST (aspartate aminotransferase)": "AST",
            "ALT (alanine aminotransferase)": "ALT",
            "Cholestrol": "Cholesterol",
        }
    )

    # 3. Clean string columns and remove duplicates / missing values
    df["Gender"] = df["Gender"].astype(str).str.strip()
    df["Disease"] = df["Disease"].astype(str).str.strip()
    df = df.drop_duplicates().dropna().reset_index(drop=True)

    # 4. Remove corrupted extreme outliers (e.g., Hemoglobin > 25 or RBC > 10)
    # Keep low RBC (> 0) because severe Anemia cases legitimately have low RBC.
    before_filter = len(df)
    df = df[(df["Hemoglobin"] >= 2.0) & (df["Hemoglobin"] <= 25.0)]
    df = df[(df["RBC"] > 0.0) & (df["RBC"] <= 10.0)]
    df = df.reset_index(drop=True)
    print(f"Removed {before_filter - len(df)} corrupted outlier rows")

    # 5. Encode Gender and Disease cleanly
    df["Gender_id"] = df["Gender"].map({"Female": 0, "Male": 1})
    if df["Gender_id"].isna().any():
        bad_genders = df.loc[df["Gender_id"].isna(), "Gender"].unique().tolist()
        raise ValueError(f"Unexpected Gender values: {bad_genders}")
    df["Gender_id"] = df["Gender_id"].astype(int)

    classes = sorted(df["Disease"].unique())
    label_to_id = {name: idx for idx, name in enumerate(classes)}
    df["label"] = df["Disease"].map(label_to_id).astype(int)

    # 6. Save cleaned dataset and label map
    out_csv = PROCESSED_DIR / "laboratory_data_clean.csv"
    out_map = PROCESSED_DIR / "label_map.json"
    df.to_csv(out_csv, index=False)
    out_map.write_text(json.dumps(label_to_id, indent=2), encoding="utf-8")

    print("Cleaned shape:", df.shape)
    print("Saved CSV:", out_csv)
    print("Saved label map:", out_map)
    print("\nClass distribution:")
    print(df["Disease"].value_counts().to_string())
    return df


if __name__ == "__main__":
    clean_data()
