"""Quick exploratory summary of the raw and cleaned laboratory datasets."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "datasets" / "raw" / "laboratory__data.csv"
CLEAN_FILE = ROOT / "datasets" / "processed" / "laboratory_data_clean.csv"


def summarize(path: Path, title: str) -> None:
    if not path.exists():
        print(f"[{title}] File not found: {path}")
        return

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    print(f"\n=== {title} ({path.name}) ===")
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    if "Disease" in df.columns:
        print("\nDisease counts:")
        print(df["Disease"].astype(str).str.strip().value_counts().to_string())
    print("\nNumeric summary:")
    print(df.describe().T[["min", "mean", "std", "max"]].round(3).to_string())


if __name__ == "__main__":
    summarize(RAW_FILE, "Raw Dataset")
    summarize(CLEAN_FILE, "Cleaned Dataset")
