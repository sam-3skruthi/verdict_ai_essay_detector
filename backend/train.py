"""Fit the detector and write the artifacts the app loads at startup."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.model.detector import Detector, feature_columns

BUILD = Path("backend/data/build")
ARTIFACTS = Path("backend/artifacts")

def load() -> pd.DataFrame:
    style = pd.read_parquet(BUILD / "features_modelfree.parquet")
    token = pd.read_parquet(BUILD / "token_features.parquet")
    return style.merge(token, on="sentence_id")

def main() -> None:
    data = load()
    train = data[data.split == "train"]
    val = data[data.split == "val"]

    detector = Detector().fit(train, val)
    detector.save(ARTIFACTS)

    print(f"fitted on {len(train)} sentences, calibrated on {len(val)}")
    print(f"  features:  {len(detector.features)}")
    print(f"  threshold: {detector.threshold:.4f}")
    print(f"  -> {ARTIFACTS}")

if __name__ == "__main__":
    main()
