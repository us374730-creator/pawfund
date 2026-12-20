"""Pet profile -> adoption speed / need model using the PetFinder.my Adoption Prediction data.

Expects data/raw/train.csv (Kaggle: petfinder-adoption-prediction).
AdoptionSpeed: 0 = same day ... 4 = not adopted after 100 days.
Higher predicted speed => slower adoption => higher "need" => higher urgency for fundraising.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
import joblib

FEATURES = ["Type", "Age", "Breed1", "Gender", "Color1", "MaturitySize", "FurLength", "Vaccinated",
            "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
            "desc_len", "has_name"]


def load(path="data/raw/train.csv"):
    df = pd.read_csv(path)
    df["desc_len"] = df.get("Description", pd.Series([""] * len(df))).fillna("").str.len()
    df["has_name"] = df.get("Name", pd.Series([""] * len(df))).notna().astype(int)
    return df


def train(path="data/raw/train.csv", out="data/processed/profile_model.joblib"):
    df = load(path)
    X, y = df[FEATURES], df["AdoptionSpeed"]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    model = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=300,
                                           categorical_features=[FEATURES.index(c) for c in
                                           ("Type", "Breed1", "Color1", "State", "Gender")], random_state=0)
    model.fit(Xtr, ytr)
    pred = model.predict(Xva)
    baseline = np.full(len(yva), ytr.mode()[0])
    res = {
        "accuracy": float((pred == yva).mean()),
        "baseline_accuracy": float((baseline == yva).mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(yva, pred, weights="quadratic")),
        "baseline_qwk": float(cohen_kappa_score(yva, baseline, weights="quadratic")),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(model, out)
    json.dump(res, open("outputs/profile_model_metrics.json", "w"), indent=2)
    return res


def urgency_score(model, row: dict) -> float:
    """0..1 urgency = expected AdoptionSpeed / 4 for one pet profile."""
    x = pd.DataFrame([{c: row.get(c, 0) for c in FEATURES}])
    proba = model.predict_proba(x)[0]
    return float((proba * model.classes_).sum() / 4)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run: python scripts/download_data.py")
    print(json.dumps(train(path), indent=2))
