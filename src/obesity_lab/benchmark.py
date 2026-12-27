"""Compare feature sets using one grouped holdout and train-only model selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "NObeyesdad"
LABELS = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
          "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"]
CATEGORICAL = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
NUMERIC = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
LIFESTYLE = [x for x in CATEGORICAL + NUMERIC if x not in {"Height", "Weight"}]
TRACKS = {"all": CATEGORICAL + NUMERIC, "lifestyle": LIFESTYLE, "body_measurements": ["Height", "Weight", "BMI"]}
SOURCE_SHA = "28b6991062855d3d15642e38b1aa9d1b32fb7abbb5abf5b096f1868cd706154b"


def load_data(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    required = set(CATEGORICAL + NUMERIC + [TARGET])
    if set(raw.columns) != required or raw.isna().any().any():
        raise ValueError("Unexpected source schema or missing values")
    if set(raw[TARGET]) != set(LABELS) or (raw["Height"] <= 0).any():
        raise ValueError("Unexpected class labels or invalid height")
    df = raw.drop_duplicates().reset_index(drop=True)
    df["BMI"] = df["Weight"] / df["Height"] ** 2
    return df, {"raw_rows": len(raw), "unique_rows": len(df),
                "removed_exact_duplicates": len(raw) - len(df),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def split_data(df: pd.DataFrame):
    # The same group binds rows with identical non-anthropometric inputs,
    # preventing overlap even in the reduced-feature experiment.
    group = pd.util.hash_pandas_object(df[LIFESTYLE], index=False).to_numpy()
    y = df[TARGET]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(outer.split(df, y, group))
    if set(group[train]) & set(group[test]):
        raise AssertionError("Group leakage")
    if set(train) & set(test) or set(y.iloc[train]) != set(LABELS) or set(y.iloc[test]) != set(LABELS):
        raise AssertionError("Invalid holdout")
    return train, test, group


def make_model(features, name):
    categorical = [c for c in features if c in CATEGORICAL]
    numeric = [c for c in features if c not in categorical]
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
    ])
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                          class_weight="balanced", random_state=SEED, n_jobs=1),
        "gradient": HistGradientBoostingClassifier(max_iter=120, learning_rate=.08,
                                                    max_leaf_nodes=15, random_state=SEED)
    }
    return Pipeline([("preprocessing", prep), ("classifier", models[name])])


def evaluate(df, train, test, groups, features):
    x, y = df[features], df[TARGET]
    tr_x, te_x, tr_y, te_y = x.iloc[train], x.iloc[test], y.iloc[train], y.iloc[test]
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
                 .split(tr_x, tr_y, groups[train]))
    for a, b in folds:
        assert not set(groups[train][a]) & set(groups[train][b])
    records = []
    estimators = {}
    for name in ("dummy", "logistic", "forest", "gradient"):
        pipe = make_model(features, name)
        cvs = cross_val_score(pipe, tr_x, tr_y, cv=folds, scoring="f1_macro", n_jobs=1)
        pipe.fit(tr_x, tr_y)
        estimators[name] = pipe
        records.append({"model": name, "cv_macro_f1": float(cvs.mean()), "cv_std": float(cvs.std())})
    chosen = max(records, key=lambda row: row["cv_macro_f1"])["model"]
    # Reporting separates train validation from the untouched test. The winner
    # is fixed by CV before any test score is evaluated.
    for record in records:
        pipe = estimators[record["model"]]
        pred = pipe.predict(te_x)
        prob = pipe.predict_proba(te_x)
        record.update(accuracy=float(accuracy_score(te_y, pred)),
                      macro_f1=float(f1_score(te_y, pred, average="macro")),
                      balanced_accuracy=float(balanced_accuracy_score(te_y, pred)),
                      log_loss=float(log_loss(te_y, prob, labels=pipe.classes_)),
                      confusion=confusion_matrix(te_y, pred, labels=LABELS).tolist())
    imp = permutation_importance(estimators[chosen], te_x, te_y, n_repeats=5,
                                 random_state=SEED, scoring="f1_macro", n_jobs=1)
    importance = sorted([{"feature": feature, "mean": float(m), "std": float(s)}
                         for feature, m, s in zip(features, imp.importances_mean, imp.importances_std)],
                        key=lambda row: -row["mean"])
    return {"features": features, "selected": chosen, "models": records, "importance": importance}


def benchmark(path: Path) -> dict:
    df, provenance = load_data(path)
    train, test, groups = split_data(df)
    return {"schema_version": 1, "seed": SEED, "dataset": provenance,
            "software": {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
            "split": {"train": len(train), "test": len(test), "train_groups": len(set(groups[train])),
                      "test_groups": len(set(groups[test])), "overlapping_groups": 0,
                      "test_distribution": [int((df.iloc[test][TARGET] == c).sum()) for c in LABELS]},
            "labels": LABELS,
            "tracks": {track: evaluate(df, train, test, groups, features) for track, features in TRACKS.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/obesity.csv"))
    parser.add_argument("--output", type=Path, default=Path("web/results.json"))
    args = parser.parse_args()
    result = benchmark(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for track, data in result["tracks"].items():
        best = next(r for r in data["models"] if r["model"] == data["selected"])
        print(f"{track}: {data['selected']} | CV F1={best['cv_macro_f1']:.4f} | test F1={best['macro_f1']:.4f}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
