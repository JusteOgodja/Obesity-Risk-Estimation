"""Fit the independently implemented, train-CV-selected models and verify portable inference.

The complete 418-row holdout is used only for parity (not selection or fitting).
All synthetic cases are also compared numerically with scikit-learn.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from obesity_lab.benchmark import load_data, split_data, make_model, TRACKS, TARGET
from sklearn.metrics import f1_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "django_app"))
from research_site import inference
from research_site.profiles import PROFILES

def export(data_path, report_path, model_path):
    data, provenance = load_data(data_path)
    train, test, _ = split_data(data)
    benchmark = json.loads(report_path.read_text(encoding="utf-8"))
    if benchmark["dataset"] != provenance:
        raise ValueError("Benchmark dataset identity differs")
    artifact = {"schema_version": 1, "dataset_sha256": provenance["sha256"],
                "train_records": len(train), "heldout_records": len(test), "tracks": {}}
    fitted = {}
    for track in ("all", "lifestyle"):
        selection = benchmark["tracks"][track]["selected"]
        if selection != "gradient":
            raise ValueError("Portable runtime expects the CV-selected gradient model")
        features = TRACKS[track]
        pipeline = make_model(features, selection)
        pipeline.fit(data.iloc[train][features], data.iloc[train][TARGET])
        prep, detector = pipeline.named_steps["preprocessing"], pipeline.named_steps["classifier"]
        numeric = prep.transformers_[0][2]
        categorical = prep.transformers_[1][2]
        scaler = prep.named_transformers_["numeric"]
        encoder = prep.named_transformers_["categorical"]
        tree_list = []
        for iteration in detector._predictors:
            current = []
            for tree in iteration:
                nodes = []
                for node in tree.nodes:
                    if node["is_leaf"]:
                        nodes.append([float(node["value"])])
                    else:
                        if node["is_categorical"]:
                            raise ValueError("Unexpected categorical split")
                        nodes.append([int(node["feature_idx"]), float(node["num_threshold"]),
                                      int(node["left"]), int(node["right"])])
                current.append(nodes)
            tree_list.append(current)
        artifact["tracks"][track] = {
            "labels": detector.classes_.tolist(),
            "numeric": [(name, float(mean), float(scale))
                        for name, mean, scale in zip(numeric, scaler.mean_, scaler.scale_)],
            "categorical": [(name, categories.tolist())
                            for name, categories in zip(categorical, encoder.categories_)],
            "baseline": detector._baseline_prediction.ravel().tolist(),
            "trees": tree_list,
        }
        assert np.isfinite(prep.transform(data.iloc[test][features])).all()
        best = next(record for record in benchmark["tracks"][track]["models"] if record["model"] == selection)
        score = f1_score(data.iloc[test][TARGET], pipeline.predict(data.iloc[test][features]), average="macro")
        if abs(score - best["macro_f1"]) > 0.03:
            raise ValueError(f"Holdout score mismatch on {track}")
        fitted[track] = pipeline
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(artifact, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    inference.MODEL_PATH = model_path
    inference.models.cache_clear()
    verify_fitted(data, test, fitted)
    print(f"Exported {model_path.stat().st_size} bytes")

def verify_fitted(data, test, fitted):
    for track, pipe in fitted.items():
        features = TRACKS[track]
        holdout = data.iloc[test][features].to_dict("records")
        cases = [profile for _, profile in PROFILES.values()]
        rows = holdout + cases
        expected = pipe.predict_proba(pd.DataFrame(rows)[features])
        actual = np.array([[inference.infer(track, row)[label] for label in pipe.classes_] for row in rows])
        difference = float(np.max(np.abs(expected - actual)))
        np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-10)
        print(f"{track}: {len(rows)} parity cases, max error {difference:.2e}")

def verify_existing(data_path, model_path):
    data, _ = load_data(data_path)
    train, test, _ = split_data(data)
    inference.MODEL_PATH = model_path
    inference.models.cache_clear()
    fitted = {}
    for track in ("all", "lifestyle"):
        fitted[track] = make_model(TRACKS[track], "gradient").fit(
            data.iloc[train][TRACKS[track]], data.iloc[train][TARGET])
    verify_fitted(data, test, fitted)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/obesity.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "web/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "django_app/research_site/demo_models.json")
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    if args.verify_existing:
        verify_existing(args.data, args.output)
    else:
        export(args.data, args.report, args.output)
