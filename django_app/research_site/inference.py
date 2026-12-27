"""Portable exact inference for exported numeric histogram-gradient boosting trees.

This module has no ML-library imports, unpickling, network access or mutable state.
The independently fitted scikit-learn model is exported and compared on all holdout
records by tools/export_demo_models.py. This runtime performs tree traversal at
request time, not lookup of precomputed probabilities.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "demo_models.json"

@lru_cache(maxsize=1)
def models():
    data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported inference schema")
    return data

def infer(track, profile):
    model = models()["tracks"][track]
    values = [
        (float(profile[name]) - mean) / scale
        for name, mean, scale in model["numeric"]
    ]
    for name, categories in model["categorical"]:
        values.extend(float(profile[name] == category) for category in categories)
    logits = list(model["baseline"])
    for iteration in model["trees"]:
        for index, tree in enumerate(iteration):
            node_index = 0
            while True:
                node = tree[node_index]
                if len(node) == 1:
                    logits[index] += node[0]
                    break
                feature, threshold, left, right = node
                node_index = left if values[feature] <= threshold else right
    maximum = max(logits)
    exps = [math.exp(value - maximum) for value in logits]
    denominator = sum(exps)
    return {label: score / denominator for label, score in zip(model["labels"], exps)}
