"""Benchmark CrumbForge configs with strict train/val/test separation.

Usage: PYTHONPATH=src python3 -u experiments/benchmark.py
Writes experiments/benchmark_results.json (measured numbers only).
"""
import json
import time
from pathlib import Path

import numpy as np

from crumbforge import datasets, emit, features, search

CONFIGS = [
    # dataset, generator, transform, k, evolve_generations
    ("mnist", "pow", "grad2", 57, 60),
    ("mnist", "mod89", "grad2", 57, 60),
    ("fashion", "pow", "grad2", 57, 60),
    ("mnist", "pow", "grad2", 100, 60),
]


def shift(Xs, k):
    out = np.zeros_like(Xs)
    out[:, k:, :] = Xs[:, :-k, :]
    return out


def run_one(dataset, gen, transform, k, evolve_gens):
    t0 = time.time()
    xtr, ytr, xte, yte = datasets.load(dataset)
    x_fit, y_fit = xtr[:20000], ytr[:20000]
    x_val, y_val = xtr[20000:30000], ytr[20000:30000]
    F_fit = features.extract(transform, x_fit, k)
    F_val = features.extract(transform, x_val, k)
    F_te = features.extract(transform, xte, k)
    model = search.train_softmax(F_fit, y_fit)
    W, b, mu, sd = model
    key = search.snap(gen, W, sd)
    if evolve_gens:
        key = search.evolve(gen, F_fit[:5000], y_fit[:5000],
                            generations=evolve_gens, seed_key=key, log=print)
    key = search.hill_climb(gen, key, F_fit, y_fit, log=print)
    src = emit.program(gen, transform, bytes(key.tolist()))
    row = {
        "dataset": dataset, "generator": gen, "transform": transform,
        "features": k, "evolve_generations": evolve_gens,
        "bytes": emit.byte_count(src),
        "ceiling_val": round(search.softmax_acc(model, F_val, y_val), 2),
        "val_acc": round(search.key_acc(gen, key, F_val, y_val), 2),
        "test_acc": round(search.key_acc(gen, key, F_te, yte), 2),
        "seconds": round(time.time() - t0, 1),
        "program": src,
    }
    for s in (1, 3):
        F_s = features.extract(transform, shift(xte, s), k)
        row[f"test_shift{s}px"] = round(search.key_acc(gen, key, F_s, yte), 2)
    print(json.dumps({kk: vv for kk, vv in row.items() if kk != "program"}))
    return row


if __name__ == "__main__":
    rows = []
    for cfg in CONFIGS:
        print(f"\n=== {cfg} ===", flush=True)
        rows.append(run_one(*cfg))
        out = Path(__file__).parent / "benchmark_results.json"
        out.write_text(json.dumps(rows, indent=2))
    print("\nwrote benchmark_results.json")
