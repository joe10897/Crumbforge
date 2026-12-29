"""Pareto sweep: bytes vs accuracy vs robustness, scaled-up search.

Protocol (fixed for every config):
  fit = train[:20000], val = train[20000:30000], test = official test.
  snap -> evolve (pop 128, 200 generations, fitness on 3,000 fit samples)
       -> hill-climb on fit[:10000].
  Test touched once per config for reporting; selection uses val.
Writes experiments/pareto_results.json incrementally.
"""
import json
import time
from pathlib import Path

import numpy as np

from crumbforge import datasets, emit, features, search

HERE = Path(__file__).parent
MAXK = 150
CONFIGS = (
    [("mnist", gen, k) for gen in ("pow", "mod89") for k in (32, 57, 100, 150)]
    + [("fashion", gen, k) for gen in ("pow", "mod89") for k in (57, 100)]
)


def shift(Xs, k):
    out = np.zeros_like(Xs)
    out[:, k:, :] = Xs[:, :-k, :]
    return out


def feature_cache(dataset):
    p = HERE / f"cache_{dataset}_grad2_{MAXK}.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    xtr, ytr, xte, yte = datasets.load(dataset)
    data = {
        "F_fit": features.extract("grad2", xtr[:20000], MAXK),
        "y_fit": ytr[:20000],
        "F_val": features.extract("grad2", xtr[20000:30000], MAXK),
        "y_val": ytr[20000:30000],
        "F_te": features.extract("grad2", xte, MAXK),
        "y_te": yte,
        "F_s1": features.extract("grad2", shift(xte, 1), MAXK),
        "F_s3": features.extract("grad2", shift(xte, 3), MAXK),
    }
    np.savez_compressed(p, **data)
    return data


def main():
    rows = []
    out = HERE / "pareto_results.json"
    ceilings = {}
    for dataset, gen, k in CONFIGS:
        print(f"\n=== {dataset} {gen} k={k} ===", flush=True)
        t0 = time.time()
        d = feature_cache(dataset)
        F_fit, y_fit = d["F_fit"][:, :k], d["y_fit"]
        F_val, y_val = d["F_val"][:, :k], d["y_val"]
        F_te, y_te = d["F_te"][:, :k], d["y_te"]
        if (dataset, k) not in ceilings:
            model = search.train_softmax(F_fit, y_fit)
            ceilings[(dataset, k)] = (model, round(search.softmax_acc(model, F_val, y_val), 2))
        model, ceiling_val = ceilings[(dataset, k)]
        W, b, mu, sd = model
        key = search.snap(gen, W, sd)
        rng = np.random.default_rng(0)
        sub = rng.choice(len(F_fit), size=3000, replace=False)
        key = search.evolve(gen, F_fit[sub], y_fit[sub], pop_size=128,
                            generations=200, seed_key=key, log=print)
        key = search.hill_climb(gen, key, F_fit[:10000], y_fit[:10000], log=print)
        src = emit.program(gen, "grad2", bytes(key.tolist()))
        row = {
            "dataset": dataset, "generator": gen, "transform": "grad2",
            "features": k, "bytes": emit.byte_count(src),
            "ceiling_val": ceiling_val,
            "val_acc": round(search.key_acc(gen, key, F_val, y_val), 2),
            "test_acc": round(search.key_acc(gen, key, F_te, y_te), 2),
            "test_shift1px": round(search.key_acc(gen, key, d["F_s1"][:, :k], y_te), 2),
            "test_shift3px": round(search.key_acc(gen, key, d["F_s3"][:, :k], y_te), 2),
            "seconds": round(time.time() - t0, 1),
            "program": src,
        }
        rows.append(row)
        out.write_text(json.dumps(rows, indent=2))
        print(json.dumps({kk: vv for kk, vv in row.items() if kk != "program"}), flush=True)
    print("\nwrote pareto_results.json")


if __name__ == "__main__":
    main()
