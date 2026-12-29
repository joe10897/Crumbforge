"""154B search fitting on 50k train images (val = last 10k train).

Previous rounds fit on 20k to keep a clean val slice; the original
program likely used all 60k. Here fit=train[:50000], val=train[50000:].
Val numbers are NOT comparable to earlier rounds (different slice);
the current best key is re-measured on the new val as the baseline.
6 snap restarts (fitness subset 5k, hill on random 20k of fit), then
4 crossover-evolve runs from top parents including the current best.
Selection by new val; test touched once for the winner.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from crumbforge import datasets, emit, features, search

HERE = Path(__file__).parent
GEN, K = "pow", 57


def key_of(program):
    return np.array([*re.search(r'b"(.*)"', program).group(1).encode()])


def main():
    xtr, ytr, xte, yte = datasets.load("mnist")
    cache = HERE / "cache_mnist_grad2_60k.npz"
    if cache.exists():
        z = np.load(cache); F_all = z["F_all"]
    else:
        F_all = features.extract("grad2", xtr, K)
        np.savez_compressed(cache, F_all=F_all)
    F_fit, y_fit = F_all[:50000], ytr[:50000]
    F_val, y_val = F_all[50000:], ytr[50000:]
    pool = []
    prev = json.loads((HERE / "multiseed3_result.json").read_text())
    prev_val = round(search.key_acc(GEN, key_of(prev["program"]), F_val, y_val), 2)
    pool.append({"seed": "current-best", "val_acc": prev_val, "program": prev["program"]})
    print(f"current best on new val (train[50000:]): {prev_val}", flush=True)

    W, b, mu, sd = search.train_softmax(F_fit, y_fit)
    print("ceiling val:", round(search.softmax_acc((W, b, mu, sd), F_val, y_val), 2),
          flush=True)
    keys = [key_of(prev["program"])]
    for seed in range(6):
        t0 = time.time()
        rng = np.random.default_rng(6000 + seed)
        mode = "magnitude" if seed % 2 == 0 else "direction"
        snap_key = search.snap(GEN, W, sd, mode=mode)
        sub = rng.choice(len(F_fit), size=5000, replace=False)
        key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=128,
                            generations=120, seed_key=snap_key,
                            mutation=0.02, seed=seed)
        hill_idx = rng.choice(len(F_fit), size=20000, replace=False)
        key = search.hill_climb(GEN, key, F_fit[hill_idx], y_fit[hill_idx])
        val = round(search.key_acc(GEN, key, F_val, y_val), 2)
        keys.append(key)
        pool.append({"seed": f"bigfit-restart{seed}-{mode}", "val_acc": val,
                     "program": emit.program(GEN, "grad2", bytes(key.tolist()))})
        print(f"restart{seed}-{mode}: val {val} ({time.time()-t0:.0f}s)", flush=True)
        (HERE / "bigfit_pool.json").write_text(json.dumps(pool, indent=2))

    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    parents = [key_of(r["program"]) for r in ranked[:6]]
    print("parents:", [(r["seed"], r["val_acc"]) for r in ranked[:6]], flush=True)
    for run in range(4):
        t0 = time.time()
        rng = np.random.default_rng(700 + run)
        children = []
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                for rep in range(2):
                    child = np.where(rng.random(K) < 0.5, parents[i], parents[j])
                    mask = rng.random(K) < 0.02
                    child[mask] = rng.choice(search.CHARS, size=int(mask.sum()))
                    children.append(child)
        sub = rng.choice(len(F_fit), size=5000, replace=False)
        key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=160,
                            generations=150, mutation=0.02, seed=run,
                            seed_pop=children + parents)
        hill_idx = rng.choice(len(F_fit), size=20000, replace=False)
        key = search.hill_climb(GEN, key, F_fit[hill_idx], y_fit[hill_idx])
        val = round(search.key_acc(GEN, key, F_val, y_val), 2)
        pool.append({"seed": f"bigfit-cross{run}", "val_acc": val,
                     "program": emit.program(GEN, "grad2", bytes(key.tolist()))})
        print(f"cross{run}: val {val} ({time.time()-t0:.0f}s)", flush=True)
        (HERE / "bigfit_pool.json").write_text(json.dumps(pool, indent=2))

    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    print("\nval ranking:", [(r["seed"], r["val_acc"]) for r in ranked[:8]], flush=True)
    best = ranked[0]
    key = key_of(best["program"])
    F_te = features.extract("grad2", xte, K)
    result = {"selected": best["seed"], "bytes": emit.byte_count(best["program"]),
              "val_acc_new_slice": best["val_acc"],
              "test_acc": round(search.key_acc(GEN, key, F_te, yte), 2),
              "program": best["program"]}
    for px in (1, 3):
        Xs = np.zeros_like(xte); Xs[:, px:, :] = xte[:, :-px, :]
        result[f"test_shift{px}px"] = round(
            search.key_acc(GEN, key, features.extract("grad2", Xs, K), yte), 2)
    (HERE / "bigfit_result.json").write_text(json.dumps(result, indent=2))
    print("\nRESULT", json.dumps({kk: vv for kk, vv in result.items() if kk != "program"}),
          flush=True)
    print(result["program"])


if __name__ == "__main__":
    main()
