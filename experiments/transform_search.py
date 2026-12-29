"""Search the top feature-transform variants at 154 bytes.

Per variant: 3 snap-seeded restarts (evolve 120 + hill 10k), then
crossover-evolution seeded from its top keys. Val selects across all
variants and against the current best (grad2_T3, val 91.44).
Test features are extracted only for the final winner.
"""
import json
import time
from pathlib import Path

import numpy as np

from crumbforge import datasets, search
from transforms import CANDIDATES, extract, overhead_and_k

HERE = Path(__file__).parent
VARIANTS = ["grad2_offset20", "grad2_T6", "grad2_T4", "grad2_T2", "rfftmag_T3"]


def program(expr, key):
    return (f'from numpy import*\nd=gradient\n'
            f'p=argmin([*b"{bytes(key.tolist()).decode()}"]**c_[11:21]@{expr})')


def main():
    xtr, ytr, xte, yte = datasets.load("mnist")
    y_fit, y_val = ytr[:20000], ytr[20000:30000]
    pool = [{"variant": "grad2_T3", "seed": "current-best", "val_acc": 91.44,
             "program": json.loads((HERE / "multiseed3_result.json").read_text())["program"]}]
    for name in VARIANTS:
        overhead, k, expr = overhead_and_k(name)
        z = np.load(HERE / f"cache_transform_{name}.npz")
        F_fit, F_val = z["F_fit"], z["F_val"]
        W, b, mu, sd = search.train_softmax(F_fit, y_fit)
        keys = []
        for seed in range(3):
            t0 = time.time()
            rng = np.random.default_rng(4000 + seed)
            mode = "magnitude" if seed % 2 == 0 else "direction"
            snap_key = search.snap("pow", W, sd, mode=mode)
            sub = rng.choice(len(F_fit), size=3000, replace=False)
            key = search.evolve("pow", F_fit[sub], y_fit[sub], pop_size=128,
                                generations=120, seed_key=snap_key,
                                mutation=0.02, seed=seed)
            key = search.hill_climb("pow", key, F_fit[:10000], y_fit[:10000])
            val = round(search.key_acc("pow", key, F_val, y_val), 2)
            keys.append(key)
            pool.append({"variant": name, "seed": f"restart{seed}-{mode}",
                         "val_acc": val, "program": program(expr, key)})
            print(f"{name} restart{seed}-{mode}: val {val} ({time.time()-t0:.0f}s)",
                  flush=True)
            (HERE / "transform_pool.json").write_text(json.dumps(pool, indent=2))
        # Crossover-evolution within variant.
        rng = np.random.default_rng(9)
        children = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                for rep in range(4):
                    child = np.where(rng.random(k) < 0.5, keys[i], keys[j])
                    mask = rng.random(k) < 0.02
                    child[mask] = rng.choice(search.CHARS, size=int(mask.sum()))
                    children.append(child)
        for run in range(2):
            t0 = time.time()
            sub = rng.choice(len(F_fit), size=3000, replace=False)
            key = search.evolve("pow", F_fit[sub], y_fit[sub], pop_size=160,
                                generations=150, mutation=0.02, seed=run,
                                seed_pop=children + keys)
            key = search.hill_climb("pow", key, F_fit[:10000], y_fit[:10000])
            val = round(search.key_acc("pow", key, F_val, y_val), 2)
            pool.append({"variant": name, "seed": f"cross{run}",
                         "val_acc": val, "program": program(expr, key)})
            print(f"{name} cross{run}: val {val} ({time.time()-t0:.0f}s)", flush=True)
            (HERE / "transform_pool.json").write_text(json.dumps(pool, indent=2))

    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    print("\nval ranking:", [(r["variant"], r["seed"], r["val_acc"]) for r in ranked[:8]],
          flush=True)
    best = ranked[0]
    result = dict(best)
    result["bytes"] = len(best["program"].encode())
    if best["variant"] != "grad2_T3":
        overhead, k, expr = overhead_and_k(best["variant"])
        import re
        key = np.array([*re.search(r'b"(.*)"', best["program"]).group(1).encode()])
        F_te = extract(best["variant"], xte, k)
        result["test_acc"] = round(search.key_acc("pow", key, F_te, yte), 2)
        for px in (1, 3):
            Xs = np.zeros_like(xte); Xs[:, px:, :] = xte[:, :-px, :]
            result[f"test_shift{px}px"] = round(
                search.key_acc("pow", key, extract(best["variant"], Xs, k), yte), 2)
    else:
        prev = json.loads((HERE / "multiseed3_result.json").read_text())
        result.update({kk: prev[kk] for kk in
                       ("test_acc", "test_shift1px", "test_shift3px")})
    (HERE / "transform_result.json").write_text(json.dumps(result, indent=2))
    print("\nRESULT", json.dumps({kk: vv for kk, vv in result.items() if kk != "program"}),
          flush=True)
    print(result["program"])


if __name__ == "__main__":
    main()
