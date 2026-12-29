"""Multi-seed restarts at 154 bytes (MNIST, pow, 57 grad2 features).

12 restarts varying seed, mutation rate, fitness subset, and snap seeding.
Selection is by validation accuracy only; test is touched once, for the
final selected program. Top-3 by val get a 20k hill-climb polish first.
The previous best-known 154B program (benchmark, val 89.45) is included
in the selection pool so the result can only improve on it.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from crumbforge import emit, search
from pareto import feature_cache

HERE = Path(__file__).parent
GEN, K = "pow", 57


def key_of(program):
    return np.array([*re.search(r'b"(.*)"', program).group(1).encode()])


def main():
    d = feature_cache("mnist")
    F_fit, y_fit = d["F_fit"][:, :K], d["y_fit"]
    F_val, y_val = d["F_val"][:, :K], d["y_val"]
    model = search.train_softmax(F_fit, y_fit)
    W, b, mu, sd = model
    snap_key = search.snap(GEN, W, sd)

    pool = []
    bench = json.loads((HERE / "benchmark_results.json").read_text())
    prev = [r for r in bench if r["dataset"] == "mnist" and r["generator"] == GEN
            and r["features"] == K][0]
    pool.append({"seed": "benchmark", "val_acc": prev["val_acc"],
                 "program": prev["program"], "polished": True})
    print(f"pool: previous best val {prev['val_acc']}", flush=True)

    for seed in range(12):
        t0 = time.time()
        rng = np.random.default_rng(1000 + seed)
        sub = rng.choice(len(F_fit), size=3000, replace=False)
        mutation = [0.02, 0.03, 0.05][seed % 3]
        seed_key = snap_key if seed % 2 == 0 else None
        key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=128,
                            generations=120, seed_key=seed_key,
                            mutation=mutation, seed=seed)
        key = search.hill_climb(GEN, key, F_fit[:10000], y_fit[:10000])
        val = round(search.key_acc(GEN, key, F_val, y_val), 2)
        src = emit.program(GEN, "grad2", bytes(key.tolist()))
        pool.append({"seed": seed, "mutation": mutation,
                     "snap_seeded": seed_key is not None, "val_acc": val,
                     "seconds": round(time.time() - t0, 1), "program": src,
                     "polished": False})
        (HERE / "multiseed_pool.json").write_text(json.dumps(pool, indent=2))
        print(f"seed {seed} mut {mutation} snap={seed_key is not None} "
              f"val {val} ({time.time() - t0:.0f}s)", flush=True)

    # Polish top-3 unpolished by val on the full fit set.
    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    print("\nval ranking:", [(r["seed"], r["val_acc"]) for r in ranked], flush=True)
    polished_count = 0
    for row in ranked:
        if row["polished"] or polished_count >= 3:
            continue
        t0 = time.time()
        key = search.hill_climb(GEN, key_of(row["program"]), F_fit, y_fit, log=print)
        row["val_acc"] = round(search.key_acc(GEN, key, F_val, y_val), 2)
        row["program"] = emit.program(GEN, "grad2", bytes(key.tolist()))
        row["polished"] = True
        row["polish_seconds"] = round(time.time() - t0, 1)
        polished_count += 1
        (HERE / "multiseed_pool.json").write_text(json.dumps(pool, indent=2))
        print(f"polished seed {row['seed']}: val {row['val_acc']}", flush=True)

    best = max(pool, key=lambda r: r["val_acc"])
    key = key_of(best["program"])
    result = {
        "selected_seed": best["seed"], "bytes": emit.byte_count(best["program"]),
        "val_acc": best["val_acc"],
        "test_acc": round(search.key_acc(GEN, key, d["F_te"][:, :K], d["y_te"]), 2),
        "test_shift1px": round(search.key_acc(GEN, key, d["F_s1"][:, :K], d["y_te"]), 2),
        "test_shift3px": round(search.key_acc(GEN, key, d["F_s3"][:, :K], d["y_te"]), 2),
        "pool_val": sorted([r["val_acc"] for r in pool], reverse=True),
        "program": best["program"],
    }
    (HERE / "multiseed_result.json").write_text(json.dumps(result, indent=2))
    print("\nRESULT", json.dumps({k: v for k, v in result.items() if k != "program"}),
          flush=True)
    print(result["program"])


if __name__ == "__main__":
    main()
