"""Round 3: repeated crossover-evolution, keep pre/post-polish candidates.

Round 2 found cross-evolve produced val 91.44 but 20k polish dropped it
to 91.28 and overwrote the better version. Here both versions stay in
the pool and val selects. 6 cross-evolve runs, varied seed/mutation/
children. Test touched once for the winner.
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
    pool2 = json.loads((HERE / "multiseed2_pool.json").read_text())
    pool = [{"seed": r["seed"], "val_acc": r["val_acc"], "program": r["program"],
             "polished": r.get("polished", False)} for r in pool2]
    # Restore the pre-polish cross-evolve candidate is impossible (overwritten);
    # note it in the log instead of inventing it.
    print("note: round2 cross-evolve pre-polish val 91.44 was overwritten; "
          "regenerating via new runs", flush=True)
    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    parents = [key_of(r["program"]) for r in ranked[:6]]
    print("parents:", [(r["seed"], r["val_acc"]) for r in ranked[:6]], flush=True)

    for run in range(6):
        t0 = time.time()
        rng = np.random.default_rng(300 + run)
        children = []
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                for rep in range(2):
                    child = np.where(rng.random(K) < 0.5, parents[i], parents[j])
                    mask = rng.random(K) < [0.0, 0.02, 0.05][run % 3]
                    child[mask] = rng.choice(search.CHARS, size=int(mask.sum()))
                    children.append(child)
        sub = rng.choice(len(F_fit), size=3000, replace=False)
        key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=160,
                            generations=150, mutation=[0.015, 0.02, 0.03][run % 3],
                            seed=500 + run, seed_pop=children + parents)
        key = search.hill_climb(GEN, key, F_fit[:10000], y_fit[:10000])
        val = round(search.key_acc(GEN, key, d["F_val"][:, :K], d["y_val"]), 2)
        pool.append({"seed": f"cross-evolve-r{run}", "val_acc": val,
                     "program": emit.program(GEN, "grad2", bytes(key.tolist())),
                     "polished": False})
        print(f"cross-evolve-r{run}: val {val} ({time.time() - t0:.0f}s)", flush=True)
        (HERE / "multiseed3_pool.json").write_text(json.dumps(pool, indent=2))

    # Polish top-3 unpolished, keeping BOTH versions in the pool.
    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    print("\nval ranking:", [(r["seed"], r["val_acc"]) for r in ranked[:8]], flush=True)
    done = 0
    for row in list(ranked):
        if row["polished"] or done >= 3:
            continue
        key = search.hill_climb(GEN, key_of(row["program"]), F_fit, y_fit, log=print)
        val = round(search.key_acc(GEN, key, d["F_val"][:, :K], d["y_val"]), 2)
        pool.append({"seed": row["seed"] + "-polished", "val_acc": val,
                     "program": emit.program(GEN, "grad2", bytes(key.tolist())),
                     "polished": True})
        done += 1
        print(f"polished {row['seed']}: val {row['val_acc']} -> {val} (both kept)",
              flush=True)
        (HERE / "multiseed3_pool.json").write_text(json.dumps(pool, indent=2))

    best = max(pool, key=lambda r: r["val_acc"])
    key = key_of(best["program"])
    result = {
        "selected": best["seed"], "bytes": emit.byte_count(best["program"]),
        "val_acc": best["val_acc"],
        "test_acc": round(search.key_acc(GEN, key, d["F_te"][:, :K], d["y_te"]), 2),
        "test_shift1px": round(search.key_acc(GEN, key, d["F_s1"][:, :K], d["y_te"]), 2),
        "test_shift3px": round(search.key_acc(GEN, key, d["F_s3"][:, :K], d["y_te"]), 2),
        "pool_val": sorted([r["val_acc"] for r in pool], reverse=True),
        "program": best["program"],
    }
    (HERE / "multiseed3_result.json").write_text(json.dumps(result, indent=2))
    print("\nRESULT", json.dumps({k: v for k, v in result.items() if k != "program"}),
          flush=True)
    print(result["program"])


if __name__ == "__main__":
    main()
