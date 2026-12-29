"""Round 2 at 154 bytes: all snap-seeded restarts + top-key crossover.

16 restarts varying snap mode (magnitude/direction), softmax training
subset/seed/epochs, mutation, fitness subset. Then crossover breeding:
uniform-crossover children of the top pool keys (round 1 + round 2)
seed an evolution run, plus direct hill-climbs of children.
Selection by val only; test touched once for the winner.
Previous winner (val 91.40) is in the pool.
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


def add(pool, tag, key, d, seconds, polished=False):
    val = round(search.key_acc(GEN, key, d["F_val"][:, :K], d["y_val"]), 2)
    pool.append({"seed": tag, "val_acc": val, "seconds": round(seconds, 1),
                 "program": emit.program(GEN, "grad2", bytes(key.tolist())),
                 "polished": polished})
    (HERE / "multiseed2_pool.json").write_text(json.dumps(pool, indent=2))
    print(f"{tag}: val {val} ({seconds:.0f}s)", flush=True)
    return val


def main():
    d = feature_cache("mnist")
    F_fit, y_fit = d["F_fit"][:, :K], d["y_fit"]
    pool = []
    prev = json.loads((HERE / "multiseed_result.json").read_text())
    pool.append({"seed": "round1-winner", "val_acc": prev["val_acc"],
                 "program": prev["program"], "polished": True})
    print(f"pool: round1 winner val {prev['val_acc']}", flush=True)

    for seed in range(16):
        t0 = time.time()
        rng = np.random.default_rng(2000 + seed)
        # Vary the continuous model whose weights get snapped.
        sub_n = [20000, 12000, 8000, 20000][seed % 4]
        idx = rng.choice(len(F_fit), size=sub_n, replace=False) if sub_n < 20000 \
            else np.arange(20000)
        W, b, mu, sd = search.train_softmax(
            F_fit[idx], y_fit[idx], epochs=[400, 250, 600, 150][seed % 4],
            seed=seed)
        mode = "magnitude" if seed % 2 == 0 else "direction"
        snap_key = search.snap(GEN, W, sd, mode=mode)
        sub = rng.choice(len(F_fit), size=3000, replace=False)
        key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=128,
                            generations=120, seed_key=snap_key,
                            mutation=[0.02, 0.03][seed % 2], seed=100 + seed)
        key = search.hill_climb(GEN, key, F_fit[:10000], y_fit[:10000])
        add(pool, f"r2-seed{seed}-{mode}", key, d, time.time() - t0)

    # Crossover breeding from top pool keys.
    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    parents = [key_of(r["program"]) for r in ranked[:6]]
    print("parents:", [(r["seed"], r["val_acc"]) for r in ranked[:6]], flush=True)
    rng = np.random.default_rng(7)
    children = []
    for i in range(len(parents)):
        for j in range(i + 1, len(parents)):
            for rep in range(2):
                child = np.where(rng.random(K) < 0.5, parents[i], parents[j])
                mask = rng.random(K) < 0.02
                child[mask] = rng.choice(search.CHARS, size=int(mask.sum()))
                children.append(child)
    # Direct hill-climb of the 6 most promising children (by val).
    scored = sorted(children,
                    key=lambda c: -search.key_acc(GEN, c, d["F_val"][:, :K], d["y_val"]))
    for i, child in enumerate(scored[:6]):
        t0 = time.time()
        key = search.hill_climb(GEN, child, F_fit[:10000], y_fit[:10000])
        add(pool, f"cross-hill{i}", key, d, time.time() - t0)
    # Evolution seeded with all children + parents.
    t0 = time.time()
    sub = rng.choice(len(F_fit), size=3000, replace=False)
    key = search.evolve(GEN, F_fit[sub], y_fit[sub], pop_size=160,
                        generations=150, mutation=0.02, seed=42,
                        seed_pop=children + parents)
    key = search.hill_climb(GEN, key, F_fit[:10000], y_fit[:10000])
    add(pool, "cross-evolve", key, d, time.time() - t0)

    # Polish top-3 unpolished by val on full fit set.
    ranked = sorted(pool, key=lambda r: -r["val_acc"])
    print("\nval ranking:", [(r["seed"], r["val_acc"]) for r in ranked[:8]], flush=True)
    done = 0
    for row in ranked:
        if row["polished"] or done >= 3:
            continue
        t0 = time.time()
        key = search.hill_climb(GEN, key_of(row["program"]), F_fit, y_fit, log=print)
        row["val_acc"] = round(search.key_acc(GEN, key, d["F_val"][:, :K], d["y_val"]), 2)
        row["program"] = emit.program(GEN, "grad2", bytes(key.tolist()))
        row["polished"] = True
        row["polish_seconds"] = round(time.time() - t0, 1)
        done += 1
        (HERE / "multiseed2_pool.json").write_text(json.dumps(pool, indent=2))
        print(f"polished {row['seed']}: val {row['val_acc']}", flush=True)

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
    (HERE / "multiseed2_result.json").write_text(json.dumps(result, indent=2))
    print("\nRESULT", json.dumps({k: v for k, v in result.items() if k != "program"}),
          flush=True)
    print(result["program"])


if __name__ == "__main__":
    main()
