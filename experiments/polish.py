"""Polish Pareto-sweep keys with hill-climbing on the full fit set (20k).

The sweep hill-climbed on fit[:10000] for speed; the earlier benchmark
showed fit[:20000] polish is worth ~1-2 points. This makes the frontier
best-known under one protocol instead of mixing protocols.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from crumbforge import emit, search
from pareto import feature_cache

HERE = Path(__file__).parent


def main():
    rows = json.loads((HERE / "pareto_results.json").read_text())
    out_rows = []
    for row in rows:
        print(f"\n=== polish {row['dataset']} {row['generator']} k={row['features']} ===",
              flush=True)
        t0 = time.time()
        d = feature_cache(row["dataset"])
        k = row["features"]
        key = np.array([*re.search(r'b"(.*)"', row["program"]).group(1).encode()])
        key = search.hill_climb(row["generator"], key,
                                d["F_fit"][:, :k], d["y_fit"], log=print)
        src = emit.program(row["generator"], "grad2", bytes(key.tolist()))
        new = dict(row)
        new.update({
            "bytes": emit.byte_count(src),
            "val_acc": round(search.key_acc(row["generator"], key, d["F_val"][:, :k], d["y_val"]), 2),
            "test_acc": round(search.key_acc(row["generator"], key, d["F_te"][:, :k], d["y_te"]), 2),
            "test_shift1px": round(search.key_acc(row["generator"], key, d["F_s1"][:, :k], d["y_te"]), 2),
            "test_shift3px": round(search.key_acc(row["generator"], key, d["F_s3"][:, :k], d["y_te"]), 2),
            "polish_seconds": round(time.time() - t0, 1),
            "program": src,
        })
        out_rows.append(new)
        (HERE / "pareto_polished.json").write_text(json.dumps(out_rows, indent=2))
        print(json.dumps({kk: vv for kk, vv in new.items() if kk != "program"}), flush=True)
    print("\nwrote pareto_polished.json")


if __name__ == "__main__":
    main()
