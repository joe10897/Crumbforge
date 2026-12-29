"""Feature-transform candidates at a fixed 154-byte program budget.

Each candidate is an expression EXPR(X) usable in:
  from numpy import*
  d=gradient
  p=argmin([*b"KEY"]**c_[11:21]@EXPR)
Key length k = 154 - overhead, so every candidate spends the same bytes.
Screening: continuous ceiling (val) + snap val. Searchability is tested
separately for the top candidates; ceiling alone does not predict it.
"""
import json
from pathlib import Path

import numpy as np
from numpy import fft, gradient as d

from crumbforge import datasets, search

HERE = Path(__file__).parent
BUDGET = 154


def _g2(X):
    return X * d(d(X))


CANDIDATES = {
    # name: (expression template with {k}, function X -> flat features)
    "grad2_T3": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[:{k}]",
                 lambda X: fft.irfftn(_g2(X)).T[:, :3].flat),
    "grad2_T2": ("fft.irfftn(X*d(d(X))).T[:,:2].flat[:{k}]",
                 lambda X: fft.irfftn(_g2(X)).T[:, :2].flat),
    "grad2_T4": ("fft.irfftn(X*d(d(X))).T[:,:4].flat[:{k}]",
                 lambda X: fft.irfftn(_g2(X)).T[:, :4].flat),
    "grad2_T6": ("fft.irfftn(X*d(d(X))).T[:,:6].flat[:{k}]",
                 lambda X: fft.irfftn(_g2(X)).T[:, :6].flat),
    "grad2_noT": ("fft.irfftn(X*d(d(X))).flat[:{k}]",
                  lambda X: fft.irfftn(_g2(X)).flat),
    "grad2_rows3": ("fft.irfftn(X*d(d(X)))[:3].flat[:{k}]",
                    lambda X: fft.irfftn(_g2(X))[:3].flat),
    "grad2_noX": ("fft.irfftn(d(d(X))).T[:,:3].flat[:{k}]",
                  lambda X: fft.irfftn(d(d(X))).T[:, :3].flat),
    "x2grad2_T3": ("fft.irfftn(X*X*d(d(X))).T[:,:3].flat[:{k}]",
                   lambda X: fft.irfftn(X * X * d(d(X))).T[:, :3].flat),
    "rfftmag_T3": ("abs(fft.rfftn(X*d(d(X)))).T[:,:3].flat[:{k}]",
                   lambda X: np.abs(fft.rfftn(_g2(X))).T[:, :3].flat),
    "rfftmag_noT": ("abs(fft.rfftn(X)).flat[:{k}]",
                    lambda X: np.abs(fft.rfftn(X)).flat),
    "irfft_X_T3": ("fft.irfftn(X).T[:,:3].flat[:{k}]",
                   lambda X: fft.irfftn(X).T[:, :3].flat),
    "grad2_offset20": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[20:{k20}]",
                       lambda X: fft.irfftn(_g2(X)).T[:, :3].flat[20:]),
    "pool7": ("X.reshape(7,4,7,4).mean((1,3)).flat[:{k}]",
              lambda X: X.reshape(7, 4, 7, 4).mean((1, 3)).flat),
    "grad2_T3_sq": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[:{k}]**2",
                    lambda X: np.asarray(fft.irfftn(_g2(X)).T[:, :3].flat) ** 2),
}


def overhead_and_k(name):
    tmpl, _ = CANDIDATES[name]
    for k in range(30, 90):
        expr = tmpl.format(k=k, k20=k + 20)
        prog = f'from numpy import*\nd=gradient\np=argmin([*b"{"A" * k}"]**c_[11:21]@{expr})'
        if len(prog.encode()) == BUDGET:
            return len(prog.encode()) - k, k, expr
    raise ValueError(name)


def extract(name, Xs, k):
    _, fn = CANDIDATES[name]
    return np.array([fn(X)[:k] for X in Xs], dtype=float)


def main():
    xtr, ytr, xte, yte = datasets.load("mnist")
    rows = []
    for name in CANDIDATES:
        overhead, k, expr = overhead_and_k(name)
        cache = HERE / f"cache_transform_{name}.npz"
        if cache.exists():
            z = np.load(cache); F_fit, F_val = z["F_fit"], z["F_val"]
        else:
            F_fit = extract(name, xtr[:20000], k)
            F_val = extract(name, xtr[20000:30000], k)
        if not np.isfinite(F_fit).all():
            print(name, "non-finite features, skipped", flush=True)
            continue
        model = search.train_softmax(F_fit, ytr[:20000])
        ceiling = round(search.softmax_acc(model, F_val, ytr[20000:30000]), 2)
        W, b, mu, sd = model
        snap_vals = {}
        for mode in ("magnitude", "direction"):
            key = search.snap("pow", W, sd, mode=mode)
            snap_vals[mode] = round(search.key_acc("pow", key, F_val, ytr[20000:30000]), 2)
        row = {"name": name, "expr": expr, "k": k, "overhead": overhead,
               "ceiling_val": ceiling, "snap_val": snap_vals,
               "feat_std_median": round(float(np.median(F_fit.std(0))), 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        np.savez_compressed(HERE / f"cache_transform_{name}.npz",
                            F_fit=F_fit, F_val=F_val)
    rows.sort(key=lambda r: -r["ceiling_val"])
    (HERE / "transform_screen.json").write_text(json.dumps(rows, indent=2))
    print("\nranking by ceiling:")
    for r in rows:
        print(r["name"], "k", r["k"], "ceiling", r["ceiling_val"], "snap", r["snap_val"])


if __name__ == "__main__":
    main()
