"""crumbforge CLI: forge a tiny classifier program for a dataset."""
import argparse
import json
import time

import numpy as np

from . import datasets, emit, features, search
from .generators import GENERATORS


def _shift(Xs, k):
    out = np.zeros_like(Xs)
    if k > 0:
        out[:, k:, :] = Xs[:, :-k, :]
    elif k < 0:
        out[:, :k, :] = Xs[:, -k:, :]
    else:
        out[:] = Xs
    return out


def forge(args):
    t0 = time.time()
    xtr, ytr, xte, yte = datasets.load(args.dataset)
    # Strict split: fit on train[:n], validate on the next slice of train,
    # touch the official test set once at the end.
    x_fit, y_fit = xtr[:args.train_size], ytr[:args.train_size]
    x_val, y_val = xtr[args.train_size:args.train_size + args.val_size], \
        ytr[args.train_size:args.train_size + args.val_size]

    print(f"extracting {args.transform} features (k={args.features})...")
    F_fit = features.extract(args.transform, x_fit, args.features)
    F_val = features.extract(args.transform, x_val, args.features)
    F_te = features.extract(args.transform, xte, args.features)

    model = search.train_softmax(F_fit, y_fit, epochs=args.epochs)
    print(f"continuous ceiling: val {search.softmax_acc(model, F_val, y_val):.2f}%")

    W, b, mu, sd = model
    key = search.snap(args.generator, W, sd)
    print(f"snapped key: val {search.key_acc(args.generator, key, F_val, y_val):.2f}%")

    if args.evolve:
        key = search.evolve(args.generator, F_fit[:5000], y_fit[:5000],
                            generations=args.evolve, seed_key=key, log=print)
        print(f"evolved key: val {search.key_acc(args.generator, key, F_val, y_val):.2f}%")
    key = search.hill_climb(args.generator, key, F_fit, y_fit, log=print)
    if args.anneal:
        key = search.anneal(args.generator, key, F_fit, y_fit,
                             steps=args.anneal, log=print)
        key = search.hill_climb(args.generator, key, F_fit, y_fit, log=print)

    src = emit.program(args.generator, args.transform, bytes(key.tolist()))
    result = {
        "dataset": args.dataset, "generator": args.generator,
        "transform": args.transform, "features": args.features,
        "bytes": emit.byte_count(src),
        "fit_acc": round(search.key_acc(args.generator, key, F_fit, y_fit), 2),
        "val_acc": round(search.key_acc(args.generator, key, F_val, y_val), 2),
        "test_acc": round(search.key_acc(args.generator, key, F_te, yte), 2),
        "seconds": round(time.time() - t0, 1),
        "program": src,
    }
    if args.robustness:
        for k in (1, 3):
            F_s = features.extract(args.transform, _shift(xte, k), args.features)
            result[f"test_shift{k}px"] = round(
                search.key_acc(args.generator, key, F_s, yte), 2)
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            f.write(src)
        print(f"wrote {args.out} ({result['bytes']} bytes, no trailing newline)")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crumbforge",
                                 description="Search for ultra-compact classifier programs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forge", help="forge a tiny classifier for a dataset")
    f.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    f.add_argument("--generator", default="pow", choices=list(GENERATORS))
    f.add_argument("--transform", default="grad2", choices=list(features.TRANSFORMS))
    f.add_argument("--features", type=int, default=57)
    f.add_argument("--train-size", type=int, default=20000)
    f.add_argument("--val-size", type=int, default=10000)
    f.add_argument("--epochs", type=int, default=400)
    f.add_argument("--anneal", type=int, default=0, help="annealing steps (0=off)")
    f.add_argument("--evolve", type=int, default=0, help="evolution generations (0=off)")
    f.add_argument("--robustness", action="store_true")
    f.add_argument("--out", default=None)
    f.set_defaults(fn=forge)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
