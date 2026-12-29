"""Dataset loading with a local cache. MNIST / Fashion-MNIST (28x28, 10 classes)."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "crumbforge"

_URLS = {
    "mnist": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
}
_FASHION = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/{}"
_KMNIST = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/{}"


def _download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "crumbforge/0.1"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def load(name: str):
    """Return (x_train, y_train, x_test, y_test), images uint8 (N,28,28)."""
    if name == "mnist":
        p = CACHE / "mnist.npz"
        if not p.exists():
            _download(_URLS["mnist"], p)
        z = np.load(p)
        return z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    if name in ("fashion", "kmnist"):
        base = _FASHION if name == "fashion" else _KMNIST
        def idx(fname):
            p = CACHE / f"{name}-{fname}"
            if not p.exists():
                _download(base.format(fname), p)
            raw = gzip.open(p, "rb").read()
            if "images" in fname:
                n = int.from_bytes(raw[4:8], "big")
                return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, 28, 28).copy()
            return np.frombuffer(raw[8:], dtype=np.uint8).copy()
        return (idx("train-images-idx3-ubyte.gz"), idx("train-labels-idx1-ubyte.gz"),
                idx("t10k-images-idx3-ubyte.gz"), idx("t10k-labels-idx1-ubyte.gz"))
    raise ValueError(f"unknown dataset: {name} (have: mnist, fashion, kmnist)")
