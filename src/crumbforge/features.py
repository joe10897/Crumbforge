"""Feature transforms: short expressions turning an image X into a vector.

Each transform has (a) a vectorized-ish extractor for search-time feature
caching and (b) the exact expression used in the emitted program, so byte
counts are honest.
"""
import numpy as np


def _grad2_irfft(Xs, a=3):
    """Cranmer transform: irfftn(X * grad(grad(X))) sliced. Per-image loop."""
    d = np.gradient
    out = []
    for X in Xs:
        out.append(np.fft.irfftn(X * d(d(X))).T[:, :a].ravel())
    return np.array(out)


def _fft_mag(Xs, a=8):
    F = np.abs(np.fft.rfft2(Xs.astype(float)))
    return np.log1p(F[:, :a, :a]).reshape(len(Xs), -1)


def _pool(Xs, a=7):
    """a x a average pooling of a 28x28 image (a must divide 28)."""
    n, h, w = Xs.shape
    s = h // a
    return Xs.astype(float).reshape(n, a, s, a, s).mean(axis=(2, 4)).reshape(n, -1)


TRANSFORMS = {
    # name: (extractor, emitted expression template, max features)
    "grad2": (_grad2_irfft, "fft.irfftn(X*d(d(X))).T[:,:3].flat[:{k}]", 3 * 28 * 15),
    "fftmag": (_fft_mag, "log1p(abs(fft.rfft2(X))[:8,:8]).flat[:{k}]", 64),
    "pool7": (lambda Xs: _pool(Xs, 7), "X.reshape(7,4,7,4).mean((1,3)).flat[:{k}]", 49),
    "pool4": (lambda Xs: _pool(Xs, 4), "X.reshape(4,7,4,7).mean((1,3)).flat[:{k}]", 16),
}


def extract(name: str, Xs, k: int | None = None) -> np.ndarray:
    fn, _, maxk = TRANSFORMS[name]
    F = fn(Xs)
    return F[:, :k] if k is not None else F


def expr(name: str, k: int) -> str:
    return TRANSFORMS[name][1].format(k=k)
