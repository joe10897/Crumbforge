"""Differentiable key search for the sin generator.

The power-overflow generator is not differentiable, so its key can only be
found by discrete search. sin(theta_j * (c+1)) is differentiable in theta,
so we can train the key bytes as continuous variables with gradient descent,
penalize distance to printable integers, then round and hill-climb.

This is the methodological difference from one-off code golf: the search is
a reusable optimizer, not a lucky string.
"""
import numpy as np

from .generators import CHARS


def train_sin_key(F, y, n_classes=10, epochs=600, lr=0.05,
                  int_penalty=0.02, seed=0, log=None):
    """Return rounded key bytes (np.array of ints in CHARS range)."""
    rng = np.random.default_rng(seed)
    k = F.shape[1]
    theta = rng.uniform(40, 110, size=k)
    # Global feature scale only changes softmax temperature, not argmin.
    Fs = F / (F.std() + 1e-9)
    Y = np.eye(n_classes)[y]
    mult = np.arange(1, n_classes + 1, dtype=float)  # (C,)
    m = np.zeros(k); v = np.zeros(k)  # Adam state
    for epoch in range(epochs):
        # W[c,j] = sin(theta_j * (c+1)); logits = -F @ W.T  (argmin -> argmax)
        W = np.sin(np.outer(mult, theta))              # (C,K)
        S = -(Fs @ W.T)                                # (N,C)
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Fs)                          # dL/dS (N,C)
        # dL/dW[c,j] = -sum_n G[n,c] * Fs[n,j]
        dW = -(G.T @ Fs)                               # (C,K)
        dtheta = (dW * np.cos(np.outer(mult, theta)) * mult[:, None]).sum(0)
        # Penalty: distance to nearest integer + stay in printable range.
        frac = theta - np.round(theta)
        dtheta += int_penalty * 2 * frac
        lo, hi = 33.0, 125.0
        dtheta += 0.1 * (np.minimum(theta - lo, 0) + np.maximum(theta - hi, 0))
        # Adam
        m = 0.9 * m + 0.1 * dtheta
        v = 0.999 * v + 0.001 * dtheta ** 2
        mh = m / (1 - 0.9 ** (epoch + 1))
        vh = v / (1 - 0.999 ** (epoch + 1))
        theta -= lr * mh / (np.sqrt(vh) + 1e-8)
        if log and (epoch % 100 == 0 or epoch == epochs - 1):
            acc = (S.argmax(1) == y).mean() * 100
            log(f"sin-key epoch {epoch}: train {acc:.2f}%")
    key = np.clip(np.round(theta), 32, 126).astype(int)
    # Map forbidden bytes (quote, backslash) to nearest allowed.
    allowed = set(int(c) for c in CHARS)
    key = np.array([k_ if k_ in allowed else k_ + 1 for k_ in key])
    return key
