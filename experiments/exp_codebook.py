"""Core feasibility: can we *search* a key from scratch (no seeding with the
published key) by (1) training continuous weights, (2) snapping each weight
column to the nearest power-overflow codebook direction, (3) hill-climbing?
Strict split: train 20k for fitting/search, test only reported at the end.
"""
import numpy as np, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
mn = Path.home() / "workspace/mnist-154-test"

CHARS = np.array([i for i in range(32, 127) if i not in (34, 92)])
# codebook: char -> 10-dim weight vector (powers 11..20, int64 overflow)
CODE = (CHARS[:, None].astype(np.int64) ** np.arange(11, 21)[None, :]).astype(np.float64)
CODE_N = CODE / (np.linalg.norm(CODE, axis=1, keepdims=True) + 1e-30)

def key_weights(key):
    return (np.asarray(key).astype(np.int64) ** np.c_[11:21]).astype(np.float64)

def key_acc(key, F, y):
    return (np.argmin(key_weights(key) @ F[:, :len(key)].T, axis=0) == y).mean() * 100

def train_softmax(F, y, epochs=400, lr=0.5, wd=1e-4, seed=0):
    mu, sd = F.mean(0), F.std(0) + 1e-9
    X = (F - mu) / sd
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (F.shape[1], 10)); b = np.zeros(10)
    Y = np.eye(10)[y]
    for _ in range(epochs):
        S = X @ W + b; S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X)
        W -= lr * (X.T @ G + wd * W); b -= lr * G.sum(0)
    return W, b, mu, sd  # W: (nfeat,10), score = ((F-mu)/sd)@W + b, argmax

def snap_to_key(W, sd):
    """Program computes argmin_c sum_j CODE[key_j, c] * F_j (raw F, no standardization).
    Target: -W[j,c]/sd[j]  (negate for argmin, un-standardize).
    For each feature j pick char whose codebook direction best matches target column."""
    target = (-W / sd[:, None]).T          # (10, nfeat)
    tn = target / (np.linalg.norm(target, axis=0, keepdims=True) + 1e-30)
    sim = CODE_N @ tn                       # (nchar, nfeat)
    return CHARS[np.argmax(sim, axis=0)]

def hill_climb(key, F, y, rounds=3):
    key = key.copy(); n = len(key); F = F[:, :n]
    POW = CODE                              # (nchar,10)
    for r in range(rounds):
        W = key_weights(key); S = W @ F.T
        cur = (np.argmin(S, axis=0) == y).mean(); changed = 0
        for j in range(n):
            S0 = S - np.outer(W[:, j], F[:, j])
            best_c, best = key[j], cur
            for s in range(0, len(CHARS), 16):
                cand = S0[None] + POW[s:s+16][:, :, None] * F[:, j][None, None, :]
                acc = (np.argmin(cand, axis=1) == y[None]).mean(1)
                i = int(np.argmax(acc))
                if acc[i] > best + 1e-9:
                    best, best_c = float(acc[i]), int(CHARS[s + i])
            if best_c != key[j]:
                key[j] = best_c; changed += 1; cur = best
                W = key_weights(key); S = W @ F.T
        print(f"    hill round {r+1}: changed {changed}, train {cur*100:.2f}%")
        if not changed:
            break
    return key

def run(name, Ftr, ytr, Fte, yte):
    print(f"\n=== {name} ===")
    W, b, mu, sd = train_softmax(Ftr, ytr)
    cont = (((Fte - mu) / sd) @ W + b).argmax(1)
    print(f"  continuous softmax ceiling: test {(cont==yte).mean()*100:.2f}%")
    key = snap_to_key(W, sd)
    print(f"  snapped key (no search): train {key_acc(key,Ftr,ytr):.2f}%  test {key_acc(key,Fte,yte):.2f}%")
    print(f"  key={bytes(key.tolist())!r}")
    key2 = hill_climb(key, Ftr[:10000], ytr[:10000])
    print(f"  after hill-climb: train10k {key_acc(key2,Ftr[:10000],ytr[:10000]):.2f}%  "
          f"train20k {key_acc(key2,Ftr,ytr):.2f}%  test {key_acc(key2,Fte,yte):.2f}%")
    print(f"  key={bytes(key2.tolist())!r}")
    return key2

z = np.load(mn / "mnist.npz"); c = np.load(mn / "feats_cache.npz")
run("MNIST 57f from scratch", c["Ftr"], z["y_train"][:20000], c["Fte"], z["y_test"])

fc = np.load(mn / "fashion_feats.npz")
import gzip
def load_labels(p):
    raw = gzip.open(p, "rb").read(); return np.frombuffer(raw[8:], dtype=np.uint8).copy()
fytr = load_labels(mn / "fashion-train-labels-idx1-ubyte.gz")[:20000]
fyte = load_labels(mn / "fashion-t10k-labels-idx1-ubyte.gz")
run("Fashion-MNIST 57f from scratch", fc["Ftr"], fytr, fc["Fte"], fyte)
