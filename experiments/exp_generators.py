"""Compare weight generators: given a 57-byte key, how well can each generator
express a good classifier? Snap-from-continuous + hill-climb, same features.
Generators (key byte b, class c=0..9):
  pow   : b**(11+c) int64 overflow        (Cranmer original)
  sin   : sin(b*(c+1))
  sin2  : sin(b*(c+1)/7)
  mod89 : ((b*(11+c))%89)-44
  mod251: ((b*(37+17*c))%251)-125
  cos   : cos(b*(c+3))
Code-length of generator expression counted separately.
"""
import numpy as np, warnings, gzip
from pathlib import Path
warnings.filterwarnings("ignore")
mn = Path.home() / "workspace/mnist-154-test"
CHARS = np.array([i for i in range(32, 127) if i not in (34, 92)])

def codebook(gen):
    b = CHARS[:, None].astype(np.float64); c = np.arange(10)[None, :]
    if gen == "pow":
        return (CHARS[:, None].astype(np.int64) ** np.arange(11, 21)[None, :]).astype(np.float64)
    if gen == "sin":    return np.sin(b * (c + 1))
    if gen == "sin2":   return np.sin(b * (c + 1) / 7)
    if gen == "sin3":   return np.sin(b * (c + 1) * 0.37)
    if gen == "cos":    return np.cos(b * (c + 3))
    if gen == "mod89":  return ((b * (11 + c)) % 89) - 44
    if gen == "mod251": return ((b * (37 + 17 * c)) % 251) - 125
    if gen == "mod97":  return ((b * (29 + 13 * c)) % 97) - 48
    raise ValueError(gen)

EXPR = {  # generator expression as it would appear in emitted program, KEY placeholder
    "pow":   '[*b"KEY"]**c_[11:21]',
    "sin":   'sin([*b"KEY"]*c_[1:11])',
    "sin2":  'sin([*b"KEY"]*c_[1:11]/7)',
    "sin3":  'sin([*b"KEY"]*c_[1:11]*.37)',
    "cos":   'cos([*b"KEY"]*c_[3:13])',
    "mod89": '([*b"KEY"]*c_[11:21]%89-44)',
    "mod251":'([*b"KEY"]*(37+17*c_[:10])%251-125)',
    "mod97": '([*b"KEY"]*(29+13*c_[:10])%97-48)',
}

def train_softmax(F, y, epochs=400):
    mu, sd = F.mean(0), F.std(0) + 1e-9; X = (F - mu) / sd
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.01, (F.shape[1], 10)); b = np.zeros(10); Y = np.eye(10)[y]
    for _ in range(epochs):
        S = X @ W + b; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X); W -= 0.5 * (X.T @ G + 1e-4 * W); b -= 0.5 * G.sum(0)
    return W, b, mu, sd

def snap(gen, W, sd):
    CODE = codebook(gen)
    target = (-W / sd[:, None]).T                       # (10,nfeat)
    # magnitude-aware: choose global scale beta minimizing snap error over grid,
    # per feature pick char minimizing ||CODE[c] - beta*target_j||
    best = None
    for beta in np.logspace(-3, 22, 51):
        # dist2[c,j] = |CODE[c]|^2 -2beta CODE[c].target_j + beta^2|target_j|^2
        d = (CODE**2).sum(1)[:, None] - 2 * beta * (CODE @ target) + beta**2 * (target**2).sum(0)[None, :]
        idx = np.argmin(d, axis=0)
        err = d[idx, np.arange(len(idx))].sum()
        if best is None or err < best[0]:
            best = (err, CHARS[idx])
    return best[1]

def weights(gen, key):
    CODE = codebook(gen)
    pos = {int(ch): i for i, ch in enumerate(CHARS)}
    return CODE[[pos[int(k)] for k in key]].T            # (10,nfeat)

def acc(gen, key, F, y):
    return (np.argmin(weights(gen, key) @ F[:, :len(key)].T, axis=0) == y).mean() * 100

def hill(gen, key, F, y, rounds=4):
    key = key.copy(); CODE = codebook(gen); F = F[:, :len(key)]
    for r in range(rounds):
        W = weights(gen, key); S = W @ F.T
        cur = (np.argmin(S, axis=0) == y).mean(); changed = 0
        for j in range(len(key)):
            S0 = S - np.outer(W[:, j], F[:, j]); best_c, best = key[j], cur
            for s in range(0, len(CHARS), 16):
                cand = S0[None] + CODE[s:s+16][:, :, None] * F[:, j][None, None, :]
                a = (np.argmin(cand, axis=1) == y[None]).mean(1); i = int(np.argmax(a))
                if a[i] > best + 1e-9: best, best_c = float(a[i]), int(CHARS[s + i])
            if best_c != key[j]:
                key[j] = best_c; changed += 1; cur = best
                W = weights(gen, key); S = W @ F.T
        if not changed: break
    return key

def run(name, Ftr, ytr, Fte, yte):
    print(f"\n=== {name} ===")
    W, b, mu, sd = train_softmax(Ftr, ytr)
    print(f"  ceiling {(((Fte-mu)/sd)@W+b).argmax(1).__eq__(yte).mean()*100:.2f}%")
    for gen in EXPR:
        key = snap(gen, W, sd)
        a0 = acc(gen, key, Fte, yte)
        key2 = hill(gen, key, Ftr[:10000], ytr[:10000])
        print(f"  {gen:7s} expr={len(EXPR[gen])-3:2d}B  snap test {a0:5.2f}%  "
              f"hill train10k {acc(gen,key2,Ftr[:10000],ytr[:10000]):5.2f}%  test {acc(gen,key2,Fte,yte):5.2f}%")

z = np.load(mn / "mnist.npz"); c = np.load(mn / "feats_cache.npz")
run("MNIST 57f", c["Ftr"], z["y_train"][:20000], c["Fte"], z["y_test"])
fc = np.load(mn / "fashion_feats.npz")
def labels(p):
    raw = gzip.open(p, "rb").read(); return np.frombuffer(raw[8:], dtype=np.uint8).copy()
run("Fashion 57f", fc["Ftr"], labels(mn/"fashion-train-labels-idx1-ubyte.gz")[:20000],
    fc["Fte"], labels(mn/"fashion-t10k-labels-idx1-ubyte.gz"))
