"""Search: find a byte key whose generated weights classify well.

Pipeline (strict split: fitting/search see train only; validation selects
hyperparameters; test is touched once by the caller):
  1. Train continuous softmax weights on the chosen features (ceiling).
  2. Snap each weight column to the nearest generator codebook vector
     (magnitude-aware, global scale searched on a log grid).
  3. Hill-climb key bytes directly on train accuracy.
  4. Optional simulated annealing to escape local optima.
"""
import numpy as np

from .generators import CHARS, codebook, weights


def train_softmax(F, y, n_classes=10, epochs=400, lr=0.5, wd=1e-4, seed=0):
    mu, sd = F.mean(0), F.std(0) + 1e-9
    X = (F - mu) / sd
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (F.shape[1], n_classes))
    b = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]
    for _ in range(epochs):
        S = X @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X)
        W -= lr * (X.T @ G + wd * W)
        b -= lr * G.sum(0)
    return W, b, mu, sd


def softmax_acc(model, F, y):
    W, b, mu, sd = model
    return (((F - mu) / sd) @ W + b).argmax(1).__eq__(y).mean() * 100


def key_acc(gen, key, F, y, n_classes=10):
    W = weights(gen, key, n_classes)
    return (np.argmin(W @ F[:, :len(key)].T, axis=0) == y).mean() * 100


def snap(gen, W, sd, n_classes=10, mode="magnitude"):
    """Nearest codebook vector per feature.

    mode="magnitude": relative-error snap with global scale search.
    mode="direction": cosine-similarity snap, ignoring magnitudes.
    The two land in different search basins; both are useful seeds.
    """
    code = codebook(gen, n_classes)
    target = (-W / sd[:, None]).T  # (n_classes, nfeat); negate for argmin
    if mode == "direction":
        cn = code / (np.linalg.norm(code, axis=1, keepdims=True) + 1e-30)
        tn = target / (np.linalg.norm(target, axis=0, keepdims=True) + 1e-30)
        return CHARS[np.argmax(cn @ tn, axis=0)].copy()
    best = None
    for beta in np.logspace(-3, 22, 101):
        # Relative error ||code/beta - target||^2, so beta choices are
        # comparable. (Unnormalized error is minimized by beta -> 0, which
        # snaps every feature to the smallest-norm codeword: a bug we hit
        # and measured on 2026-12-29.)
        d = ((code ** 2).sum(1)[:, None] / beta ** 2
             - 2 * (code @ target) / beta
             + (target ** 2).sum(0)[None, :])
        idx = np.argmin(d, axis=0)
        err = d[idx, np.arange(len(idx))].sum()
        if best is None or err < best[0]:
            best = (err, CHARS[idx].copy())
    return best[1]


def hill_climb(gen, key, F, y, n_classes=10, rounds=6, log=None):
    key = np.asarray(key).copy()
    code = codebook(gen, n_classes)
    F = F[:, :len(key)]
    for r in range(rounds):
        W = weights(gen, key, n_classes)
        S = W @ F.T
        cur = (np.argmin(S, axis=0) == y).mean()
        changed = 0
        for j in range(len(key)):
            S0 = S - np.outer(W[:, j], F[:, j])
            best_c, best = int(key[j]), cur
            for s in range(0, len(CHARS), 16):
                cand = S0[None] + code[s:s + 16][:, :, None] * F[:, j][None, None, :]
                a = (np.argmin(cand, axis=1) == y[None]).mean(1)
                i = int(np.argmax(a))
                if a[i] > best + 1e-9:
                    best, best_c = float(a[i]), int(CHARS[s + i])
            if best_c != int(key[j]):
                key[j] = best_c
                changed += 1
                cur = best
                W = weights(gen, key, n_classes)
                S = W @ F.T
        if log:
            log(f"hill round {r + 1}: changed {changed}, train {cur * 100:.2f}%")
        if not changed:
            break
    return key


def anneal(gen, key, F, y, n_classes=10, steps=4000, seed=0, log=None):
    """Simulated annealing on single-byte mutations, train accuracy objective."""
    rng = np.random.default_rng(seed)
    key = np.asarray(key).copy()
    F = F[:, :len(key)]
    cur = key_acc(gen, key, F, y, n_classes)
    best_key, best = key.copy(), cur
    for t in range(steps):
        temp = 0.6 * (1 - t / steps) + 0.01  # in accuracy points
        j = int(rng.integers(len(key)))
        old = int(key[j])
        key[j] = int(CHARS[rng.integers(len(CHARS))])
        a = key_acc(gen, key, F, y, n_classes)
        if a >= cur or rng.random() < np.exp((a - cur) / temp):
            cur = a
            if a > best:
                best, best_key = a, key.copy()
        else:
            key[j] = old
    if log:
        log(f"anneal: best train {best:.2f}%")
    return best_key


def evolve(gen, F, y, n_classes=10, pop_size=128, generations=60,
           seed_key=None, mutation=0.03, seed=0, log=None, seed_pop=None,
           margin_lambda=0.0):
    """Memetic population search over key bytes.

    Fitness is train accuracy on the supplied subset, computed in float32
    with globally scaled codebook/features (argmin is scale-invariant).
    Uniform crossover recombines per-feature key bytes; elitism keeps the
    best; stagnation injects mutated elites and fresh random keys.
    Caller typically hill-climbs the winner on a larger train slice.
    """
    rng = np.random.default_rng(seed)
    code = codebook(gen, n_classes)
    code = (code / (np.abs(code).max() + 1e-30)).astype(np.float32)
    F32 = (F / (F.std() + 1e-9)).astype(np.float32)
    pos = np.zeros(128, dtype=int)
    for i, ch in enumerate(CHARS):
        pos[int(ch)] = i
    k = F.shape[1]
    pop = rng.choice(CHARS, size=(pop_size, k))
    if seed_pop is not None:
        # Seed with given keys (e.g. crossover children of top pool keys)
        # plus mutated copies, filling the rest randomly.
        seeds = [np.asarray(s_) for s_ in seed_pop]
        for i in range(min(pop_size, len(seeds) * 4)):
            child = seeds[i % len(seeds)].copy()
            if i >= len(seeds):
                mask = rng.random(k) < 0.08
                child[mask] = rng.choice(CHARS, size=int(mask.sum()))
            pop[i] = child
    if seed_key is not None:
        pop[0] = seed_key
        for i in range(1, pop_size // 2):
            child = np.asarray(seed_key).copy()
            mask = rng.random(k) < 0.15
            child[mask] = rng.choice(CHARS, size=int(mask.sum()))
            pop[i] = child

    def fitness(pop):
        W = code[pos[pop]].transpose(0, 2, 1)    # (P,C,K) float32
        S = np.matmul(W.reshape(-1, k), F32.T).reshape(len(pop), n_classes, -1)
        acc = (np.argmin(S, axis=1) == y[None, :]).mean(axis=1)
        if margin_lambda <= 0:
            return acc
        # Margin shaping: accuracy plateaus give evolution no gradient.
        # Add mean tanh(normalized margin) so near-misses rank below
        # confident correct keys even at equal accuracy.
        P, C, N = S.shape
        true = np.take_along_axis(S, y[None, None, :].repeat(P, 0), axis=1)[:, 0]
        Sm = S.copy()
        np.put_along_axis(Sm, y[None, None, :].repeat(P, 0), np.inf, axis=1)
        margin = (Sm.min(axis=1) - true) / (S.std(axis=1) + 1e-9)
        return acc + margin_lambda * np.tanh(margin).mean(axis=1)

    fit = fitness(pop)
    best_ever, stagnant = -1.0, 0
    for g in range(generations):
        order = np.argsort(-fit)
        pop, fit = pop[order], fit[order]
        if fit[0] > best_ever + 1e-9:
            best_ever, stagnant = float(fit[0]), 0
        else:
            stagnant += 1
        if log and (g % 25 == 0 or g == generations - 1):
            log(f"evolve gen {g}: best train-subset {fit[0] * 100:.2f}% "
                f"median {np.median(fit) * 100:.2f}%")
        elites = pop[:8]
        children = [elites]
        if stagnant >= 50:
            # Diversity injection: mutated elites + fresh random keys.
            injected = []
            for i in range(pop_size // 2):
                if i % 2 == 0:
                    child = elites[i % len(elites)].copy()
                    mask = rng.random(k) < 0.2
                    child[mask] = rng.choice(CHARS, size=int(mask.sum()))
                else:
                    child = rng.choice(CHARS, size=k)
                injected.append(child)
            children.append(np.array(injected))
            stagnant = 0
            if log:
                log(f"evolve gen {g}: stagnation injection")
        while sum(len(c) for c in children) < pop_size:
            def pick():
                cand = rng.integers(0, pop_size, size=3)
                return pop[cand[np.argmax(fit[cand])]]
            a, b = pick(), pick()
            child = np.where(rng.random(k) < 0.5, a, b)
            mask = rng.random(k) < mutation
            child[mask] = rng.choice(CHARS, size=int(mask.sum()))
            children.append(child[None, :])
        pop = np.vstack(children)[:pop_size]
        fit = fitness(pop)
    best = int(np.argmax(fit))
    return pop[best].copy()
