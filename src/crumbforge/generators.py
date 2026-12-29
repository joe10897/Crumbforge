"""Weight generators: a short byte key expands into a full weight matrix.

Each generator maps (key byte b, class c) -> weight. The emitted program
contains only the key string and the generator expression, so the generator
expression length counts toward the byte budget.
"""
import numpy as np

# Printable ASCII excluding quote and backslash (safe inside b"...").
CHARS = np.array([i for i in range(32, 127) if i not in (34, 92)])


def codebook(gen: str, n_classes: int = 10) -> np.ndarray:
    """Return array (len(CHARS), n_classes): weight vector for every key byte."""
    b = CHARS[:, None].astype(np.float64)
    c = np.arange(n_classes)[None, :]
    if gen == "pow":  # Cranmer original: int64 overflow powers
        return (CHARS[:, None].astype(np.int64)
                ** np.arange(11, 11 + n_classes)[None, :]).astype(np.float64)
    if gen == "sin":
        return np.sin(b * (c + 1))
    if gen == "sin2":
        return np.sin(b * (c + 1) / 7)
    if gen == "sin3":
        return np.sin(b * (c + 1) * 0.37)
    if gen == "cos":
        return np.cos(b * (c + 3))
    if gen == "mod89":
        return ((b * (11 + c)) % 89) - 44
    if gen == "mod97":
        return ((b * (29 + 13 * c)) % 97) - 48
    if gen == "mod251":
        return ((b * (37 + 17 * c)) % 251) - 125
    raise ValueError(f"unknown generator: {gen}")


# Generator expression templates for emitted programs. {key} is the key string,
# {nc} the class count expression end (11+nc for pow-style ranges).
EXPR = {
    "pow": '[*b"{key}"]**c_[11:{end}]',
    "sin": 'sin([*b"{key}"]*c_[1:{end1}])',
    "sin2": 'sin([*b"{key}"]*c_[1:{end1}]/7)',
    "sin3": 'sin([*b"{key}"]*c_[1:{end1}]*.37)',
    "cos": 'cos([*b"{key}"]*c_[3:{end3}])',
    "mod89": '([*b"{key}"]*c_[11:{end}]%89-44)',
    "mod97": '([*b"{key}"]*(29+13*c_[:{nc}])%97-48)',
    "mod251": '([*b"{key}"]*(37+17*c_[:{nc}])%251-125)',
}

GENERATORS = tuple(EXPR)


def expr(gen: str, key: bytes, n_classes: int = 10) -> str:
    return EXPR[gen].format(
        key=key.decode("ascii"), nc=n_classes,
        end=11 + n_classes, end1=1 + n_classes, end3=3 + n_classes)


def weights(gen: str, key, n_classes: int = 10) -> np.ndarray:
    """Weight matrix (n_classes, len(key)) generated from key bytes."""
    code = codebook(gen, n_classes)
    pos = {int(ch): i for i, ch in enumerate(CHARS)}
    return code[[pos[int(k)] for k in key]].T
