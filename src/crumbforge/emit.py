"""Emit a standalone tiny program and count its bytes honestly.

Emitted form (reads 28x28 array X, leaves prediction in p):

    from numpy import*
    d=gradient
    p=argmin(<generator expr>@<feature expr>)

Byte count = UTF-8 length with no trailing newline, import included.
Python/NumPy themselves and image preparation are not counted, and the
README says so explicitly.
"""
from . import features, generators


def program(gen: str, transform: str, key: bytes, n_classes: int = 10) -> str:
    k = len(key)
    lines = ["from numpy import*"]
    if "d(" in features.expr(transform, k):
        lines.append("d=gradient")
    lines.append(
        f"p=argmin({generators.expr(gen, key, n_classes)}"
        f"@{features.expr(transform, k)})")
    return "\n".join(lines)


def byte_count(src: str) -> int:
    return len(src.encode("utf-8"))
