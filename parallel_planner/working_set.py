"""Analytical wave reuse for row- or column-major persistent grouped matmuls.

Consecutive CTAs share panels within a worker wave. Adjacent waves retain
overlapping panels only when the preceding wave fits the L2 budget. This is
a traversal scenario, not an inference of private cuBLAS implementation details.
"""

from functools import lru_cache
from math import ceil


def _panels(start, stop, fast, tile_s, tile_f, s, f):
    """Intervals of operand rows referenced by [start,stop) flattened tiles."""
    rs, cs = divmod(start, fast)
    rl, cl = divmod(stop - 1, fast)
    left = ((rs * tile_s, min(s, (rl + 1) * tile_s)),)
    if stop - start >= fast:
        right = ((0, f),)
    elif rs == rl:
        right = ((cs * tile_f, min(f, (cl + 1) * tile_f)),)
    else:
        right = ((cs * tile_f, f), (0, (cl + 1) * tile_f))
    return left, right


def _length(x):
    return sum(b - a for a, b in x)


def _intersection(x, y):
    return sum(max(0, min(b, d) - max(a, c)) for a, b in x for c, d in y)


@lru_cache(maxsize=32768)
def traffic(a, b, d, tm, tn, sms, element, capacity, order):
    """Per expert, tile rows/columns are M,N, d is reduction length.
    A new expert gets a fresh group of workers in the cache approximation.
    """
    if order == "m":
        return traffic(b, a, d, tn, tm, sms, element, capacity, "n")
    base = element * d * (a + b)
    if order == "compulsory" or base + 2 * a * b <= capacity:
        return base
    fast = ceil(b / tn)
    count = ceil(a / tm) * fast
    last = None
    value = 0
    for start in range(0, count, sms):
        stop = min(start + sms, count)
        rows, cols = _panels(start, stop, fast, tm, tn, a, b)
        size = (_length(rows) + _length(cols)) * d * element
        reuse = (
            0 if not last else (_intersection(rows, last[0]) + _intersection(cols, last[1])) * d * element
        )
        value += size - reuse
        last = (rows, cols) if size + 2 * tm * tn * (stop - start) <= capacity else None
    return max(base, value)


@lru_cache(maxsize=16384)
def family(m, n, k, j, sms, prec, tm, tn, l2_bytes, order):
    # F, input gradient, weight gradient. No inter-expert sharing.
    return sum(
        traffic(*((v, n, k), (v, k, n), (n, k, v))[j], tm, tn, sms, prec, l2_bytes, order) for v in m
    )


def budget(c):
    h = c["hardware"]
    r = c["training"].get("runtime", {})
    if h["mode"] == "ideal" or not h.get("l2_mib"):
        return 0, "compulsory"
    return round(h["l2_mib"] * 2**20), r.get("tile_order", "n")
