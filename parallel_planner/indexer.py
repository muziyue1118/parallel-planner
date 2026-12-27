"""Small CPU oracle for the semantics of a multi-source Key-sharded Indexer.

This code checks equivalence on small tensors. No real training activations are
needed by the planning model. Each source is an iterable of scores for one query.
"""

import heapq
import math


def select(sources, k, weights=None, *, shards=1, valid=None, aggregation="weighted_sum"):
    """Aggregate across layers first. Then merge per-key-partition shortlists.
    Stable tie break is increasing global key id. Invalid positions never compete.
    """
    if not sources or type(k) is not int or k < 1 or type(shards) is not int or shards < 1:
        raise ValueError("Positive k, shard count and at least one input are required")
    n = len(sources[0])
    if any(len(s) != n for s in sources):
        raise ValueError("Unequal key domains")
    if valid is not None and len(valid) != n:
        raise ValueError("Mask length mismatch")
    if weights is None:
        weights = [1.0] * len(sources)
    if len(weights) != len(sources):
        raise ValueError("Weight count mismatch")
    if aggregation not in ("weighted_sum", "mean", "sum", "max"):
        raise ValueError("Unknown aggregation")

    def candidate(i):
        v = [float(layer[i]) for layer in sources]
        if aggregation == "weighted_sum":
            score = math.fsum(a * b for a, b in zip(v, weights))
        elif aggregation == "mean":
            score = math.fsum(v) / len(v)
        elif aggregation == "sum":
            score = math.fsum(v)
        else:
            score = max(v)
        if not math.isfinite(score):
            raise ValueError("Nonfinite score at a valid position")
        return -score, i

    shortlist = []
    for j in range(min(shards, n)):
        values = (candidate(i) for i in range(j, n, shards) if valid is None or valid[i])
        shortlist.extend(heapq.nsmallest(k, values))
    return [i for _, i in heapq.nsmallest(k, shortlist)]
