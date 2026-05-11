"""Classical Apriori algorithm (Agrawal & Srikant, VLDB 1994).

Generate-and-test BFS approach with anti-monotonic (Apriori) pruning.
Uses horizontal database representation and full-scan support counting per level.
"""
from __future__ import annotations
import math
from itertools import combinations
from typing import List, Dict, Tuple


def apriori(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    """Mine all frequent itemsets with support >= min_support * |D|.

    Parameters
    ----------
    transactions : list of frozenset[int]
    min_support : float in (0, 1]
    return_stats : if True, also return diagnostics (candidates per level, etc.)
    """
    n = len(transactions)
    # ceiling with epsilon to handle floating-point imprecision (matches mlxtend semantics)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Level 1: count individual items ----
    item_count: Dict[int, int] = {}
    for tx in transactions:
        for item in tx:
            item_count[item] = item_count.get(item, 0) + 1

    L1: Dict[frozenset, int] = {
        frozenset([i]): c for i, c in item_count.items() if c >= min_count
    }

    frequent: Dict[frozenset, int] = dict(L1)
    stats = {
        "candidates_per_level": {1: len(item_count)},
        "frequent_per_level": {1: len(L1)},
    }

    Lk = L1
    k = 2
    while Lk:
        Ck = _apriori_gen(list(Lk.keys()), k)
        stats["candidates_per_level"][k] = len(Ck)
        if not Ck:
            break

        # Support counting: full DB scan
        counts: Dict[frozenset, int] = {c: 0 for c in Ck}
        for tx in transactions:
            if len(tx) < k:
                continue
            # check each candidate against this transaction
            for c in Ck:
                if c.issubset(tx):
                    counts[c] += 1

        Lk = {c: cnt for c, cnt in counts.items() if cnt >= min_count}
        stats["frequent_per_level"][k] = len(Lk)
        frequent.update(Lk)
        k += 1

    if return_stats:
        return frequent, stats
    return frequent


def _apriori_gen(prev_frequent: List[frozenset], k: int) -> List[frozenset]:
    """Generate candidate k-itemsets from frequent (k-1)-itemsets.

    Join step: combine two (k-1)-itemsets sharing the first k-2 items.
    Prune step: any (k-1)-subset must be frequent (anti-monotonicity).
    """
    prev_set = set(prev_frequent)
    candidates: List[frozenset] = []
    # Sort itemsets lexicographically so prefix-equal pairs are contiguous,
    # enabling the early-termination break below.
    sorted_prev = sorted([sorted(s) for s in prev_frequent])

    n = len(sorted_prev)
    for i in range(n):
        a = sorted_prev[i]
        a_prefix = a[:-1]
        for j in range(i + 1, n):
            b = sorted_prev[j]
            if b[:-1] != a_prefix:
                break  # all later items have a different prefix
            if a[-1] < b[-1]:
                cand = frozenset(a + [b[-1]])
                if len(cand) != k:
                    continue
                # prune: every (k-1)-subset must be frequent
                if all(frozenset(sub) in prev_set for sub in combinations(cand, k - 1)):
                    candidates.append(cand)
    return candidates
