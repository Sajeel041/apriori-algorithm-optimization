"""Apriori with Transaction Reduction (DHP-inspired).

Optimization 1: After computing F_k, prune the database:
  (a) drop items that appear in NO frequent k-itemset (they cannot extend further),
  (b) drop transactions whose length falls below k+1 (cannot contain any F_{k+1}).

Theoretical motivation
----------------------
Let |D_k| be the database size at level k. Total work for Apriori support counting is
roughly sum_k |D_k| * |C_k| * k. Classical Apriori has |D_k| = |D| for all k. Transaction
Reduction shrinks |D_k| geometrically on dense data because high-frequency items
dominate and the residual transactions become uniformly long. Empirically, |D_4| can
be 5-10x smaller than |D_1| on Chess and Connect.

Memory overhead is negligible: transactions are rebuilt as frozensets each pass,
but the *total* memory drops because shorter transactions cost less.
"""
from __future__ import annotations
import math
from itertools import combinations
from typing import List, Dict, Tuple


def apriori_tr(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # Level 1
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
        "db_size_per_level": {1: n},
    }

    # First reduction: drop infrequent items from every transaction; drop empty ones.
    frequent_items = {next(iter(s)) for s in L1.keys()}
    reduced_db: List[frozenset] = []
    for tx in transactions:
        kept = tx & frequent_items
        if len(kept) >= 2:  # need at least 2 items to contribute to F_2
            reduced_db.append(kept)

    Lk = L1
    k = 2
    while Lk:
        Ck = _apriori_gen(list(Lk.keys()), k)
        stats["candidates_per_level"][k] = len(Ck)
        if not Ck:
            break

        counts: Dict[frozenset, int] = {c: 0 for c in Ck}
        for tx in reduced_db:
            if len(tx) < k:
                continue
            for c in Ck:
                if c.issubset(tx):
                    counts[c] += 1

        Lk = {c: cnt for c, cnt in counts.items() if cnt >= min_count}
        stats["frequent_per_level"][k] = len(Lk)
        frequent.update(Lk)

        # Transaction Reduction step: items now-useful = union of items in F_k
        items_in_Lk: set = set()
        for itemset in Lk:
            items_in_Lk.update(itemset)
        if not items_in_Lk:
            break

        # Rebuild a smaller database
        new_db: List[frozenset] = []
        min_len_needed = k + 1
        for tx in reduced_db:
            kept = tx & items_in_Lk
            if len(kept) >= min_len_needed:
                new_db.append(kept)
        reduced_db = new_db
        stats["db_size_per_level"][k] = len(reduced_db)

        k += 1

    if return_stats:
        return frequent, stats
    return frequent


def _apriori_gen(prev_frequent: List[frozenset], k: int) -> List[frozenset]:
    prev_set = set(prev_frequent)
    candidates: List[frozenset] = []
    sorted_prev = sorted([sorted(s) for s in prev_frequent])
    n = len(sorted_prev)
    for i in range(n):
        a = sorted_prev[i]
        a_prefix = a[:-1]
        for j in range(i + 1, n):
            b = sorted_prev[j]
            if b[:-1] != a_prefix:
                break
            if a[-1] < b[-1]:
                cand = frozenset(a + [b[-1]])
                if len(cand) != k:
                    continue
                if all(frozenset(sub) in prev_set for sub in combinations(cand, k - 1)):
                    candidates.append(cand)
    return candidates
