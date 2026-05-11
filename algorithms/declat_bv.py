"""dEclat with Numpy Bit-Vector Diffsets (Optimization 2).

Motivation
----------
Python set operations on integer-id sets pay per-element overhead (hashing, pointer
chasing). On dense FIMI datasets the tidsets/diffsets can have tens of thousands of
entries. Numpy boolean arrays let us:
  * Intersection / difference via SIMD-vectorized AND/AND-NOT (256-bit AVX2 ops).
  * Cardinality via np.count_nonzero (single vectorized pass).

Theoretical bound
-----------------
Per-pair set difference on Python sets is O(|set|) in CPython with constant factors
~200 ns/element. Numpy bool array AND-NOT runs at memory bandwidth: ~30 GB/s on this
CPU which is roughly 30 elements/ns. Expected speedup: 30-60x per intersection on
large diffsets, partially offset by the construction overhead of the dense bool array.

Memory cost
-----------
For |D| = 340,183 (accidents), each bool array is 340 KB. We hold one per active
recursion frame: depth typically <= 10, so peak working-set <= ~3 MB. Negligible vs
the 7.74 GB available.

Distinction from friend's bitmap-Apriori: friend used Python big-int bitmaps at the
candidate level (one bitmap per CANDIDATE). This implementation uses bit-vector arrays
at the DIFFSET level (one bool array per intersection result during DFS). Different
data structure, different algorithm (dEclat not Apriori), different abstraction layer.
"""
from __future__ import annotations
import math
import numpy as np
from typing import List, Dict, Tuple


def declat_bv(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Phase 1: build tidsets as numpy bool arrays ----
    item_tidsets_bool: Dict[int, np.ndarray] = {}
    for tid, tx in enumerate(transactions):
        for item in tx:
            arr = item_tidsets_bool.get(item)
            if arr is None:
                arr = np.zeros(n, dtype=bool)
                item_tidsets_bool[item] = arr
            arr[tid] = True

    # Filter frequent 1-items and compute their supports
    L1_items: List[Tuple[int, np.ndarray, int]] = []
    for item, bv in item_tidsets_bool.items():
        s = int(np.count_nonzero(bv))
        if s >= min_count:
            L1_items.append((item, bv, s))
    # sort by support ascending: smaller bv first => earlier pruning chains
    L1_items.sort(key=lambda t: t[2])

    frequent: Dict[frozenset, int] = {
        frozenset([item]): s for item, _bv, s in L1_items
    }
    stats = {"max_depth": 1, "intersections": 0}

    # Recursive DFS. At level 1 we hold bit-vector tidsets; from level 2 we hold
    # bit-vector diffsets.
    initial_items: List[Tuple[int, np.ndarray, bool]] = [
        (item, bv, True) for item, bv, _s in L1_items
    ]
    _declat_bv_dfs(
        prefix=frozenset(),
        prefix_support=n,
        items=initial_items,
        min_count=min_count,
        frequent=frequent,
        stats=stats,
    )

    if return_stats:
        return frequent, stats
    return frequent


def _declat_bv_dfs(
    prefix: frozenset,
    prefix_support: int,
    items: List[Tuple[int, np.ndarray, bool]],
    min_count: int,
    frequent: Dict[frozenset, int],
    stats: dict,
) -> None:
    m = len(items)
    for i in range(m):
        item_i, bv_i, is_tidset_i = items[i]
        if is_tidset_i:
            support_i = int(np.count_nonzero(bv_i))
        else:
            support_i = prefix_support - int(np.count_nonzero(bv_i))

        if support_i < min_count:
            continue

        new_prefix = prefix | {item_i}
        if len(new_prefix) > 1:
            frequent[new_prefix] = support_i

        children: List[Tuple[int, np.ndarray, bool]] = []
        for j in range(i + 1, m):
            item_j, bv_j, is_tidset_j = items[j]
            stats["intersections"] += 1
            if is_tidset_i and is_tidset_j:
                # diffset({i,j}) = TL(i) AND NOT TL(j)
                new_diff = bv_i & ~bv_j
                diff_size = int(np.count_nonzero(new_diff))
                support_ij = int(np.count_nonzero(bv_i)) - diff_size
            else:
                # both diffsets: d({prefix,i,j}) = d({prefix,j}) AND NOT d({prefix,i})
                new_diff = bv_j & ~bv_i
                diff_size = int(np.count_nonzero(new_diff))
                support_ij = support_i - diff_size

            if support_ij >= min_count:
                children.append((item_j, new_diff, False))

        if children:
            stats["max_depth"] = max(stats["max_depth"], len(new_prefix) + 1)
            _declat_bv_dfs(
                prefix=new_prefix,
                prefix_support=support_i,
                items=children,
                min_count=min_count,
                frequent=frequent,
                stats=stats,
            )
