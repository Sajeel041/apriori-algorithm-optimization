"""dEclat: Eclat with Diffsets (Zaki & Gouda, KDD 2003).

State-of-the-art vertical mining algorithm. The 2022 paper "An Efficient Spark-Based
Hybrid Frequent Itemset Mining Algorithm for Big Data" (Al-Bana et al., Data MDPI 2022)
employs diffset-based vertical mining as its algorithmic core within a distributed
framework. This implementation provides the standalone single-machine algorithmic core.

Key ideas
---------
1. Vertical representation: for each item i, store TL(i) = set of transaction IDs where
   i appears. Support of itemset X is |intersection of TL(i) for i in X|.
2. Diffsets: at level >= 2, store d(P{i}) = TL(P) \\ TL(P{i}) instead of TL(P{i}).
   For dense data, diffsets are typically 5-10x smaller than tidsets.
3. Recursive DFS over equivalence classes sharing a common prefix.

Support of an itemset using diffsets:
   support(P{i}) = support(P) - |d(P{i})|
"""
from __future__ import annotations
import math
from typing import List, Dict, Tuple, Set


def declat(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Phase 1: Build tidsets for each item ----
    tidsets: Dict[int, Set[int]] = {}
    for tid, tx in enumerate(transactions):
        for item in tx:
            tidsets.setdefault(item, set()).add(tid)

    # Filter frequent 1-items
    L1_items: List[Tuple[int, Set[int]]] = sorted(
        ((item, tl) for item, tl in tidsets.items() if len(tl) >= min_count),
        key=lambda kv: len(kv[1]),  # ascending: smallest tidset first for cache locality
    )

    frequent: Dict[frozenset, int] = {
        frozenset([item]): len(tl) for item, tl in L1_items
    }
    stats = {"max_depth": 1, "intersections": 0}

    # ---- Phase 2 & 3: Recursive DFS with diffsets ----
    # For level >= 2 children we switch to diffsets.
    # Each frame: prefix P, support(P), and list of (item_i, diffset_or_tidset_i)
    # along with a flag indicating whether the second element is a tidset (level 1) or diffset.

    # Initial call: items are at level 1 (tidsets). After joining two level-1 items
    # we produce diffsets for level 2 and beyond.
    _declat_dfs(
        prefix=frozenset(),
        prefix_support=n,  # support of empty prefix = |D|
        items=[(item, tl, True) for item, tl in L1_items],  # True = tidset
        min_count=min_count,
        frequent=frequent,
        stats=stats,
    )

    if return_stats:
        return frequent, stats
    return frequent


def _declat_dfs(
    prefix: frozenset,
    prefix_support: int,
    items: List[Tuple[int, Set[int], bool]],
    min_count: int,
    frequent: Dict[frozenset, int],
    stats: dict,
) -> None:
    """Recursive depth-first traversal over the prefix tree.

    items is a list of (item_i, set_i, is_tidset) - the equivalence class.
    """
    m = len(items)
    for i in range(m):
        item_i, set_i, is_tidset_i = items[i]
        if is_tidset_i:
            support_i = len(set_i)
        else:
            support_i = prefix_support - len(set_i)

        if support_i < min_count:
            continue

        new_prefix = prefix | {item_i}
        if len(new_prefix) > 1:
            frequent[new_prefix] = support_i

        # build the equivalence class of {prefix ∪ {item_i}}
        children: List[Tuple[int, Set[int], bool]] = []
        for j in range(i + 1, m):
            item_j, set_j, is_tidset_j = items[j]
            stats["intersections"] += 1
            # Diffset rule depends on representation
            if is_tidset_i and is_tidset_j:
                # both are tidsets -> diffset(P∪{i,j}) = TL(P∪{i}) \ TL(P∪{j})
                new_diff = set_i - set_j
                support_ij = len(set_i) - len(new_diff)
            elif (not is_tidset_i) and (not is_tidset_j):
                # both are diffsets of (P∪{i}) and (P∪{j}) -> d(P∪{i,j}) = d(P∪{j}) \ d(P∪{i})
                new_diff = set_j - set_i
                support_ij = support_i - len(new_diff)
            else:
                # mixed shouldn't happen in this design; fall back to recompute
                new_diff = set_i - set_j if is_tidset_i else set_j - set_i
                support_ij = support_i - len(new_diff)

            if support_ij >= min_count:
                children.append((item_j, new_diff, False))  # diffset from now on

        if children:
            stats["max_depth"] = max(stats["max_depth"], len(new_prefix) + 1)
            # Recurse: pass support_i as new prefix support
            _declat_dfs(
                prefix=new_prefix,
                prefix_support=support_i,
                items=children,
                min_count=min_count,
                frequent=frequent,
                stats=stats,
            )
