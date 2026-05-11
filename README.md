# CS-378 Semester Project: Apriori vs dEclat

Frequent Itemset Mining comparison: classical Apriori vs dEclat (Diffset Eclat),
with two optimization strategies: Transaction Reduction and Bit-Vector Diffsets.

**Authors:** Sajeel Malik (2023633), Yawar Kamal (2023763), Moaz Nadeem (2023322)
**Course:** CS-378 Design and Analysis of Algorithms, May 2026
**Instructor:** Ahsan Shah
**GitHub:** https://github.com/Sajeel041/apriori-algorithm-optimization

## Quick Start

```powershell
# Install dependencies
python -m pip install mlxtend numpy pandas matplotlib

# 1. Verify all four algorithms produce identical frequent itemsets
python experiments/verify_correctness.py

# 2. Run full benchmark suite (warning: Apriori at low support is slow)
python experiments/run_benchmarks.py

# 3. Collect candidate counts and run extended Connect thresholds
python experiments/collect_candidates.py

# 4. Generate plots from results
python experiments/make_plots.py

# 5. Inject tables into the LaTeX report
python experiments/make_tables.py

# 6. Compile the report
#    Upload the project to Overleaf and hit Recompile (uses IEEEtran.cls).
```

## Algorithm Files

| File | Role |
|---|---|
| `algorithms/apriori.py` | Classical Apriori (Agrawal & Srikant 1994) |
| `algorithms/apriori_tr.py` | Apriori + Transaction Reduction (Optimization 1) |
| `algorithms/declat.py` | dEclat with diffsets (Zaki & Gouda 2003, Al-Bana 2022) |
| `algorithms/declat_bv.py` | BV-dEclat: SIMD-vectorized diffsets (Optimization 2) |

## Datasets

Place the three standard FIMI benchmark files at `C:\DA\`:

- `chess.dat` - 3,196 transactions, 75 items
- `connect.dat` - 67,557 transactions, 129 items
- `accidents.dat` - 340,183 transactions, 468 items

These datasets are publicly available from the [FIMI repository](http://fimi.uantwerpen.be/data/)
and are not redistributed with this code due to their size and provenance.

## Report

`report/CS378_Report.tex` - IEEE double-column LaTeX, ready for Overleaf compilation.
`report/refs.bib` - BibTeX bibliography (11 entries in IEEE style).
