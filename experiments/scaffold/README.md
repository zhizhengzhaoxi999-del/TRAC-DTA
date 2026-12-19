# KIBA Bemis–Murcko Scaffold-Split Benchmark

This directory contains the scaffold-disjoint evaluation suite comparing **TRAC-DTA**, **DeepDTA**, and **LightDTA** on the common 221-target KIBA subset (2,061 compounds, 221 targets, 112,587 interactions).

## Files

- `trac_dta_kiba_scaffold_3seeds.py`: Standalone TRAC-DTA Bemis–Murcko scaffold-split runner (supports `--split-only`, `--data-path`, `--output-dir`).
- `run_common_kiba.py` / `run_all.py`: Unified runner aligning TRAC-DTA, DeepDTA, and LightDTA on identical scaffold splits.
- `common.py`, `lightdta_graph.py`, `lightdta_official.py`, `lightdta_worker.py`: Shared split utilities and LightDTA baseline components.
- `SOURCE_NOTICE.md`, `VALIDATION.md`: Provenance and audit documentation.

Saved split indices (`split_seed_{1,42,222}.npz`), reference banks (`train_references_seed_{1,42,222}.npz`), and audit JSONs are archived in `../../records/scaffold_kiba/`.

## Quick Start

```bash
# Generate or audit scaffold splits only
python experiments/scaffold/trac_dta_kiba_scaffold_3seeds.py --split-only --data-path Data/KIBA

# Run TRAC-DTA across scaffold seeds
python experiments/scaffold/trac_dta_kiba_scaffold_3seeds.py \
  --data-path Data/KIBA \
  --output-dir results/kiba_scaffold

# Run common-subset comparison (TRAC-DTA vs. DeepDTA vs. LightDTA)
python experiments/scaffold/run_common_kiba.py --audit-only
python experiments/scaffold/run_common_kiba.py
```
