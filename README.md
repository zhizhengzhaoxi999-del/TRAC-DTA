# TRAC-DTA

Official implementation of **TRAC-DTA** (*Target-aware Representation and Affinity Correction for Drug–Target Affinity Prediction*):

> **Pair-Conditioned Multimodal Representation Learning and Reference-Guided Residual Correction for Drug–Target Affinity Prediction**  
> Hongcheng Peng, Zongrui Sui, Daying Lu\*, Meiling Sun, Yue Liu, Xiaoyi Dong  
> *School of Cyber Science and Engineering, Qufu Normal University, Qufu 273165, China*  
> \*Corresponding author: `DayingLu_QFNU@126.com`

---

## Overview

TRAC-DTA is a structure-free, two-stage deep learning framework for continuous drug–target binding affinity (DTA) prediction using only **1D sequences** (frozen MoLFormer and ESM-2 embeddings) and **2D graphs** (RDKit molecular graphs and protein residue-chain graphs encoded via GIN–GAT):

- **Stage 1 — Pair-Conditioned Multimodal Representation Learning (`y_ABS`)**:
  - **PCIP** (*Pair-Conditioned Interactive Pooling*): pair-dependent positional readout at linear complexity within both sequence and graph modalities.
  - **TCMF** (*Target-Conditioned Modality Fusion*): dynamically weights sequence vs. graph representations conditioned on the paired entity, with training-only supervised contrastive regularization.
  - **Gated Pair Fusion & TAPC** (*Target-Aware Prototype Calibration*): combines entity vectors and calibrates the joint representation using protein-modulated latent prototypes before absolute affinity regression.
- **Stage 2 — Reference-Guided Residual Correction (`y_FINAL`)**:
  - Freezes the entire Stage 1 pathway and compares each query against up to **4 same-target training references** through a directional relation encoder.
  - Aggregates query–reference relations via predicted reliability and applies a gated residual update supervised by residual MSE, direction, reliability, and error-aware within-target ranking losses.
  - **No reference-label leakage at inference**: reference affinity labels are used strictly for training supervision; when no target-matched training references exist, the residual gate collapses to zero and returns the Stage 1 prediction (`y_ABS`) directly.

---

## Repository Structure

```text
TRAC-DTA/
├── predict.py                          # Standalone CLI for single-pair & batch CSV inference
├── trac_dta/
│   ├── __init__.py
│   └── model.py                        # Canonical TRAC_DTA_Model, graph builders, Roy's rm2 & metrics
├── scripts/
│   ├── extract_plm_features.py         # Unified MoLFormer + ESM-2 embedding extractor (KIBA / DAVIS)
│   ├── train_kiba_random.py            # KIBA 8:1:1 random-split two-stage training (seeds 42,1,8,222,430)
│   ├── train_davis_random.py           # DAVIS 8:1:1 random-split two-stage training (seeds 42,1,8,222,430)
│   ├── train_kiba_coldstart.py         # KIBA cold-drug, cold-target, and cold-both evaluation
│   ├── train_davis_coldstart.py        # DAVIS cold-drug, cold-target, and cold-both evaluation
│   ├── export_stage2_predictions.py    # Paired ABS vs. FINAL prediction export on KIBA
│   └── reevaluate_cold_rm2.py          # Re-evaluate saved cold-start checkpoints with Roy's rm2
├── experiments/
│   ├── scaffold/                       # KIBA Bemis–Murcko scaffold split & LightDTA comparison suite
│   └── human_zeroshot/                 # Zero-shot KIBA -> Human binary interaction ranking suite
├── Data/
│   ├── DAVIS/                          # PocketDTA-curated DAVIS (68 drugs, 434 targets, 29,512 pairs)
│   ├── KIBA/                           # PocketDTA-curated KIBA (2,061 drugs, 228 targets, 117,210 pairs)
│   └── Human/                          # External Human benchmark (5,965 deduplicated test pairs)
├── records/                            # Saved split indices (.npz), reference banks, manifests & summaries
├── environment.json                    # Verified compute environment (Python 3.9.25, PyTorch 2.8.0+cu128)
├── requirements.txt
└── LICENSE
```

---

## Environment Setup

Experiments were conducted on an NVIDIA GeForce RTX 4090 GPU with **Python 3.9.25**, **PyTorch 2.8.0+cu128**, and **CUDA 12.8** (see `environment.json`).

```bash
conda create -n trac_dta python=3.9 -y
conda activate trac_dta

# Install PyTorch matching your CUDA toolkit (example for CUDA 12.8):
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt
```

---

## Data & Feature Preparation

Preprocessed benchmark inputs (`drug_smiles.json`, `protein_seq.json`, and `Y.txt` following the PocketDTA curation protocol) are included directly under `Data/DAVIS/` and `Data/KIBA/`.

Before training, extract the frozen **MoLFormer** (`ibm/MoLFormer-XL-both-10pct`, 768-d, max length 512) and **ESM-2 3B** (`facebook/esm2_t36_3B_UR50D`, 2,560-d, max length 1,024) embeddings:

```bash
# Extract PLM embeddings for KIBA -> Data/KIBA/plm_features_SOTA/plm_embeddings_sota_final.pt
python scripts/extract_plm_features.py --dataset KIBA

# Extract PLM embeddings for DAVIS -> Data/DAVIS/plm_features_SOTA/plm_embeddings_sota_final.pt
python scripts/extract_plm_features.py --dataset DAVIS
```

> **Tip:** To use local Hugging Face snapshots or a custom mirror, pass `--drug-model <path>`, `--prot-model <path>`, or `--hf-endpoint <url>`.

---

## Reproducing Paper Experiments

### 1. Standard Random-Split Benchmarks (DAVIS & KIBA)

Both scripts run 8:1:1 random splits across the five benchmark seeds (`42, 1, 8, 222, 430`) and save Stage 1 / Stage 2 checkpoints and test metrics under `Data/<DATASET>/cache_trac_dta_v31_tcmf_tapc/`:

```bash
python scripts/train_kiba_random.py
python scripts/train_davis_random.py
```

| Dataset | CI | MSE | $r_m^2$ | Pearson | Spearman |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KIBA** | `0.903 ± 0.002` | `0.131 ± 0.007` | `0.790 ± 0.011` | `0.900 ± 0.006` | `0.896 ± 0.003` |
| **DAVIS** | `0.908 ± 0.004` | `0.170 ± 0.008` | `0.756 ± 0.017` | `0.887 ± 0.005` | `0.717 ± 0.007` |

### 2. Cold-Start Generalization (Cold-Drug, Cold-Target, Cold-Both)

```bash
python scripts/train_kiba_coldstart.py
python scripts/train_davis_coldstart.py
```

### 3. Bemis–Murcko Scaffold Splitting (KIBA)

Exact scaffold-disjoint split indices and target-matched reference banks are archived in `records/scaffold_kiba/`. See `experiments/scaffold/README.md` for running TRAC-DTA, DeepDTA, and LightDTA on the common 221-target KIBA subset:

```bash
python experiments/scaffold/trac_dta_kiba_scaffold_3seeds.py --data-path Data/KIBA --output-dir results/kiba_scaffold
python experiments/scaffold/run_common_kiba.py --audit-only
python experiments/scaffold/run_common_kiba.py
```

### 4. External Zero-Shot Ranking on the Human Dataset

See `experiments/human_zeroshot/README.md` for the full KIBA-to-Human zero-shot evaluation protocol (5,965 deduplicated pairs):

```bash
cd experiments/human_zeroshot
python run.py environment
python run.py prepare
python run.py evaluate
```

### 5. Paired ABS vs. FINAL Stage 2 Export

```bash
python scripts/export_stage2_predictions.py \
  --checkpoint-dir path/to/kiba_stage2_weights \
  --output-dir results/kiba_stage2_analysis
```

---

## Standalone Inference on Arbitrary SMILES & Protein Sequences

`predict.py` runs end-to-end inference on any new ligand SMILES and protein sequence using a trained TRAC-DTA checkpoint (`.pth`).

### Single-Pair Prediction (Stage 1 Reference-Free Fallback)

```bash
python predict.py \
  --checkpoint path/to/stage2_best_final_mse_seed_430.pth \
  --smiles "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1" \
  --sequence "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVFEFLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYTHEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSFPKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL"
```

### Single-Pair Prediction with Same-Target Reference SMILES (Stage 2 Correction)

Supply up to four known ligand SMILES for the same target (no reference affinity labels are needed):

```bash
python predict.py \
  --checkpoint path/to/stage2_best_final_mse_seed_430.pth \
  --smiles "<query_smiles>" \
  --sequence "<target_sequence>" \
  --ref-smiles "<ref_smiles_1>" "<ref_smiles_2>" "<ref_smiles_3>" "<ref_smiles_4>"
```

### Batch CSV Prediction

Prepare a CSV with columns `smiles,sequence` (and an optional semicolon-separated `ref_smiles` column):

```bash
python predict.py \
  --checkpoint path/to/stage2_best_final_mse_seed_430.pth \
  --input-csv pairs.csv \
  --output-csv predictions.csv
```

> **Note on Pretrained Checkpoints & PLM Caches:** Because trained `.pth` weights and full MoLFormer/ESM-2 feature caches exceed GitHub's file-size limits, they are excluded from the Git tree and can be regenerated deterministically with the scripts above (or obtained from the corresponding author / release archive upon publication).

---

## License

This project is released under the **MIT License** (see `LICENSE`). Third-party vendored code under `experiments/human_zeroshot/vendor/s4pred/` retains its original license.

## Citation

If you find TRAC-DTA useful in your research, please cite:

```bibtex
@article{peng2026tracdta,
  title   = {Pair-Conditioned Multimodal Representation Learning and Reference-Guided Residual Correction for Drug--Target Affinity Prediction},
  author  = {Peng, Hongcheng and Sui, Zongrui and Lu, Daying and Sun, Meiling and Liu, Yue and Dong, Xiaoyi},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  note    = {Submitted}
}
```
