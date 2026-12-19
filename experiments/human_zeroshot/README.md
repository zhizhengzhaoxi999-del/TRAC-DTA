# External Zero-Shot Binary Ranking on the Human Dataset

This directory reproduces the KIBA-to-Human zero-shot evaluation (Section 3.5 of the paper), evaluating frozen KIBA-trained **TRAC-DTA**, **DeepDTA**, and **SMFF-DTA** models on 5,965 deduplicated compound–protein pairs (2,601 positives, 3,364 negatives) curated from the HiSIF-DTA Human benchmark.

## Key Files

- `run.py` / `run_all.sh`: End-to-end orchestration (`environment`, `prepare`, `sse`, `train`, `features`, `evaluate`).
- `common.py`: Parses `../../Data/Human/Human_original.txt`, removes duplicates and KIBA overlaps, and writes cleaned evaluation tables.
- `train_trac_kiba.py`, `baselines.py`, `smff_model.py`: Model definitions and training wrappers.
- `human_features.py`, `secondary_structure.py`, `vendor/s4pred/`: Online PLM and secondary-structure feature extraction.
- `evaluate_human.py`: Computes overall and reference-stratified AUROC, Average Precision (AP), and prediction-score distributions.
- `EXPERIMENT_PROTOCOL.json`, `VALIDATION.json`, `test_protocol.py`, `test_regressions.py`: Protocol specification and unit tests.

Archived evaluation outputs (`Human_report.json`, `preparation.json`, `plm_report.json`) are stored in `../../records/human_zeroshot/`.

## Usage

```bash
cd experiments/human_zeroshot
python run.py environment
python run.py prepare
python run.py sse
python run.py train
python run.py features --download-models
python run.py evaluate
```
