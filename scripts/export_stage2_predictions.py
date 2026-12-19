"""Export paired ABS/FINAL predictions from existing random-split Stage2 weights."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def concordance(y, pred):
    """Exact CI in O(n log n); true ties excluded and prediction ties score 0.5."""
    y, pred = np.asarray(y), np.asarray(pred)
    order = np.argsort(y, kind="stable")
    y, pred = y[order], pred[order]
    _, ranks = np.unique(pred, return_inverse=True)
    tree = np.zeros(int(ranks.max()) + 2, dtype=np.int64) if len(ranks) else np.zeros(1, dtype=np.int64)

    def prefix(rank):
        total = 0
        while rank > 0:
            total += int(tree[rank])
            rank -= rank & -rank
        return total

    score, pairs, start = 0.0, 0, 0
    while start < len(y):
        end = start + 1
        while end < len(y) and y[end] == y[start]:
            end += 1
        for rank in ranks[start:end]:
            lower = prefix(int(rank))
            equal = prefix(int(rank) + 1) - lower
            score += lower + 0.5 * equal
            pairs += start
        for rank in ranks[start:end]:
            index = int(rank) + 1
            while index < len(tree):
                tree[index] += 1
                index += index & -index
        start = end
    return (score / pairs if pairs else np.nan), pairs


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if not len(y) or len(y) != len(pred) or not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Metrics require nonempty, paired finite labels and predictions")
    error = y - pred
    sst = np.sum((y - y.mean()) ** 2)
    varying = len(y) >= 2 and sst > 0 and np.sum((pred - pred.mean()) ** 2) > 0
    pearson = float(np.corrcoef(y, pred)[0, 1]) if varying else np.nan
    if varying:
        # Corrected directional rm²: r² here is squared Pearson correlation.
        k = np.dot(y, pred) / np.dot(pred, pred)
        r0_squared = 1 - np.sum((y - k * pred) ** 2) / sst
        rm2 = pearson ** 2 * (1 - np.sqrt(abs(pearson ** 2 - r0_squared)))
    else:
        rm2 = np.nan
    ci, pairs = concordance(y, pred)
    return {"MSE": float(np.mean(error ** 2)), "MAE": float(np.mean(abs(error))),
            "CI": ci, "CI_pairs": pairs,
            "R2": float(1 - np.sum(error ** 2) / sst) if len(y) >= 2 and sst > 0 else np.nan,
            "rm2": float(rm2), "Pearson": pearson,
            "Spearman": float(spearmanr(y, pred).statistic) if varying else np.nan}


def paired_metrics(frame):
    result = {}
    for branch in ("abs", "final"):
        result.update({f"{branch}_{k}": v for k, v in metrics(frame.y_true, frame[f"y_pred_{branch}"]).items()})
    result["GainMSE"] = result["abs_MSE"] - result["final_MSE"]
    result["GainCI"] = result["final_CI"] - result["abs_CI"]
    result["GainSpearman"] = result["final_Spearman"] - result["abs_Spearman"]
    gains = (frame.y_true - frame.y_pred_abs) ** 2 - (frame.y_true - frame.y_pred_final) ** 2
    result.update({"sample_improved_fraction": float((gains > 0).mean()),
                   "sample_worsened_fraction": float((gains < 0).mean()),
                   "sample_unchanged_fraction": float((gains == 0).mean())})
    return result


def analyze(frame, seed, output):
    required = {"pair_index", "target_index", "drug_index", "y_true", "y_pred_abs", "y_pred_final"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing prediction columns: {sorted(required - set(frame.columns))}")
    if frame.pair_index.duplicated().any():
        raise ValueError("Duplicate pair_index in predictions")
    targets = []
    for target, group in frame.groupby("target_index", sort=True):
        row = {"seed": seed, "target_index": target, "n_test": len(group), **paired_metrics(group)}
        for column in ("target_id", "n_train_target", "n_train_refs"):
            if column in group:
                if group[column].nunique(dropna=False) != 1:
                    raise ValueError(f"Inconsistent {column} for target {target}")
                row[column] = group[column].iloc[0]
        targets.append(row)
    targets = pd.DataFrame(targets)
    targets.to_csv(output / f"target_metrics_seed{seed}.csv", index=False, float_format="%.6f")
    summary = {"seed": seed, "n_test": len(frame), "n_test_targets": len(targets), **paired_metrics(frame)}
    for metric in ("MSE", "CI", "Spearman"):
        for branch in ("abs", "final"):
            summary[f"macro_target_{branch}_{metric}"] = targets[f"{branch}_{metric}"].mean()
    for metric, gain in (("CI", "GainCI"), ("Spearman", "GainSpearman")):
        valid = targets[gain].notna()
        summary[f"n_targets_with_{metric}"] = int(valid.sum())
        summary[f"target_{metric}_improved_fraction"] = (targets.loc[valid, gain] > 0).mean()
        summary[f"target_{metric}_worsened_fraction"] = (targets.loc[valid, gain] < 0).mean()
    total_pairs = targets.abs_CI_pairs.sum()
    for branch in ("abs", "final"):
        summary[f"micro_target_{branch}_CI"] = (
            (targets[f"{branch}_CI"].fillna(0) * targets.abs_CI_pairs).sum() / total_pairs
            if total_pairs else np.nan)
    return summary


def random_split(n, seed):
    indices = np.random.RandomState(seed).permutation(n)
    return indices[int(0.2 * n):], indices[int(0.1 * n):int(0.2 * n)], indices[:int(0.1 * n)]


def select_checkpoints(folder, seeds):
    pattern = re.compile(r"^stage2_best_final_(?:mse|ci)_seed_(\d+)(?:\(\d+\))?\.pth$")
    found = {seed: [] for seed in seeds}
    for path in sorted(folder.rglob("*.pth")):
        match = pattern.fullmatch(path.name)
        if match and int(match[1]) in found:
            found[int(match[1])].append(path)
    for seed, paths in found.items():
        if len(paths) != 1:
            raise ValueError(f"Seed {seed}: expected exactly one warm/random Stage2 weight, found {len(paths)}: {paths}")
    return {seed: paths[0] for seed, paths in found.items()}


def load_module(path):
    spec = importlib.util.spec_from_file_location("trac_export_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # __main__ is not executed; no training.
    return module


def export(args):
    import torch
    chosen = select_checkpoints(Path(args.checkpoint_dir), args.seeds)
    module = load_module(Path(args.model_file))
    if args.data_dir:
        module.DATA_PATH = str(Path(args.data_dir))
        module.PLM_FEAT_PATH = str(Path(args.data_dir) / "plm_features_SOTA/plm_embeddings_sota_final.pt")
        module.GRAPH_CACHE_PATH = str(Path(args.data_dir) / Path(module.BASE_GRAPH_CACHE_DIR).name / "graphs_processed_maxspeed.pt")
        Path(module.GRAPH_CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        module.AMP_TYPE = torch.float32
    if args.eval_batch_size:
        module.EVAL_BATCH_SIZE = args.eval_batch_size
    data = module.load_data_and_plm()
    drugs, proteins, d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, affinity = data
    graph_data = module.prepare_resident_data(d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, affinity, drugs, proteins)
    targets = p_idx.cpu().numpy()
    with open(Path(module.DATA_PATH) / "drug_smiles.json") as handle:
        drug_ids = np.array(sorted(json.load(handle)))
    with open(Path(module.DATA_PATH) / "protein_seq.json") as handle:
        target_ids = np.array(sorted(json.load(handle)))
    summaries = []
    for seed, checkpoint in chosen.items():
        module.seed_everything(seed)
        train, validation, test = random_split(len(affinity), seed)
        if not len(test):
            raise ValueError("Empty test split")
        refs, valid = module.select_fixed_train_references(train, targets, len(proteins), module.REL_K, seed)
        if not np.isin(refs[valid], train).all():
            raise ValueError("Reference outside TRAIN")
        reference_targets = np.broadcast_to(np.arange(len(proteins))[:, None], refs.shape)
        if not np.array_equal(targets[refs[valid]], reference_targets[valid]):
            raise ValueError("Reference target mismatch")
        model = module.TRAC_DTA_Model().to(module.DEVICE)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval()
        records = []
        counts = np.bincount(targets[train], minlength=len(proteins))
        with torch.inference_mode():
            bank, bank_mask = module.build_reference_bank(model, refs, valid, graph_data, len(proteins))
            for start in range(0, len(test), module.EVAL_BATCH_SIZE):
                pairs = torch.tensor(test[start:start + module.EVAL_BATCH_SIZE], device=module.DEVICE, dtype=torch.long)
                inputs, labels, protein_indices = module.make_inputs(pairs, graph_data)
                mask = bank_mask[protein_indices]
                with torch.amp.autocast("cuda", dtype=module.AMP_TYPE, enabled=torch.cuda.is_available()):
                    out = model(**inputs, ref_valid=mask, external_ref_z=bank[protein_indices], calibration_scale=1.0)
                    reliability = (torch.sigmoid(out[5]) * mask).sum(1) / mask.sum(1).clamp_min(1)
                pair_np = pairs.cpu().numpy()
                p_np, d_np = targets[pair_np], d_idx[pairs.cpu()].cpu().numpy()
                arrays = {"y_true": labels, "y_pred_abs": out[1], "y_pred_final": out[0],
                          "gate": out[6], "delta": out[7], "rel_conf": reliability}
                values = {k: v.float().cpu().numpy() for k, v in arrays.items()}
                batch = pd.DataFrame({"seed": seed, "checkpoint": checkpoint.name,
                    "pair_index": pair_np, "drug_index": d_np, "target_index": p_np,
                    "drug_id": drug_ids[d_np], "target_id": target_ids[p_np], **values,
                    "n_train_target": counts[p_np], "n_train_refs": valid[p_np].sum(1)})
                batch["correction"] = batch.y_pred_final.astype(float) - batch.y_pred_abs.astype(float)
                batch["squared_error_gain"] = (batch.y_true.astype(float) - batch.y_pred_abs.astype(float)) ** 2 - (batch.y_true.astype(float) - batch.y_pred_final.astype(float)) ** 2
                for slot in range(module.REL_K):
                    batch[f"ref_pair_index_{slot}"] = np.where(valid[p_np, slot], refs[p_np, slot], -1)
                if not np.isfinite(batch[["y_true", "y_pred_abs", "y_pred_final", "gate", "delta", "rel_conf"]].to_numpy()).all():
                    raise ValueError(f"Nonfinite inference outputs for seed {seed}")
                if ((batch.n_train_refs == 0) & ((batch.correction != 0) | (batch.gate != 0))).any():
                    raise ValueError("No-reference fallback violated")
                records.append(batch)
        frame = pd.concat(records, ignore_index=True)
        if not np.array_equal(frame.pair_index.to_numpy(), test):
            raise ValueError("Exported sample order differs from TEST")
        frame.to_csv(args.output / f"predictions_seed{seed}.csv", index=False, float_format="%.17g")
        np.savez(args.output / f"split_indices_seed{seed}.npz", train=train, validation=validation, test=test,
                 references=refs, reference_mask=valid)
        summary = analyze(frame, seed, args.output)
        summary["checkpoint"] = checkpoint.name
        summaries.append(summary)
        manifest = {"seed": seed, "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "model_file": str(Path(args.model_file).resolve()),
                    "model_sha256": hashlib.sha256(Path(args.model_file).read_bytes()).hexdigest(),
                    "data_dir": str(Path(module.DATA_PATH).resolve()), "split": "seed-specific random 80/10/10",
                    "device": str(module.DEVICE), "amp_type": str(module.AMP_TYPE), "calibration_scale": 1.0,
                    "eval_batch_size": module.EVAL_BATCH_SIZE, "reference_k": module.REL_K,
                    "n_train": len(train), "n_validation": len(validation), "n_test": len(test),
                    "metrics_ci": "exact all-pair CI, true ties excluded, prediction ties score 0.5"}
        (args.output / f"manifest_seed{seed}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Seed {seed}: ABS MSE={summary['abs_MSE']:.6f}, FINAL MSE={summary['final_MSE']:.6f}, Gain={summary['GainMSE']:+.6f}")
        del model, bank, bank_mask, records
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", default=str(Path(__file__).with_name("trac_dta_model.py")))
    parser.add_argument("--checkpoint-dir", default="kiba_stage2_weights")
    parser.add_argument("--data-dir", help="Defaults to DATA_PATH in the supplied model code")
    parser.add_argument("--output-dir", default="kiba_stage2_analysis")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 8, 222, 430])
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--analyze-only", nargs="+", metavar="PREDICTIONS_CSV", help="Analyze exported predictions without PyTorch or inference")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or (args.eval_batch_size is not None and args.eval_batch_size < 1):
        parser.error("Seeds must be unique and eval batch size must be positive")
    args.output = Path(args.output_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        summaries = []
        for file in args.analyze_only:
            frame = pd.read_csv(file)
            if "seed" not in frame or frame.seed.nunique() != 1:
                raise ValueError(f"Expected one seed column per prediction file: {file}")
            summaries.append(analyze(frame, int(frame.seed.iloc[0]), args.output))
    else:
        summaries = export(args)
    per_seed = pd.DataFrame(summaries)
    if per_seed.seed.duplicated().any():
        raise ValueError("Each seed must appear once in the summary")
    per_seed.to_csv(args.output / "summary_per_seed.csv", index=False, float_format="%.6f")
    aggregated = [{"metric": key, "mean": values.mean(), "std": values.std(ddof=1), "n_seeds": values.count()}
                  for key, values in per_seed.select_dtypes(include="number").items() if key != "seed"]
    pd.DataFrame(aggregated).to_csv(args.output / "summary_mean_std.csv", index=False, float_format="%.6f")
    print(f"Saved predictions and analyses to {args.output.resolve()}")


if __name__ == "__main__":
    main()
