"""Shared exact KIBA sample order, scaffold algorithm and corrected metrics."""
import os
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
SEEDS = [1, 42, 222]
METRICS = ["MSE", "CI", "rm2", "Spearman", "Pearson"]
DATA_PATH = None
OUTPUT_ROOT = None

def load_affinity_table():
    with open(os.path.join(DATA_PATH, "drug_smiles.json")) as f:
        drug_data = json.load(f)
    with open(os.path.join(DATA_PATH, "protein_seq.json")) as f:
        prot_data = json.load(f)
    drug_ids, prot_ids = sorted(drug_data), sorted(prot_data)
    drugs, prots = [drug_data[k] for k in drug_ids], [prot_data[k] for k in prot_ids]
    y = np.loadtxt(os.path.join(DATA_PATH, "Y.txt"))
    if y.shape == (len(prots), len(drugs)):
        y = y.T
    if y.shape != (len(drugs), len(prots)):
        raise ValueError(f"Affinity matrix shape {y.shape} does not match entities")
    if np.isinf(y).any():
        raise ValueError("Y.txt contains infinite affinity values")
    di, pi = np.where(~np.isnan(y))
    aff = y[di, pi].astype(np.float32)
    if not len(aff):
        raise ValueError("No observed affinities")
    return drugs, prots, drug_ids, prot_ids, di, pi, aff

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)

def frequency_scaffold_split(drugs, pair_drug_indices, seed, ratios=(.8,.1,.1)):
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError('Ratios must sum to 1')
    pair_drug_indices=np.asarray(pair_drug_indices,dtype=np.int64)
    if not len(pair_drug_indices) or np.any(pair_drug_indices<0) or np.any(pair_drug_indices>=len(drugs)):
        raise ValueError('Invalid interaction drug indices')
    scaffolds=[]
    for i, smiles in enumerate(drugs):
        mol=Chem.MolFromSmiles(str(smiles))
        if mol is None:
            raise ValueError(f'Invalid SMILES {i}: {smiles}')
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False))
    # Acyclic drugs all share the empty scaffold; keep them in one group.
    groups=defaultdict(list)
    for i,key in enumerate(scaffolds):
        groups[key].append(i)
    pair_counts=np.bincount(pair_drug_indices,minlength=len(drugs))
    group_records=[(key,len(dids),int(pair_counts[dids].sum())) for key,dids in groups.items()]
    group_records=[g for g in group_records if g[2]>0]
    if len(group_records)<3:
        raise ValueError('Need at least three observed Murcko scaffold groups')
    rng=np.random.default_rng(int(seed))
    rng.shuffle(group_records)
    group_records.sort(key=lambda g:-g[1])  # frequency of distinct drugs, not pairs
    weights=np.asarray([g[2] for g in group_records],dtype=np.int64)
    n_pairs=int(weights.sum()); cs=np.cumsum(weights); n=len(group_records)
    cut1=min(range(1,n-1),key=lambda k:(abs(cs[k-1]-ratios[0]*n_pairs),k))
    cut2=min(range(cut1+1,n),key=lambda k:(abs(cs[k-1]-(ratios[0]+ratios[1])*n_pairs),k))
    grouped=[group_records[:cut1],group_records[cut1:cut2],group_records[cut2:]]
    membership={key:part for part,records in zip(('train','val','test'),grouped)
                for key,_,_ in records}
    assigned=np.asarray([membership[scaffolds[d]] for d in pair_drug_indices])
    idxs=tuple(np.where(assigned==part)[0].astype(np.int64)
               for part in ('train','val','test'))
    sc_sets=[{scaffolds[int(d)] for d in np.unique(pair_drug_indices[ids])} for ids in idxs]
    if any(not len(x) for x in idxs):
        raise ValueError('Empty train, val, or test split')
    if any(not sc_sets[a].isdisjoint(sc_sets[b]) for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError('Scaffold leakage between subsets')
    if len(set(np.concatenate(idxs).tolist())) != len(pair_drug_indices):
        raise ValueError('Split does not cover all samples exactly once')
    print(f'[SCAFFOLD] seed={seed}, groups={len(group_records)}; '+ ' '.join(
        f'{part}={len(ids)} ({len(ids)/n_pairs:.2%}), {len(g)} scaffolds'
        for part,ids,g in zip(('train','val','test'),idxs,sc_sets)))
    return idxs,scaffolds,group_records,sc_sets

def prepare_scaffold_splits(seeds):
    drugs, prots, drug_ids, prot_ids, di, pi, aff = load_affinity_table()
    entity_content = {"drug_ids": drug_ids, "protein_ids": prot_ids,
                      "drugs": drugs, "proteins": prots}
    digest = hashlib.sha256(json.dumps(entity_content, sort_keys=True).encode())
    for values, dtype in ((di, "<i8"), (pi, "<i8"), (aff, "<f4")):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    sample_hash = digest.hexdigest()
    split_dir = Path(OUTPUT_ROOT) / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": "KIBA", "affinity_unit": "raw_KIBA_score",
                "sample_sha256": sample_hash, "n_pairs": len(aff),
                "drug_ids": drug_ids, "protein_ids": prot_ids,
                "ordering": "sorted JSON keys; Y rows=drugs, columns=proteins",
                "rdkit_version": rdBase.rdkitVersion,
                "method": "frequency_ordered_nonchiral_Murcko_v1",
                "ratio_targets": [0.8, 0.1, 0.1], "seeds": list(seeds)}
    manifest_path = split_dir / "dataset_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Dataset/protocol changed. Use a new --output-dir.")
    write_json(manifest_path, manifest)
    pd.DataFrame({"drug_index": np.arange(len(drugs)), "drug_id": drug_ids,
                  "SMILES": drugs}).to_csv(split_dir / "drug_entities.csv", index=False)
    pd.DataFrame({"protein_index": np.arange(len(prots)), "protein_id": prot_ids}).to_csv(
        split_dir / "protein_entities.csv", index=False)
    metadata = {}
    for seed in seeds:
        (tr, val, te), keys, ordered, sets = frequency_scaffold_split(drugs, di, seed)
        paths = dict(train=tr, val=val, test=te)
        split_path = split_dir / f"split_seed_{seed}.npz"
        if split_path.exists():
            with np.load(split_path) as old:
                if any(not np.array_equal(old[k], v) for k, v in paths.items()):
                    raise RuntimeError("Saved split differs. Use a new --output-dir.")
        np.savez_compressed(split_path, **paths)
        # Same split hash layout as the supplied scaffold_partition.py.
        split_hash = hashlib.sha256(np.concatenate((tr, val, te)).astype("<i8").tobytes()).hexdigest()
        member = np.full(len(drugs), "unused", dtype=object)
        for part, ids in paths.items():
            member[np.unique(di[ids])] = part
        frame = pd.DataFrame({"drug_index": np.arange(len(drugs)), "drug_id": drug_ids,
                              "SMILES": drugs, "murcko_scaffold": keys, "split": member})
        frame.to_csv(split_dir / f"drug_scaffold_seed_{seed}.csv", index=False)
        key_to_part = {key: part for part, sc_set in zip(paths, sets) for key in sc_set}
        pd.DataFrame(ordered, columns=["scaffold", "drug_frequency", "interaction_count"]).assign(
            split=[key_to_part[k] for k, _, _ in ordered]).to_csv(
                split_dir / f"scaffold_frequency_seed_{seed}.csv", index=False)
        info = {"seed": seed, "sample_sha256": sample_hash, "split_sha256": split_hash,
                "subsets": {part: {"pairs": len(ids), "fraction": len(ids) / len(aff),
                                   "drugs": len(np.unique(di[ids])),
                                   "proteins": len(np.unique(pi[ids])), "scaffolds": len(sc_set)}
                            for (part, ids), sc_set in zip(paths.items(), sets)}}
        write_json(split_dir / f"split_audit_seed_{seed}.json", info)
        metadata[seed] = info
    return metadata

def fast_concordance_index_vectorized(y_true, y_pred, max_pairs=None):
    """Exact CI: true-value ties excluded, prediction ties receive 0.5 credit.

    Fenwick counts use O(n) memory and O(n log n) time; no pair subsampling.
    """
    del max_pairs
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y.size != p.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid metric inputs")
    order = np.argsort(y, kind="stable")
    y = y[order]
    ranks = np.searchsorted(np.unique(p), p[order]) + 1
    tree = np.zeros(int(ranks.max()) + 1, dtype=np.int64) if len(ranks) else np.zeros(1, dtype=np.int64)
    def prefix(i):
        total = 0
        while i > 0:
            total += int(tree[i])
            i -= i & -i
        return total
    wins, pairs, start = 0.0, 0, 0
    while start < len(y):
        end = start + 1
        while end < len(y) and y[end] == y[start]:
            end += 1
        # Query the whole true-tie group before inserting any of its members.
        for rank in ranks[start:end]:
            lower = prefix(int(rank) - 1)
            equal = prefix(int(rank)) - lower
            wins += lower + 0.5 * equal
        pairs += start * (end - start)
        for rank in ranks[start:end]:
            i = int(rank)
            while i < len(tree):
                tree[i] += 1
                i += i & -i
        start = end
    return float(wins / pairs) if pairs else 0.0

def calculate_rm2(y_true, y_pred):
    """Single-direction Roy rm2, with observed y regressed on k * predicted y."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y.size != p.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid metric inputs")
    ss = float(np.sum((y - y.mean()) ** 2)) if y.size else 0.0
    pp = float(np.dot(p, p))
    if y.size < 2 or ss == 0 or pp == 0 or np.ptp(p) == 0:
        return float("nan")
    r_squared = float(pearsonr(y, p)[0]) ** 2
    k = float(np.dot(y, p) / pp)
    r0_squared = 1.0 - float(np.sum((y - k * p) ** 2) / ss)
    return float(r_squared * (1.0 - np.sqrt(abs(r_squared - r0_squared))))

def configure(data_path, ours_dir):
    global DATA_PATH, OUTPUT_ROOT
    DATA_PATH, OUTPUT_ROOT = str(Path(data_path).resolve()), str(Path(ours_dir).resolve())


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if len(y) != len(pred) or not len(y) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    return dict(MSE=float(np.mean((y-pred)**2)), CI=fast_concordance_index_vectorized(y,pred),
                rm2=calculate_rm2(y,pred), Spearman=float(spearmanr(y,pred)[0]),
                Pearson=float(pearsonr(y,pred)[0]))


def check_predictions(frame, seed, data_path, ours_dir, prediction_column):
    configure(data_path, ours_dir)
    _, _, _, _, di, pi, y = load_affinity_table()
    with np.load(Path(ours_dir)/"splits"/f"split_seed_{seed}.npz") as f:
        expected = f["test"]
    if not np.array_equal(frame.pair_index.to_numpy(), expected):
        raise RuntimeError(f"seed={seed}: test pair indices/order differ")
    if not np.array_equal(frame.drug_index.to_numpy(), di[expected]) or not np.array_equal(frame.protein_index.to_numpy(), pi[expected]):
        raise RuntimeError("Prediction entity mapping differs from shared split")
    if not np.allclose(frame.y_true, y[expected], rtol=0, atol=1e-6):
        raise RuntimeError("Prediction labels differ from raw KIBA labels")
    return metrics(frame.y_true.to_numpy(), frame[prediction_column].to_numpy())


def comparison(data_path, output):
    output=Path(output)
    records=[]
    for model in ["LightDTA", "Ours"]:
        for seed in SEEDS:
            directory = output/("lightdta" if model=="LightDTA" else "ours")/f"seed_{seed}"
            frame=pd.read_csv(directory/f"test_predictions_seed_{seed}.csv")
            values=check_predictions(frame,seed,data_path,output/"ours",
                                     "y_pred" if model=="LightDTA" else "y_pred_final")
            records.append(dict(model=model,seed=seed,**values))
    per_seed=pd.DataFrame(records)
    per_seed.to_csv(output/"comparison_per_seed.csv",index=False)
    summary=[]
    for model in ["LightDTA","Ours"]:
        selected=per_seed[per_seed.model==model]
        for metric in METRICS:
            summary.append(dict(model=model,metric=metric,mean=float(selected[metric].mean()),
                                std=float(selected[metric].std(ddof=1)),n=int(selected[metric].count())))
    table=pd.DataFrame(summary)
    table.to_csv(output/"comparison_mean_std.csv",index=False)
    print("\n[FINAL COMPARISON] Same raw KIBA labels and identical test records, sample SD")
    for model in ["LightDTA","Ours"]:
        print(model+": "+" | ".join(f"{r.metric} {r.mean:.6f} ± {r.std:.6f} (n={r.n})"
              for r in table[table.model==model].itertuples()))
    return per_seed,table
