"""TRAC-DTA KIBA frequency-ordered Bemis--Murcko scaffold evaluation.

Based on the user's trac_dta_v31_tcmf_tapc_rm2 (1)(7).py.
Standalone: no import of the original model script or scaffold_partition needed.

Run from . (with the original training environment active):
    python trac_dta_kiba_scaffold_3seeds.py
Audit splits without PLM loading or training:
    python trac_dta_kiba_scaffold_3seeds.py --split-only
Optional paths / seeds:
    python trac_dta_kiba_scaffold_3seeds.py --data-path Data/KIBA \
        --output-dir results/TRAC_DTA_KIBA_scaffold_1_42_222

Protocol:
- Fixed seeds 1, 42, 222, run sequentially in one process, not 3 GPU jobs.
- Same frequency scaffold algorithm as the supplied ECHO-DTA / GraphDTA code:
  group by nonchiral Murcko scaffold; descending number of distinct drugs;
  seed-shuffled ties; whole-group cutoffs nearest 80%/90% of interactions.
  Ratios are approximate; identical scaffolds never cross subsets. All acyclic
  molecules share the empty scaffold. Test proteins may occur in training.
- Original sorted drug/protein ID order is retained: Y.txt must use that order
  (or its transpose). KIBA labels remain RAW KIBA scores, with NO pKd conversion
  and NO label standardization, as in the original model.
- Original model, losses, Stage-1/Stage-2 hyperparameters and validation-based
  checkpoint rules retained. Stage 2 starts from Stage-1 best validation CI.
  Primary report: Stage-2 best validation MSE; best validation CI is a separate
  secondary report. Do not select between them using test scores.
- References for validation/test come from TRAIN only. No mid-training test
  monitoring. Test predictions for ABS/FINAL are saved in input sample order.
- rm2 uses Pearson r squared, not sklearn predictive R2. CI is exact and uses
  O(n) memory. Metrics are float64; undefined correlation/rm2 is NaN.
- Splits, ordered entity IDs, sample/split SHA256, feature-file SHA256, config,
  train-only reference IDs, selected epochs, and predictions are saved.
- Graphs are built once into this experiment's own cache, not an unaudited old
  cache. Re-running the SAME command skips completed seeds after config checks;
  an interrupted seed restarts training from Stage 1 (no optimizer resume).

Key outputs under --output-dir:
    metrics_per_seed.csv / metrics_mean_std.csv (sample SD, ddof=1)
    splits/split_seed_<seed>.npz / drug_scaffold_seed_<seed>.csv
    seed_<seed>/test_predictions_seed_<seed>.csv        # PRIMARY Best-MSE
    seed_<seed>/test_predictions_best_ci_seed_<seed>.csv # secondary Best-CI
    seed_<seed>/test_metrics_seed_<seed>.json / run_metadata.json

Requires the original PyTorch/scipy/pandas/networkx/RDKit/tqdm environment and
Data/KIBA/{drug_smiles.json,protein_seq.json,Y.txt,plm_features_SOTA/
plm_embeddings_sota_final.pt}. GPU training is intended for the user's RTX 4090.
"""

# TRAC-DTA V3.1-TCMF-TAPC: Target-Conditioned Modality Fusion + Affinity Prototype Calibration
# -----------------------------------------------------------------------------
# Designed from hybrid_ccl_dti_max_speed_fixed.py while deliberately removing
# the previously published DCR / InteractivePooling / AdaptiveGatedFusion path.
#
# New path:
#   Graph + PLM -> simple entity fusion -> pair encoder -> absolute prediction
#                                                |
#                                                +-> target-conditioned relation
#                                                    -> reliability weighting
#                                                    -> relational calibration
#
# Training uses target-grouped batches. Every train interaction is used once per
# epoch; the sampler only changes batch organization so same-target relations
# are available without O(N^2) all-pair enumeration.
#
# In validation/test, relational references come ONLY from the TRAIN split.
# Their labels are NOT fed into the model; they are only used as feature refs.
# This keeps evaluation comparable to standard DTA prediction and avoids leakage.

import os
import argparse
import hashlib
from pathlib import Path

import gc
import json
import random
import sys
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
import networkx as nx

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import autocast, GradScaler

from sklearn.metrics import r2_score
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold


# =============================================================================
# 1. Performance environment
# =============================================================================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


# =============================================================================
# 2. Experiment configuration
# =============================================================================
DATA_PATH = "Data/KIBA/"
PLM_FEAT_PATH = os.path.join(DATA_PATH, "plm_features_SOTA", "plm_embeddings_sota_final.pt")

# Dedicated experiment paths are set by main(); old checkpoints/caches are untouched.
GRAPH_CACHE_PATH = None
RUN_CACHE_DIR = None

# ----- data / feature dimensions (same as baseline) -----
PLM_DRUG_DIM = 768
PLM_PROT_DIM = 2560
SMILES_MAX_LEN = 512
PROT_MAX_LEN = 1024
DRUG_FEAT_DIM_RAW = 78
PROT_FEAT_DIM_RAW = 21

# ----- backbone dimensions (same scale as baseline) -----
GNN_HID = 512
GNN_OUT = 512
DROPOUT = 0.25

# ----- new relational dimensions -----
PAIR_DIM = 512
# TAPC: target-conditioned affinity prototype positioning (Stage 1 only).
TAPC_NUM_PROTOTYPES = 8
TAPC_PROTO_DIM = 128
REL_DIM = 128
REL_HIDDEN = 256
REL_K = 4                 # each anchor uses only 4 same-target references
TARGET_GROUP_SIZE = 8     # 8 interactions / target chunk in a training batch
DELTA_SCALE = 0.10          # small residual correction; no hard tanh saturation
ALPHA_DELTA_REG = 0.01    # prefer no correction unless relation evidence helps
RELIABILITY_TAU = 1.0
CAL_WARMUP_EPOCHS = 10
CAL_RAMP_EPOCHS = 10

# ----- V3 two-stage training hyperparameters -----
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 128

# Stage 1: learn a strong standalone absolute affinity predictor.
STAGE1_EPOCHS = 200
STAGE1_PATIENCE = 60
STAGE1_MAX_LR = 1.8e-4

# Stage 2: freeze Stage-1 absolute predictor and learn only target-conditioned
# relational residual correction.
STAGE2_EPOCHS = 60
STAGE2_PATIENCE = 20
STAGE2_MAX_LR = 1e-4

WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
ONECYCLE_PCT_START = 0.30

# Stage-1 objective: the original absolute-learning objective only.
STAGE1_ALPHA_MSE = 1.0
STAGE1_ALPHA_RANK = 0.5
STAGE1_ALPHA_CL = 0.05

# Stage-2 objective: explicit residual learning + relational supervision.
# No AbsMSE, Rank or SupCon is used in Stage 2 because the absolute backbone
# is frozen and its prediction cannot drift.
STAGE2_ALPHA_RESIDUAL = 1.0
STAGE2_ALPHA_DIRECTION = 0.10
STAGE2_ALPHA_RELIABILITY = 0.05
STAGE2_ALPHA_FINAL_RANK = 0.05   # error-aware final ranking; small weight to protect residual regression
ERROR_AWARE_MARGIN = 0.10       # focus on ABS misordered / low-margin same-target pairs

# ----- compile -----
ENABLE_COMPILE = True
COMPILE_MODE = "default"
COMPILE_DYNAMIC = True
COMPILE_FULLGRAPH = False

# Fixed split/training seeds, executed in this order.
SEEDS = [1, 42, 222]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BINARY_THRESHOLD = 12.1
_SOFTMAX_NEG_INF = -1e4

try:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        AMP_TYPE = torch.bfloat16
        USE_SCALER = False
        print("[INFO] Acceleration: bfloat16 enabled (No Scaler).")
    else:
        AMP_TYPE = torch.float16
        USE_SCALER = True
        print("[INFO] Acceleration: float16 enabled (With Scaler).")
except Exception:
    AMP_TYPE = torch.float16
    USE_SCALER = True


# =============================================================================
# 3. Reproducibility / data loading
# =============================================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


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


def load_data_and_plm():
    drugs, prots, drug_ids, prot_ids, drug_indices, prot_indices, aff_values = load_affinity_table()

    if not os.path.exists(PLM_FEAT_PATH):
        sys.exit(f"[FATAL] PLM features not found: {PLM_FEAT_PATH}")

    plm_data = torch.load(PLM_FEAT_PATH, map_location="cpu")
    d_id2idx = plm_data["drug_id2idx"]
    p_id2idx = plm_data["prot_id2idx"]

    d_gather_idx = torch.tensor([d_id2idx[k] for k in drug_ids], dtype=torch.long)
    p_gather_idx = torch.tensor([p_id2idx[k] for k in prot_ids], dtype=torch.long)

    raw_d_feat = plm_data["drug_feats"].float()
    raw_p_feat = plm_data["prot_feats"].float()
    raw_d_mask = plm_data["drug_masks"].float()
    raw_p_mask = plm_data["prot_masks"].float()

    d_feat = raw_d_feat[d_gather_idx]
    d_mask = raw_d_mask[d_gather_idx]
    p_feat = raw_p_feat[p_gather_idx]
    p_mask = raw_p_mask[p_gather_idx]

    if d_feat.shape[1] > SMILES_MAX_LEN:
        d_feat = d_feat[:, :SMILES_MAX_LEN]
        d_mask = d_mask[:, :SMILES_MAX_LEN]
    if p_feat.shape[1] > PROT_MAX_LEN:
        p_feat = p_feat[:, :PROT_MAX_LEN]
        p_mask = p_mask[:, :PROT_MAX_LEN]

    return (
        drugs,
        prots,
        torch.nan_to_num(d_feat),
        d_mask,
        torch.nan_to_num(p_feat),
        p_mask,
        torch.tensor(drug_indices, dtype=torch.long),
        torch.tensor(prot_indices, dtype=torch.long),
        torch.tensor(aff_values, dtype=torch.float32),
    )


# =============================================================================
# 4. Graph helpers -- intentionally kept compatible with the baseline cache
# =============================================================================
def one_hot_embedding(value, options):
    embedding = [0] * (len(options) + 1)
    index = options.index(value) if value in options else -1
    if index >= 0:
        embedding[index] = 1
    return embedding


def get_atom_features(atom):
    possible_atoms = ["C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "H"]
    atom_type = one_hot_embedding(atom.GetSymbol(), possible_atoms)
    possible_degrees = list(range(11))
    degree = one_hot_embedding(atom.GetTotalDegree(), possible_degrees)
    possible_implicit_valence = list(range(7))
    implicit_valence = one_hot_embedding(atom.GetImplicitValence(), possible_implicit_valence)
    aromatic = [1] if atom.GetIsAromatic() else [0]
    feat = np.array(atom_type + degree + implicit_valence + aromatic, dtype=np.float32)
    pad_len = DRUG_FEAT_DIM_RAW - feat.shape[0]
    if pad_len > 0:
        feat = np.concatenate([feat, np.zeros(pad_len, dtype=np.float32)])
    else:
        feat = feat[:DRUG_FEAT_DIM_RAW]
    return feat


def get_residue_features(residue_char):
    aa_list = list("ACDEFGHIKLMNPQRSTVWY")
    aa_map = {aa: i for i, aa in enumerate(aa_list)}
    idx = aa_map.get(residue_char.upper(), -1)
    feat = np.zeros(PROT_FEAT_DIM_RAW, dtype=np.float32)
    if 0 <= idx < PROT_FEAT_DIM_RAW:
        feat[idx] = 1.0
    return feat


def build_drug_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return nx.Graph()
    g = nx.Graph()
    for atom in mol.GetAtoms():
        g.add_node(atom.GetIdx(), feat=get_atom_features(atom))
    for bond in mol.GetBonds():
        g.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return g


def build_prot_graph(seq):
    g = nx.Graph()
    seq = seq[:PROT_MAX_LEN]
    for i, aa in enumerate(seq):
        g.add_node(i, feat=get_residue_features(aa))
    for i in range(len(seq) - 1):
        g.add_edge(i, i + 1)
    return g


def process_graph(G):
    n = G.number_of_nodes()
    if n == 0:
        return None, None
    x = np.array([G.nodes[node]["feat"] for node in sorted(G.nodes())], dtype=np.float32)
    A = np.asarray(nx.adjacency_matrix(G).todense(), dtype=np.int8)
    return x, A


def prepad_graphs(graphs, feat_dim):
    max_nodes = 0
    valid = []
    for x, A in graphs:
        if x is None:
            x = np.zeros((1, feat_dim), dtype=np.float32)
            A = np.eye(1, dtype=np.int8)
        max_nodes = max(max_nodes, x.shape[0])
        valid.append((x, A))

    num = len(valid)
    X_t = torch.zeros((num, max_nodes, feat_dim), dtype=torch.float32)
    A_t = torch.zeros((num, max_nodes, max_nodes), dtype=torch.int8)
    M_t = torch.zeros((num, max_nodes), dtype=torch.float32)
    A_norm_t = torch.zeros((num, max_nodes, max_nodes), dtype=torch.float16)

    for i, (x, A) in enumerate(tqdm(valid, desc="Padding", leave=False)):
        n = x.shape[0]
        X_t[i, :n, :] = torch.from_numpy(x)
        A_t[i, :n, :n] = torch.from_numpy(A)
        M_t[i, :n] = 1.0
        if n > 0:
            A_float = A.astype(np.float32)
            A_mat = torch.from_numpy(A_float) + torch.eye(n, dtype=torch.float32)
            deg = A_mat.sum(1)
            deg_inv_sqrt = torch.pow(deg, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            D = torch.diag(deg_inv_sqrt)
            A_norm = D.mm(A_mat).mm(D)
            A_norm_t[i, :n, :n] = A_norm.to(torch.float16)
    return X_t, A_t, M_t, A_norm_t


# =============================================================================
# 5. Target-grouped training sampler
# =============================================================================
class TargetGroupedBatchSampler:
    """
    Target-aware packing without changing the effective epoch size.

    Each training interaction appears exactly once per epoch. Same-target chunks
    (<= group_size) are kept contiguous, but batches are packed by SAMPLE COUNT
    rather than by a fixed number of chunks. Therefore batches stay close to
    BATCH_SIZE and optimizer steps remain comparable to the original baseline.
    """
    def __init__(self, train_indices, prot_indices_cpu, batch_size, group_size, seed):
        self.train_indices = np.asarray(train_indices, dtype=np.int64)
        self.prot_indices = np.asarray(prot_indices_cpu, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.by_target = defaultdict(list)
        for pair_idx in self.train_indices:
            self.by_target[int(self.prot_indices[pair_idx])].append(int(pair_idx))
        # Conservative upper bound; actual iter_epoch packing is deterministic in count.
        self._num_batches = math.ceil(len(self.train_indices) / max(1, self.batch_size - self.group_size + 1))

    def _make_batches(self, epoch):
        rng = np.random.default_rng(self.seed + 1009 * int(epoch))
        groups = []
        keys = list(self.by_target.keys())
        rng.shuffle(keys)
        for target in keys:
            ids = np.asarray(self.by_target[target], dtype=np.int64).copy()
            rng.shuffle(ids)
            chunks = [ids[i:i+self.group_size].tolist() for i in range(0, len(ids), self.group_size)]
            if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) >= 3:
                chunks[-1].insert(0, chunks[-2].pop())
            groups.extend(chunks)
        rng.shuffle(groups)

        # Flatten target-homogeneous chunks, then slice by exact sample count.
        # A chunk can be split only at a batch boundary (at most group_size-1 samples),
        # which is a small price for preserving the baseline optimizer-step count.
        ordered = [idx for g in groups for idx in g]
        return [
            np.asarray(ordered[i:i + self.batch_size], dtype=np.int64)
            for i in range(0, len(ordered), self.batch_size)
        ]

    def __len__(self):
        return math.ceil(len(self.train_indices) / self.batch_size)

    def iter_epoch(self, epoch):
        yield from self._make_batches(epoch)


@torch.no_grad()
def build_inbatch_reference_indices(target_ids, k):
    """Select up to K random same-target references for every anchor."""
    B = int(target_ids.numel())
    if B == 0:
        raise ValueError("Empty training batch")

    same = target_ids[:, None].eq(target_ids[None, :])
    same.fill_diagonal_(False)

    kk = min(int(k), max(B - 1, 1))
    scores = torch.rand((B, B), device=target_ids.device, dtype=torch.float32)
    scores = scores.masked_fill(~same, -1.0)
    top_values, top_idx = torch.topk(scores, k=kk, dim=1)
    valid = top_values >= 0.0

    if kk < k:
        pad_n = k - kk
        top_idx = torch.cat(
            [top_idx, torch.zeros((B, pad_n), device=target_ids.device, dtype=torch.long)], dim=1
        )
        valid = torch.cat(
            [valid, torch.zeros((B, pad_n), device=target_ids.device, dtype=torch.bool)], dim=1
        )

    return top_idx[:, :k], valid[:, :k]


def select_fixed_train_references(train_indices, prot_indices_cpu, num_proteins, k, seed):
    """
    Select fixed feature references from TRAIN only. Selection is label-free.
    Returned arrays are CPU numpy arrays of shape [num_proteins, k].
    """
    rng = np.random.default_rng(seed + 7919)
    by_target = defaultdict(list)
    prot_np = np.asarray(prot_indices_cpu, dtype=np.int64)

    for pair_idx in np.asarray(train_indices, dtype=np.int64):
        by_target[int(prot_np[pair_idx])].append(int(pair_idx))

    refs = np.zeros((num_proteins, k), dtype=np.int64)
    mask = np.zeros((num_proteins, k), dtype=np.bool_)

    for p in range(num_proteins):
        ids = np.asarray(by_target.get(p, []), dtype=np.int64)
        if ids.size == 0:
            continue
        take = min(k, ids.size)
        choice = rng.choice(ids, size=take, replace=False)
        refs[p, :take] = choice
        mask[p, :take] = True

    return refs, mask


# =============================================================================
# 6. Backbone components
# =============================================================================
class RobustProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        bottleneck = 256
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, bottleneck),
            nn.GELU(),
            nn.LayerNorm(bottleneck),
            nn.Dropout(DROPOUT),
            nn.Linear(bottleneck, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.proj(x)


class GINLayer(nn.Module):
    def __init__(self, ind, outd):
        super().__init__()
        self.ind = ind
        self.outd = outd
        self.mlp = nn.Sequential(
            nn.Linear(ind, outd),
            nn.LayerNorm(outd),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(outd, outd),
            nn.LayerNorm(outd),
            nn.GELU(),
        )
        self.eps = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, adj_norm, node_mask):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        mask = node_mask.unsqueeze(-1)
        x = x * mask
        neigh = torch.matmul(adj_norm, x)
        out = neigh + self.eps * x
        B, N, C = out.shape
        out = self.mlp(out.reshape(-1, C)).reshape(B, N, -1)
        if self.ind == self.outd:
            out = out + x
        return out * mask


class GATLayer(nn.Module):
    def __init__(self, ind, outd, dropout=DROPOUT, alpha=0.2):
        super().__init__()
        self.fc = nn.Linear(ind, outd, bias=False)
        self.attn_l = nn.Linear(outd, 1, bias=False)
        self.attn_r = nn.Linear(outd, 1, bias=False)
        self.leaky = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(outd)
        self.use_residual = ind == outd

    def forward(self, x, adj_bool, node_mask):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        mask = node_mask.unsqueeze(-1)
        x = x * mask
        h = self.fc(x)
        e_l = self.attn_l(h)
        e_r = self.attn_r(h).permute(0, 2, 1)
        e = self.leaky(e_l + e_r)

        node_pair_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
        allowed = (adj_bool > 0) & node_pair_mask.bool()
        e_masked = e.masked_fill(~allowed, _SOFTMAX_NEG_INF)

        attention = F.softmax(e_masked, dim=-1)
        attention = torch.nan_to_num(attention, nan=0.0)
        out = torch.matmul(self.dropout(attention), h)
        if self.use_residual:
            out = out + x
        return self.norm(out * mask)


class GIN_GAT_Encoder(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.gin1 = GINLayer(in_dim, hid_dim)
        self.gin2 = GINLayer(hid_dim, hid_dim)
        self.gat = GATLayer(hid_dim, out_dim)

    def forward(self, x, adj_norm, adj_bool, node_mask):
        x = self.gin1(x, adj_norm, node_mask)
        x = self.gin2(x, adj_norm, node_mask)
        x = self.gat(x, adj_bool, node_mask)
        return F.elu(x)


class AttentionPooling(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        hidden = max(8, in_dim // 2)
        self.attn = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask=None):
        scores = self.attn(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, _SOFTMAX_NEG_INF)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        if mask is not None:
            weights = weights * mask.unsqueeze(-1)
        return torch.sum(x * weights, dim=1)


class InteractivePooling(nn.Module):
    """Light cross-modal pooling retained to keep the absolute backbone strong.
    DCR and the old AdaptiveGatedFusion remain removed.
    """
    def __init__(self, dim):
        super().__init__()
        self.W_self = nn.Linear(dim, dim)
        self.W_ctx = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, x_self, x_context_global, mask=None):
        h = torch.tanh(self.W_self(x_self) + self.W_ctx(x_context_global).unsqueeze(1))
        scores = self.v(h).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, _SOFTMAX_NEG_INF)
        w = F.softmax(scores, dim=1).unsqueeze(-1)
        if mask is not None:
            w = w * mask.unsqueeze(-1)
        return torch.sum(x_self * w, dim=1)


class TargetConditionedModalityFusion(nn.Module):
    """
    Target-Conditioned Modality Fusion (TCMF).

    Fuses an entity's PLM and graph vectors while using the opposite entity's
    PLM+graph context to decide which modality is more informative for the
    current drug-target pair. This is sample-local and has no batch-wise DCR.

    The context is explicitly multimodal: [context_plm, context_graph].
    Hence drug fusion sees BOTH protein PLM and protein graph information, and
    protein fusion sees BOTH drug PLM and drug graph information.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.context_net = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.5),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.plm_norm = nn.LayerNorm(dim)
        self.graph_norm = nn.LayerNorm(dim)
        self.ctx_norm = nn.LayerNorm(dim)
        self.plm_score = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        self.graph_score = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        self.interaction = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(dim, dim)
        )
        self.alpha_inter = nn.Parameter(torch.tensor(0.0))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, plm_vec, graph_vec, context_plm, context_graph):
        ctx = self.context_net(torch.cat([context_plm, context_graph], dim=-1))
        p = self.plm_norm(plm_vec)
        g = self.graph_norm(graph_vec)
        c = self.ctx_norm(ctx)

        score_p = self.plm_score(torch.cat([p, c], dim=-1))
        score_g = self.graph_score(torch.cat([g, c], dim=-1))
        weights = F.softmax(torch.cat([score_p, score_g], dim=-1), dim=-1)
        fused = weights[:, :1] * plm_vec + weights[:, 1:] * graph_vec

        # Cross-modal agreement term. Zero-initialized residual scale keeps the
        # first optimization steps conservative instead of forcing a new branch.
        inter = self.interaction(p * g)
        fused = fused + torch.tanh(self.alpha_inter) * inter
        return self.out_norm(fused)


class TargetConditionedAffinityPrototypeCalibration(nn.Module):
    """Target-Conditioned Affinity Prototype Calibration (TAPC).

    TCMF answers which PLM/graph modality should be trusted for this D-P pair.
    TAPC answers where the resulting pair representation lies relative to a small,
    stable set of target-conditioned affinity prototypes.

    Unlike DCR, this module performs NO sample-to-sample / batch-wise attention.
    For a fixed (drug, protein) input its prototype context is independent of the
    other samples in the mini-batch.

    The residual scale eta is initialized at zero. Because no LayerNorm is applied
    after the residual addition, TAPC is an exact identity mapping at initialization.
    """
    def __init__(self, pair_dim, target_dim, num_prototypes=8, proto_dim=128):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.proto_dim = proto_dim

        # Global affinity anchors. The current protein conditions these anchors
        # before the D-P pair is positioned against them.
        self.prototypes = nn.Parameter(torch.empty(num_prototypes, proto_dim))
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)

        self.pair_norm = nn.LayerNorm(pair_dim)
        self.target_norm = nn.LayerNorm(target_dim)
        self.query = nn.Linear(pair_dim, proto_dim, bias=False)
        self.key = nn.Linear(proto_dim, proto_dim, bias=False)

        # Protein-conditioned FiLM parameters for the prototype bank.
        self.target_condition = nn.Sequential(
            nn.Linear(target_dim, proto_dim * 2),
            nn.GELU(),
            nn.Linear(proto_dim * 2, proto_dim * 2),
        )

        self.context_to_pair = nn.Sequential(
            nn.LayerNorm(proto_dim),
            nn.Linear(proto_dim, pair_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.5),
            nn.Linear(pair_dim, pair_dim),
        )
        self.calibration = nn.Sequential(
            nn.LayerNorm(pair_dim * 2),
            nn.Linear(pair_dim * 2, pair_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.5),
            nn.Linear(pair_dim, pair_dim),
        )
        self.eta = nn.Parameter(torch.tensor(0.0))

    def forward(self, pair_z, target_z):
        # pair_z: [B, pair_dim], target_z: [B, target_dim]
        q = self.query(self.pair_norm(pair_z))                       # [B, R]
        gamma, beta = self.target_condition(self.target_norm(target_z)).chunk(2, dim=-1)
        gamma = torch.tanh(gamma)
        beta = torch.tanh(beta)

        base = self.prototypes.unsqueeze(0)                          # [1, M, R]
        conditioned = (1.0 + gamma.unsqueeze(1)) * base + beta.unsqueeze(1)
        k = self.key(conditioned)                                    # [B, M, R]
        scores = (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(self.proto_dim)
        weights = F.softmax(scores, dim=-1)                          # [B, M]
        proto_context = (weights.unsqueeze(-1) * conditioned).sum(dim=1)

        ctx = self.context_to_pair(proto_context)
        delta = self.calibration(torch.cat([pair_z, ctx], dim=-1))
        refined = pair_z + torch.tanh(self.eta) * delta
        return refined


class InteractionAwareGatedFusion(nn.Module):
    """Pair fusion over [D, P, D*P, |D-P|] with a learned residual gate."""
    def __init__(self, dim, out_dim):
        super().__init__()
        in_dim = dim * 4
        self.pre = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(DROPOUT)
        )
        self.gate = nn.Sequential(nn.Linear(in_dim, out_dim), nn.Sigmoid())
        self.skip = nn.Linear(dim * 2, out_dim)
        self.out = nn.Sequential(nn.Linear(out_dim, out_dim), nn.GELU(), nn.LayerNorm(out_dim))

    def forward(self, drug_vec, prot_vec):
        interaction = torch.cat([drug_vec, prot_vec, drug_vec * prot_vec, torch.abs(drug_vec - prot_vec)], dim=-1)
        h = self.pre(interaction)
        g = self.gate(interaction)
        fused = g * h + (1.0 - g) * self.skip(torch.cat([drug_vec, prot_vec], dim=-1))
        return self.out(fused)


# =============================================================================
# 7. Relational modules
# =============================================================================
class TargetConditionedRelationEncoder(nn.Module):
    """
    Explicitly represents R_ij^P rather than using ranking only at loss level.
    Input for each anchor/reference pair:
      [z_i, z_j, z_i-z_j, |z_i-z_j|, z_i*z_j, z_P]
    """

    def __init__(self, pair_dim, target_dim, hidden_dim, rel_dim):
        super().__init__()
        in_dim = pair_dim * 5 + target_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim, rel_dim),
            nn.LayerNorm(rel_dim),
            nn.GELU(),
        )

    def forward(self, anchor_z, ref_z, target_z):
        # anchor_z: [B, D], ref_z: [B, K, D], target_z: [B, T]
        K = ref_z.size(1)
        a = anchor_z.unsqueeze(1).expand(-1, K, -1)
        t = target_z.unsqueeze(1).expand(-1, K, -1)
        x = torch.cat(
            [a, ref_z, a - ref_z, torch.abs(a - ref_z), a * ref_z, t],
            dim=-1,
        )
        return self.net(x)


class RelationalHeads(nn.Module):
    def __init__(self, rel_dim):
        super().__init__()
        hidden = max(64, rel_dim // 2)
        self.direction = nn.Sequential(
            nn.Linear(rel_dim, hidden), nn.GELU(), nn.Dropout(DROPOUT * 0.5), nn.Linear(hidden, 1)
        )
        self.reliability = nn.Sequential(
            nn.Linear(rel_dim, hidden), nn.GELU(), nn.Dropout(DROPOUT * 0.5), nn.Linear(hidden, 1)
        )

    def forward(self, rel_z):
        direction_logits = self.direction(rel_z).squeeze(-1)
        reliability_logits = self.reliability(rel_z).squeeze(-1)
        return direction_logits, reliability_logits


class RelationalCalibration(nn.Module):
    """Reliability-aware small residual corrector.

    The relation branch is intentionally conservative:
      y_final = y_abs + cal_scale * gate * delta
      gate = relation_confidence * learned_gate
    There is no tanh hard bound, which avoids the V1.1 |Delta|=0.75 saturation.
    """

    def __init__(self, pair_dim, rel_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(pair_dim + rel_dim),
            nn.Linear(pair_dim + rel_dim, 256),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(128, 1)
        self.gate_head = nn.Linear(128, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -1.0)

    def forward(self, pair_z, rel_agg, relation_confidence, has_reference):
        # detach protects the strong absolute backbone from calibration shortcuts;
        # the absolute MSE/rank/CL path still trains the backbone normally.
        h = self.trunk(torch.cat([pair_z.detach(), rel_agg], dim=-1))
        delta = DELTA_SCALE * self.delta_head(h).squeeze(-1)
        learned_gate = torch.sigmoid(self.gate_head(h).squeeze(-1))
        gate = relation_confidence.detach() * learned_gate
        gate = gate * has_reference.to(gate.dtype)
        return delta, gate


class TRAC_DTA_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_proj = RobustProjector(PLM_DRUG_DIM, GNN_OUT)
        self.p_proj = RobustProjector(PLM_PROT_DIM, GNN_OUT)
        self.d_gnn = GIN_GAT_Encoder(DRUG_FEAT_DIM_RAW, GNN_HID, GNN_OUT)
        self.p_gnn = GIN_GAT_Encoder(PROT_FEAT_DIM_RAW, GNN_HID, GNN_OUT)
        self.pool = AttentionPooling(GNN_OUT)
        self.inter_d = InteractivePooling(GNN_OUT)
        self.inter_p = InteractivePooling(GNN_OUT)

        self.d_fuse = TargetConditionedModalityFusion(GNN_OUT)
        self.p_fuse = TargetConditionedModalityFusion(GNN_OUT)
        self.pair_encoder = InteractionAwareGatedFusion(GNN_OUT, PAIR_DIM)
        self.tapc = TargetConditionedAffinityPrototypeCalibration(
            PAIR_DIM, GNN_OUT, TAPC_NUM_PROTOTYPES, TAPC_PROTO_DIM
        )

        self.absolute_head = nn.Sequential(
            nn.Linear(PAIR_DIM, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, 1),
        )

        self.relation_encoder = TargetConditionedRelationEncoder(
            PAIR_DIM, GNN_OUT, REL_HIDDEN, REL_DIM
        )
        self.rel_heads = RelationalHeads(REL_DIM)
        self.calibration = RelationalCalibration(PAIR_DIM, REL_DIM)

    def encode_only(
        self,
        d_plm,
        d_mask,
        p_plm,
        p_mask,
        dx,
        dadj_norm,
        dadj_bool,
        dnode_mask,
        px,
        padj_norm,
        padj_bool,
        pnode_mask,
    ):
        ed = self.d_proj(d_plm)
        ep = self.p_proj(p_plm)
        gd = self.d_gnn(dx, dadj_norm, dadj_bool, dnode_mask)
        gp = self.p_gnn(px, padj_norm, padj_bool, pnode_mask)

        # Cross-modal contexts make the absolute branch substantially stronger than
        # independent pooling, while avoiding DCR and the old adaptive gated fusion.
        ctx_d = self.pool(ed, d_mask)
        ctx_p = self.pool(ep, p_mask)
        ctx_gd = self.pool(gd, dnode_mask)
        ctx_gp = self.pool(gp, pnode_mask)
        d_plm_vec = self.inter_d(ed, ctx_p, d_mask)
        p_plm_vec = self.inter_p(ep, ctx_d, p_mask)
        d_graph_vec = self.inter_d(gd, ctx_gp, dnode_mask)
        p_graph_vec = self.inter_p(gp, ctx_gd, pnode_mask)

        # TCMF: modality selection is conditioned on the opposite entity's
        # complete multimodal context. Protein graph features are therefore
        # explicitly present when fusing the drug, and vice versa.
        z_d = self.d_fuse(d_plm_vec, d_graph_vec, p_plm_vec, p_graph_vec)
        z_p = self.p_fuse(p_plm_vec, p_graph_vec, d_plm_vec, d_graph_vec)
        # Explicit interaction-aware gated pair fusion.
        z_pair = self.pair_encoder(z_d, z_p)
        # TAPC positions the D-P pair against protein-conditioned affinity
        # prototypes. No batch/sample context is used.
        z_pair = self.tapc(z_pair, z_p)
        return z_d, z_p, z_pair

    def forward(
        self,
        d_plm,
        d_mask,
        p_plm,
        p_mask,
        dx,
        dadj_norm,
        dadj_bool,
        dnode_mask,
        px,
        padj_norm,
        padj_bool,
        pnode_mask,
        ref_valid,
        ref_idx=None,
        external_ref_z=None,
        calibration_scale=1.0,
        absolute_only=False,
    ):
        z_d, z_p, z_pair = self.encode_only(
            d_plm,
            d_mask,
            p_plm,
            p_mask,
            dx,
            dadj_norm,
            dadj_bool,
            dnode_mask,
            px,
            padj_norm,
            padj_bool,
            pnode_mask,
        )

        abs_pred = self.absolute_head(z_pair).squeeze(-1)

        # Stage 1 trains only the absolute predictor. Skipping the relational
        # branch avoids unnecessary relation computation and guarantees that
        # Stage-1 gradients cannot enter relation/calibration modules.
        if absolute_only:
            return abs_pred, z_d, z_p

        if external_ref_z is None:
            if ref_idx is None:
                raise ValueError("ref_idx is required when external_ref_z is None")
            ref_z = z_pair[ref_idx]
        else:
            ref_z = external_ref_z

        # Protected relation branch: auxiliary relation objectives do not reshape
        # the strong absolute backbone. The relation modules themselves still train.
        rel_anchor = z_pair.detach()
        rel_ref = ref_z.detach()
        rel_target = z_p.detach()
        rel_z = self.relation_encoder(rel_anchor, rel_ref, rel_target)
        direction_logits, reliability_logits = self.rel_heads(rel_z)

        valid_f = ref_valid.to(reliability_logits.dtype)
        reliability = torch.sigmoid(reliability_logits) * valid_f
        valid_count = valid_f.sum(dim=1).clamp_min(1.0)
        relation_confidence = reliability.sum(dim=1) / valid_count
        denom = reliability.sum(dim=1, keepdim=True).clamp_min(1e-6)
        rel_agg = (rel_z * reliability.unsqueeze(-1)).sum(dim=1) / denom

        has_reference = ref_valid.any(dim=1)
        rel_agg = rel_agg * has_reference.unsqueeze(-1).to(rel_agg.dtype)
        delta, gate = self.calibration(z_pair, rel_agg, relation_confidence, has_reference)
        final_pred = abs_pred + float(calibration_scale) * gate * delta

        return (
            final_pred,
            abs_pred,
            z_d,
            z_p,
            direction_logits,
            reliability_logits,
            gate,
            delta,
        )


# =============================================================================
# 8. Losses / metrics
# =============================================================================
def pairwise_ranking_loss(y_pred, y_true):
    B = y_true.shape[0]
    if B > 512:
        idx = torch.randperm(B, device=y_true.device)[:512]
        y_true = y_true[idx]
        y_pred = y_pred[idx]

    diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)
    pred_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
    loss = torch.relu(0.1 - torch.sign(diff) * pred_diff)
    mask = (diff.abs() > 1e-3).float()
    return (loss * mask).sum() / (mask.sum() + 1e-6)


def error_aware_final_ranking_loss(final_pred, abs_pred, y_true, ref_idx, ref_valid, margin=ERROR_AWARE_MARGIN):
    """Focus Stage-2 ranking pressure on same-target pairs ABS gets wrong or is unsure about.

    ref_idx is built only from same-target examples. The weighting is detached, so
    the frozen ABS branch only decides where relation refinement should focus.
    """
    ref_final = final_pred[ref_idx]
    ref_abs = abs_pred.detach()[ref_idx]
    ref_y = y_true[ref_idx]
    true_diff = y_true.unsqueeze(1) - ref_y
    sign = torch.sign(true_diff)
    valid = ref_valid & (true_diff.abs() > 1e-3)
    abs_margin = sign * (abs_pred.detach().unsqueeze(1) - ref_abs)
    # weight=1 for misordered pairs; smoothly decreases to zero once ABS margin is safe.
    focus = ((margin - abs_margin) / max(margin, 1e-6)).clamp(0.0, 1.0).detach()
    final_margin = sign * (final_pred.unsqueeze(1) - ref_final)
    per_pair = F.softplus(-final_margin)
    w = focus * valid.to(per_pair.dtype)
    return (per_pair * w).sum() / w.sum().clamp_min(1.0)


def supcon_loss(features, labels, temperature=0.07, num_bins=10):
    device = features.device
    features = F.normalize(features, dim=1)
    try:
        quantiles = torch.linspace(0.0, 1.0, steps=num_bins + 1, device=device)
        bins = torch.quantile(labels, quantiles)
        labels_q = torch.bucketize(labels, bins, right=False)
    except Exception:
        return torch.tensor(0.0, device=device)

    mask = torch.eq(labels_q.unsqueeze(1), labels_q.unsqueeze(0)).float()
    logits = torch.matmul(features, features.T) / temperature
    logits_max, _ = torch.max(logits, dim=1, keepdim=True)
    logits = logits - logits_max.detach()
    logits_mask = 1.0 - torch.eye(features.shape[0], device=device)
    mask = mask * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
    valid = (mask.sum(1) > 0).float()
    if valid.sum() == 0:
        return torch.tensor(0.0, device=device)
    return -(valid * mean_log_prob_pos).sum() / (valid.sum() + 1e-6)


def relational_aux_losses(direction_logits, reliability_logits, y, ref_idx, ref_valid):
    """
    Direction supervision: y_i > y_j, weighted by the true gap-derived
    reliability during TRAINING only.

    Reliability supervision target is soft and bounded:
        q = |dy| / (|dy| + tau)
    At inference q is never used; the reliability head predicts it from features.
    """
    ref_y = y[ref_idx]
    gap = torch.abs(y.unsqueeze(1) - ref_y)
    q_target = (gap / (gap + RELIABILITY_TAU)).detach()
    dir_target = (y.unsqueeze(1) > ref_y).to(direction_logits.dtype)

    valid_f = ref_valid.to(direction_logits.dtype)
    dir_weight = q_target * valid_f

    bce = F.binary_cross_entropy_with_logits(direction_logits, dir_target, reduction="none")
    direction_loss = (bce * dir_weight).sum() / (dir_weight.sum() + 1e-6)

    reliability_pred = torch.sigmoid(reliability_logits)
    reliability_loss = (((reliability_pred - q_target) ** 2) * valid_f).sum() / (valid_f.sum() + 1e-6)

    return direction_loss, reliability_loss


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


def compute_metrics(y_true, y_pred, threshold=BINARY_THRESHOLD):
    del threshold
    y_t = y_true.detach().float().cpu().numpy().astype(np.float64).flatten()
    y_p = y_pred.detach().float().cpu().numpy().astype(np.float64).flatten()
    mse = ((y_t - y_p) ** 2).mean()
    r2 = r2_score(y_t, y_p)
    rm2 = calculate_rm2(y_t, y_p)
    ci = fast_concordance_index_vectorized(y_t, y_p)
    try:
        pearson = pearsonr(y_t, y_p)[0]
        spearman = spearmanr(y_t, y_p)[0]
    except Exception:
        pearson = 0.0
        spearman = 0.0
    return {
        "MSE": mse,
        "CI": ci,
        "R2": r2,
        "rm2": rm2,
        "Pearson": pearson,
        "Spearman": spearman,
    }


# =============================================================================
# 9. Resident GPU data helpers
# =============================================================================
def prepare_resident_data(d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, aff, drugs, prots):
    G = {}
    G["d_plm"] = d_plm.to(DEVICE, dtype=AMP_TYPE)
    G["d_mask"] = d_mask.to(DEVICE, dtype=AMP_TYPE)
    G["p_plm"] = p_plm.to(DEVICE, dtype=AMP_TYPE)
    G["p_mask"] = p_mask.to(DEVICE, dtype=AMP_TYPE)
    G["idx_d"] = d_idx.to(DEVICE)
    G["idx_p"] = p_idx.to(DEVICE)
    G["aff"] = aff.to(DEVICE)

    if not os.path.exists(GRAPH_CACHE_PATH):
        print("[INFO] Building graph cache (first run)...")
        d_gs = [process_graph(build_drug_graph(s)) for s in tqdm(drugs)]
        p_gs = [process_graph(build_prot_graph(p)) for p in tqdm(prots)]
        d_tensors = prepad_graphs(d_gs, DRUG_FEAT_DIM_RAW)
        p_tensors = prepad_graphs(p_gs, PROT_FEAT_DIM_RAW)
        torch.save({"drug": d_tensors, "prot": p_tensors}, GRAPH_CACHE_PATH)

    g_data = torch.load(GRAPH_CACHE_PATH, map_location="cpu")
    G["dX"] = g_data["drug"][0].to(DEVICE, dtype=torch.float32)
    G["dA_bool"] = (g_data["drug"][1].to(DEVICE) > 0).to(torch.bool)
    G["dA_norm"] = g_data["drug"][3].to(DEVICE, dtype=AMP_TYPE)
    G["dM"] = g_data["drug"][2].to(DEVICE, dtype=AMP_TYPE)

    G["pX"] = g_data["prot"][0].to(DEVICE, dtype=torch.float32)
    G["pA_bool"] = (g_data["prot"][1].to(DEVICE) > 0).to(torch.bool)
    G["pA_norm"] = g_data["prot"][3].to(DEVICE, dtype=AMP_TYPE)
    G["pM"] = g_data["prot"][2].to(DEVICE, dtype=AMP_TYPE)
    return G


def make_inputs(b_idx, G):
    bd = G["idx_d"][b_idx]
    bp = G["idx_p"][b_idx]
    y = G["aff"][b_idx]

    real_d = max(1, int(G["dM"][bd].sum(1).max().item()))
    real_p = max(1, int(G["pM"][bp].sum(1).max().item()))

    inputs = {
        "d_plm": G["d_plm"][bd],
        "d_mask": G["d_mask"][bd],
        "p_plm": G["p_plm"][bp],
        "p_mask": G["p_mask"][bp],
        "dx": G["dX"][bd][:, :real_d],
        "dadj_norm": G["dA_norm"][bd][:, :real_d, :real_d],
        "dadj_bool": G["dA_bool"][bd][:, :real_d, :real_d],
        "dnode_mask": G["dM"][bd][:, :real_d],
        "px": G["pX"][bp][:, :real_p],
        "padj_norm": G["pA_norm"][bp][:, :real_p, :real_p],
        "padj_bool": G["pA_bool"][bp][:, :real_p, :real_p],
        "pnode_mask": G["pM"][bp][:, :real_p],
    }
    return inputs, y, bp


# =============================================================================
# 10. TRAIN-only reference bank for validation/test
# =============================================================================
@torch.no_grad()
def build_reference_bank(raw_model, fixed_refs_np, fixed_mask_np, G, num_proteins):
    """
    Encode fixed TRAIN interactions once for the current model state.
    The bank contains pair embeddings only; training affinity labels never enter
    the forward prediction path.
    """
    raw_model.eval()
    bank = torch.zeros((num_proteins, REL_K, PAIR_DIM), device=DEVICE, dtype=AMP_TYPE)
    bank_mask = torch.tensor(fixed_mask_np, device=DEVICE, dtype=torch.bool)

    records = []
    for p in range(num_proteins):
        for slot in range(REL_K):
            if fixed_mask_np[p, slot]:
                records.append((p, slot, int(fixed_refs_np[p, slot])))

    for start in range(0, len(records), EVAL_BATCH_SIZE):
        chunk = records[start:start + EVAL_BATCH_SIZE]
        pair_indices = torch.tensor([r[2] for r in chunk], device=DEVICE, dtype=torch.long)
        inputs, _, _ = make_inputs(pair_indices, G)
        with autocast("cuda", dtype=AMP_TYPE, enabled=torch.cuda.is_available()):
            _, _, z_pair = raw_model.encode_only(**inputs)
        for local_i, (p, slot, _) in enumerate(chunk):
            bank[p, slot] = z_pair[local_i].to(AMP_TYPE)

    return bank, bank_mask


@torch.no_grad()
def evaluate(model, raw_model, eval_indices, G, fixed_refs_np, fixed_mask_np, num_proteins, desc="Eval", calibration_scale=1.0, predictions_path=None):
    raw_model.eval(); model.eval()
    bank, bank_mask = build_reference_bank(raw_model, fixed_refs_np, fixed_mask_np, G, num_proteins)
    finals, absolutes, trues, gates, deltas, relconfs = [], [], [], [], [], []
    eval_indices_gpu = torch.tensor(eval_indices, device=DEVICE, dtype=torch.long)
    for start in range(0, len(eval_indices), EVAL_BATCH_SIZE):
        b_idx = eval_indices_gpu[start:start + EVAL_BATCH_SIZE]
        inputs, y, bp = make_inputs(b_idx, G)
        external_ref_z = bank[bp]; ref_valid = bank_mask[bp]
        with autocast("cuda", dtype=AMP_TYPE, enabled=torch.cuda.is_available()):
            out = model(**inputs, ref_valid=ref_valid, ref_idx=None,
                        external_ref_z=external_ref_z, calibration_scale=calibration_scale)
            final_pred, abs_pred = out[0], out[1]
            rel_logits, gate, delta = out[5], out[6], out[7]
            valid_f = ref_valid.to(rel_logits.dtype)
            rel_conf = (torch.sigmoid(rel_logits) * valid_f).sum(1) / valid_f.sum(1).clamp_min(1.0)
        finals.append(final_pred.detach()); absolutes.append(abs_pred.detach()); trues.append(y.detach())
        gates.append(gate.detach()); deltas.append(delta.detach()); relconfs.append(rel_conf.detach())
    final_all=torch.cat(finals); abs_all=torch.cat(absolutes); true_all=torch.cat(trues)
    gate_all=torch.cat(gates).float(); delta_all=torch.cat(deltas).float(); relconf_all=torch.cat(relconfs).float()
    fm=compute_metrics(true_all, final_all); am=compute_metrics(true_all, abs_all)
    metrics=dict(fm)
    metrics.update({
        "AbsMSE":am["MSE"], "AbsCI":am["CI"], "AbsR2":am["R2"], "Absrm2":am["rm2"],
        "AbsPearson":am["Pearson"], "AbsSpearman":am["Spearman"],
        "GainMSE":am["MSE"]-fm["MSE"], "GainCI":fm["CI"]-am["CI"],
        "GateMean":gate_all.mean().item(), "GateStd":gate_all.std(unbiased=False).item(),
        "GateMin":gate_all.min().item(), "GateMax":gate_all.max().item(),
        "DeltaAbsMean":delta_all.abs().mean().item(), "DeltaStd":delta_all.std(unbiased=False).item(),
        "DeltaAbsMax":delta_all.abs().max().item(), "RelConfMean":relconf_all.mean().item(),
        "RelConfStd":relconf_all.std(unbiased=False).item(),
    })
    print(f"[{desc}] ABS   | MSE {am['MSE']:.4f} | CI {am['CI']:.4f} | rm2 {am['rm2']:.4f} | Pearson {am['Pearson']:.4f} | Spearman {am['Spearman']:.4f}")
    print(f"[{desc}] FINAL | MSE {fm['MSE']:.4f} | CI {fm['CI']:.4f} | rm2 {fm['rm2']:.4f} | Pearson {fm['Pearson']:.4f} | Spearman {fm['Spearman']:.4f}")
    print(f"[{desc}] GAIN  | MSE {metrics['GainMSE']:+.4f} | CI {metrics['GainCI']:+.4f} | "
          f"Gate {metrics['GateMean']:.3f}±{metrics['GateStd']:.3f} | "
          f"|Delta| {metrics['DeltaAbsMean']:.4f} (max {metrics['DeltaAbsMax']:.4f}) | "
          f"RelConf {metrics['RelConfMean']:.3f}±{metrics['RelConfStd']:.3f}")
    if predictions_path is not None:
        ids = np.asarray(eval_indices, dtype=np.int64)
        pd.DataFrame({
            "pair_index": ids,
            "drug_index": G["idx_d"][eval_indices_gpu].detach().cpu().numpy(),
            "protein_index": G["idx_p"][eval_indices_gpu].detach().cpu().numpy(),
            "y_true": true_all.float().cpu().numpy(),
            "y_pred_final": final_all.float().cpu().numpy(),
            "y_pred_abs": abs_all.float().cpu().numpy(),
            "gate": gate_all.cpu().numpy(),
            "delta": delta_all.cpu().numpy(),
        }).to_csv(predictions_path, index=False)
    return metrics


# =============================================================================
# 11. Training cycle
# =============================================================================
def run_cycle(seed, run_idx, data):
    del run_idx
    drugs, prots, d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, aff = data
    seed_everything(seed)

    with np.load(Path(OUTPUT_ROOT) / "splits" / f"split_seed_{seed}.npz") as split:
        tr_idx, val_idx, te_idx = (split[k].copy() for k in ("train", "val", "test"))
    print(f"[SPLIT] KIBA scaffold train/val/test={len(tr_idx)}/{len(val_idx)}/{len(te_idx)} | Seed={seed}")

    G = prepare_resident_data(d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, aff, drugs, prots)
    prot_indices_cpu = p_idx.cpu().numpy()
    sampler = TargetGroupedBatchSampler(tr_idx, prot_indices_cpu, batch_size=BATCH_SIZE,
                                         group_size=TARGET_GROUP_SIZE, seed=seed)
    steps_per_epoch = len(sampler)
    fixed_refs_np, fixed_mask_np = select_fixed_train_references(
        tr_idx, prot_indices_cpu, num_proteins=len(prots), k=REL_K, seed=seed)
    valid_reference_ids = fixed_refs_np[fixed_mask_np]
    if not np.isin(valid_reference_ids, tr_idx).all():
        raise RuntimeError("Reference bank contains non-training interactions")
    np.savez_compressed(Path(RUN_CACHE_DIR) / "train_references.npz",
                        pair_indices=fixed_refs_np, valid_mask=fixed_mask_np)
    selected_epochs = {}
    history = []
    print(f"[V3-TCMF-TAPC] Two-stage training | Stage1={STAGE1_EPOCHS} ep | Stage2={STAGE2_EPOCHS} ep | K={REL_K}")

    raw_model = TRAC_DTA_Model().to(DEVICE)
    model = raw_model
    if ENABLE_COMPILE and hasattr(torch, "compile"):
        try:
            print(f"[INFO] torch.compile ON | mode={COMPILE_MODE} | dynamic={COMPILE_DYNAMIC}")
            model = torch.compile(raw_model, mode=COMPILE_MODE, dynamic=COMPILE_DYNAMIC,
                                  fullgraph=COMPILE_FULLGRAPH)
        except Exception as e:
            print(f"[WARN] torch.compile failed: {e}. Falling back to eager mode.")
            model = raw_model

    stage1_best_path = os.path.join(RUN_CACHE_DIR, f"stage1_best_abs_mse_seed_{seed}.pth")
    stage1_best_ci_path = os.path.join(RUN_CACHE_DIR, f"stage1_best_abs_ci_seed_{seed}.pth")
    stage2_best_mse_path = os.path.join(RUN_CACHE_DIR, f"stage2_best_final_mse_seed_{seed}.pth")
    stage2_best_ci_path = os.path.join(RUN_CACHE_DIR, f"stage2_best_final_ci_seed_{seed}.pth")

    # ---------------- Stage 1: strong absolute predictor ----------------
    print("\n========== STAGE 1: ABSOLUTE AFFINITY LEARNING ==========")
    # Relation/calibration parameters are excluded from Stage-1 optimizer.
    stage1_params = []
    for name, param in raw_model.named_parameters():
        is_relation = name.startswith("relation_encoder.") or name.startswith("rel_heads.") or name.startswith("calibration.")
        param.requires_grad = not is_relation
        if param.requires_grad:
            stage1_params.append(param)

    try:
        opt1 = torch.optim.AdamW(stage1_params, lr=STAGE1_MAX_LR, weight_decay=WEIGHT_DECAY, fused=True)
    except Exception:
        opt1 = torch.optim.AdamW(stage1_params, lr=STAGE1_MAX_LR, weight_decay=WEIGHT_DECAY)
    sch1 = OneCycleLR(opt1, max_lr=STAGE1_MAX_LR, epochs=STAGE1_EPOCHS,
                      steps_per_epoch=steps_per_epoch, pct_start=ONECYCLE_PCT_START)
    scaler1 = GradScaler(enabled=USE_SCALER)
    best_abs_mse = float("inf")
    best_abs_ci = -float("inf")
    best_abs_mse_state = None
    best_abs_ci_state = None
    stale = 0

    for epoch in range(STAGE1_EPOCHS):
        raw_model.train(); model.train()
        loss_sum = mse_sum = rank_sum = cl_sum = 0.0; steps = 0
        pbar = tqdm(sampler.iter_epoch(epoch), total=steps_per_epoch, leave=False,
                    desc=f"S1 Ep {epoch+1}")
        for batch_np in pbar:
            b_idx = torch.tensor(batch_np, device=DEVICE, dtype=torch.long)
            inputs, y, _ = make_inputs(b_idx, G)
            opt1.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=AMP_TYPE, enabled=torch.cuda.is_available()):
                abs_pred, z_d, z_p = model(**inputs, ref_valid=None, absolute_only=True)
                mse = F.mse_loss(abs_pred, y)
                rank = pairwise_ranking_loss(abs_pred, y)
                cl = supcon_loss(z_d, y) + supcon_loss(z_p, y) if STAGE1_ALPHA_CL > 0 else abs_pred.new_tensor(0.0)
                loss = STAGE1_ALPHA_MSE*mse + STAGE1_ALPHA_RANK*rank + STAGE1_ALPHA_CL*cl
            if USE_SCALER:
                scaler1.scale(loss).backward(); scaler1.unscale_(opt1)
                torch.nn.utils.clip_grad_norm_(stage1_params, GRAD_CLIP)
                scaler1.step(opt1); scaler1.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(stage1_params, GRAD_CLIP); opt1.step()
            sch1.step()
            loss_sum += loss.item(); mse_sum += mse.item(); rank_sum += rank.item(); cl_sum += cl.item(); steps += 1

        # calibration_scale=0 makes FINAL exactly ABS for validation.
        vm = evaluate(model, raw_model, val_idx, G, fixed_refs_np, fixed_mask_np, len(prots),
                      desc=f"S1-Val Ep{epoch+1:03d}", calibration_scale=0.0)
        mse_imp = vm["AbsMSE"] < best_abs_mse
        ci_imp = vm["AbsCI"] > best_abs_ci
        if mse_imp:
            selected_epochs["stage1_best_abs_mse"] = epoch + 1
            best_abs_mse = float(vm["AbsMSE"])
            best_abs_mse_state = {k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}
            torch.save(best_abs_mse_state, stage1_best_path)
        if ci_imp:
            selected_epochs["stage1_best_abs_ci"] = epoch + 1
            best_abs_ci = float(vm["AbsCI"])
            best_abs_ci_state = {k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}
            torch.save(best_abs_ci_state, stage1_best_ci_path)
        stale = 0 if (mse_imp or ci_imp) else stale + 1
        marker=(" *BEST-MSE*" if mse_imp else "")+(" *BEST-CI*" if ci_imp else "")
        print(f"S1 Ep {epoch+1:03d} | LR {opt1.param_groups[0]['lr']:.2e} | Loss {loss_sum/steps:.4f} | "
              f"MSE {mse_sum/steps:.4f} | Rank {rank_sum/steps:.4f} | CL {cl_sum/steps:.4f} | "
              f"Val ABS MSE/CI {vm['AbsMSE']:.4f}/{vm['AbsCI']:.4f} | BestMSE {best_abs_mse:.4f} | BestCI {best_abs_ci:.4f}{marker}")
        history.append({"stage": 1, "epoch": epoch + 1, "train_loss": loss_sum / steps,
                        **{f"val_{k}": float(v) for k, v in vm.items()}})
        pd.DataFrame(history).to_csv(Path(RUN_CACHE_DIR) / "validation_history.csv", index=False)
        if stale >= STAGE1_PATIENCE:
            print("[Stage1] Early Stopping."); break

    # CI is the primary metric for the relational paper, so Stage 2 starts from
    # the validation-selected Best-CI absolute checkpoint (never from test selection).
    if best_abs_ci_state is None:
        best_abs_ci_state = torch.load(stage1_best_ci_path, map_location="cpu")
    raw_model.load_state_dict(best_abs_ci_state, strict=True)
    print(f"[Stage1 DONE] Best ABS Val MSE={best_abs_mse:.4f} | Best ABS Val CI={best_abs_ci:.4f} | Stage2 init=Best-CI")

    # ---------------- Stage 2: frozen-ABS residual learning ----------------
    print("\n========== STAGE 2: RELATIONAL RESIDUAL REFINEMENT ==========")
    relation_prefixes = ("relation_encoder.", "rel_heads.", "calibration.")
    stage2_params = []
    for name, param in raw_model.named_parameters():
        trainable = name.startswith(relation_prefixes)
        param.requires_grad = trainable
        if trainable: stage2_params.append(param)
    print(f"[Stage2] Frozen absolute predictor; trainable relation params={sum(p.numel() for p in stage2_params):,}")

    try:
        opt2 = torch.optim.AdamW(stage2_params, lr=STAGE2_MAX_LR, weight_decay=WEIGHT_DECAY, fused=True)
    except Exception:
        opt2 = torch.optim.AdamW(stage2_params, lr=STAGE2_MAX_LR, weight_decay=WEIGHT_DECAY)
    sch2 = OneCycleLR(opt2, max_lr=STAGE2_MAX_LR, epochs=STAGE2_EPOCHS,
                      steps_per_epoch=steps_per_epoch, pct_start=ONECYCLE_PCT_START)
    scaler2 = GradScaler(enabled=USE_SCALER)
    best_mse=float("inf"); best_ci=-float("inf"); best_mse_state=None; best_ci_state=None; stale=0

    for epoch in range(STAGE2_EPOCHS):
        # Keep whole model in eval mode so frozen backbone dropout cannot inject noise;
        # explicitly enable train mode only for the three trainable relation modules.
        raw_model.eval(); model.eval()
        raw_model.relation_encoder.train(); raw_model.rel_heads.train(); raw_model.calibration.train()
        loss_sum=res_sum=dir_sum=rel_sum=frank_sum=gate_sum=delta_sum=0.0; steps=0
        pbar=tqdm(sampler.iter_epoch(10000+epoch), total=steps_per_epoch, leave=False,
                  desc=f"S2 Ep {epoch+1}")
        for batch_np in pbar:
            b_idx=torch.tensor(batch_np, device=DEVICE, dtype=torch.long)
            inputs,y,bp=make_inputs(b_idx,G)
            ref_idx,ref_valid=build_inbatch_reference_indices(bp,REL_K)
            opt2.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=AMP_TYPE, enabled=torch.cuda.is_available()):
                pred,abs_pred,z_d,z_p,dir_logits,rel_logits,gate,delta=model(
                    **inputs, ref_valid=ref_valid, ref_idx=ref_idx, external_ref_z=None,
                    calibration_scale=1.0)
                # Explicit residual target. Since ABS is frozen, minimizing this is
                # equivalent to refining FINAL without allowing backbone co-adaptation.
                residual_target=(y-abs_pred.detach())
                residual_pred=gate*delta
                residual_loss=F.mse_loss(residual_pred,residual_target)
                direction_loss,reliability_loss=relational_aux_losses(
                    dir_logits,rel_logits,y,ref_idx,ref_valid)
                # Module 3: directly reward FINAL ordering repair, focusing on
                # same-target pairs the frozen ABS predictor misorders/is unsure about.
                final_rank_loss=error_aware_final_ranking_loss(
                    pred,abs_pred,y,ref_idx,ref_valid,ERROR_AWARE_MARGIN)
                loss=(STAGE2_ALPHA_RESIDUAL*residual_loss +
                      STAGE2_ALPHA_DIRECTION*direction_loss +
                      STAGE2_ALPHA_RELIABILITY*reliability_loss +
                      STAGE2_ALPHA_FINAL_RANK*final_rank_loss)
            if USE_SCALER:
                scaler2.scale(loss).backward(); scaler2.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(stage2_params,GRAD_CLIP)
                scaler2.step(opt2); scaler2.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(stage2_params,GRAD_CLIP); opt2.step()
            sch2.step()
            loss_sum+=loss.item(); res_sum+=residual_loss.item(); dir_sum+=direction_loss.item(); rel_sum+=reliability_loss.item(); frank_sum+=final_rank_loss.item()
            gate_sum+=gate.detach().float().mean().item(); delta_sum+=delta.detach().abs().float().mean().item(); steps+=1

        vm=evaluate(model,raw_model,val_idx,G,fixed_refs_np,fixed_mask_np,len(prots),
                    desc=f"S2-Val Ep{epoch+1:03d}",calibration_scale=1.0)
        mse_imp=vm["MSE"]<best_mse; ci_imp=vm["CI"]>best_ci
        if mse_imp:
            selected_epochs["stage2_best_final_mse"] = epoch + 1
            best_mse=float(vm["MSE"]); best_mse_state={k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}; torch.save(best_mse_state,stage2_best_mse_path)
        if ci_imp:
            selected_epochs["stage2_best_final_ci"] = epoch + 1
            best_ci=float(vm["CI"]); best_ci_state={k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}; torch.save(best_ci_state,stage2_best_ci_path)
        stale=0 if (mse_imp or ci_imp) else stale+1
        marker=(" *BEST-MSE*" if mse_imp else "")+(" *BEST-CI*" if ci_imp else "")
        print(f"S2 Ep {epoch+1:03d} | LR {opt2.param_groups[0]['lr']:.2e} | Loss {loss_sum/steps:.4f} | "
              f"Residual {res_sum/steps:.4f} | Dir {dir_sum/steps:.4f} | Rel {rel_sum/steps:.4f} | FinalRank {frank_sum/steps:.4f} | "
              f"Gate {gate_sum/steps:.3f} | |Delta| {delta_sum/steps:.4f} | "
              f"Val ABS {vm['AbsMSE']:.4f}/{vm['AbsCI']:.4f} | FINAL {vm['MSE']:.4f}/{vm['CI']:.4f} | "
              f"GAIN {vm['GainMSE']:+.4f}/{vm['GainCI']:+.4f}{marker}")
        history.append({"stage": 2, "epoch": epoch + 1, "train_loss": loss_sum / steps,
                        **{f"val_{k}": float(v) for k, v in vm.items()}})
        pd.DataFrame(history).to_csv(Path(RUN_CACHE_DIR) / "validation_history.csv", index=False)
        if stale>=STAGE2_PATIENCE:
            print("[Stage2] Early Stopping."); break

    print("\n========== FINAL TEST ==========")
    results={}
    for tag,state,path in [("Best-MSE",best_mse_state,stage2_best_mse_path),("Best-CI",best_ci_state,stage2_best_ci_path)]:
        if state is None: state=torch.load(path,map_location="cpu")
        raw_model.load_state_dict(state,strict=True)
        tm=evaluate(model,raw_model,te_idx,G,fixed_refs_np,fixed_mask_np,len(prots),
                    desc=f"TEST-{tag} Seed{seed}",calibration_scale=1.0,
                    predictions_path=Path(RUN_CACHE_DIR) / (
                        f"test_predictions_seed_{seed}.csv" if tag == "Best-MSE" else
                        f"test_predictions_best_ci_seed_{seed}.csv"))
        results[tag]=tm
        print(f"Seed {seed} {tag}: MSE {tm['MSE']:.4f} | CI {tm['CI']:.4f} | R2 {tm['R2']:.4f} | "
              f"rm2 {tm['rm2']:.4f} | Pearson {tm['Pearson']:.4f} | Spearman {tm['Spearman']:.4f} | "
              f"ABS {tm['AbsMSE']:.4f}/{tm['AbsCI']:.4f} | GAIN {tm['GainMSE']:+.4f}/{tm['GainCI']:+.4f}")

    write_json(Path(RUN_CACHE_DIR) / "run_metadata.json", {
        **SPLIT_METADATA[seed], "dataset": "KIBA", "affinity_unit": "raw_KIBA_score",
        "selection": "validation_only", "primary_checkpoint": "stage2_best_final_mse",
        "stage2_initialization": "stage1_best_abs_ci", "selected_epochs": selected_epochs,
        "stage1_epochs_run": sum(row["stage"] == 1 for row in history),
        "stage2_epochs_run": sum(row["stage"] == 2 for row in history),
        "config_sha256": CONFIG_SHA256,
    })
    out=dict(results["Best-MSE"])
    out.update({f"BestCI_{k}":v for k,v in results["Best-CI"].items()})
    return out

def main():
    global DATA_PATH, PLM_FEAT_PATH, RUN_CACHE_DIR, GRAPH_CACHE_PATH
    global OUTPUT_ROOT, SEEDS, ENABLE_COMPILE, SPLIT_METADATA, CONFIG_SHA256
    parser = argparse.ArgumentParser(description="TRAC-DTA KIBA scaffold evaluation, three seeds")
    parser.add_argument("--data-path", default="Data/KIBA")
    parser.add_argument("--plm-path", default=None)
    parser.add_argument("--output-dir", default="results/TRAC_DTA_KIBA_scaffold_1_42_222")
    parser.add_argument("--split-only", action="store_true", help="Save/audit three splits; no PLM or training")
    parser.add_argument("--no-compile", action="store_true", help="Use eager mode if torch.compile is unsuitable")
    args = parser.parse_args()
    DATA_PATH = os.path.abspath(args.data_path)
    PLM_FEAT_PATH = os.path.abspath(args.plm_path or os.path.join(
        DATA_PATH, "plm_features_SOTA", "plm_embeddings_sota_final.pt"))
    OUTPUT_ROOT = os.path.abspath(args.output_dir)
    ENABLE_COMPILE = ENABLE_COMPILE and not args.no_compile
    Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)
    # Separate cache is shared across seeds, with entities/order bound to the manifest.
    graph_dir = Path(OUTPUT_ROOT) / "graph_cache"
    graph_dir.mkdir(exist_ok=True)
    GRAPH_CACHE_PATH = str(graph_dir / "graphs_processed_maxspeed.pt")
    SPLIT_METADATA = prepare_scaffold_splits(SEEDS)
    if args.split_only:
        print("[DONE] All three scaffold splits saved and checked. No training started.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU. --split-only does not require one.")
    print("[AUDIT] Hashing PLM feature file once...")
    config = {"dataset": "KIBA", "data_path": DATA_PATH, "plm_path": PLM_FEAT_PATH,
              "plm_sha256": sha256_file(PLM_FEAT_PATH),
              "script_sha256": sha256_file(__file__),
              "rdkit_version": rdBase.rdkitVersion, "torch_version": torch.__version__,
              "sample_sha256": SPLIT_METADATA[SEEDS[0]]["sample_sha256"],
              "seeds": SEEDS, "primary_checkpoint": "stage2_best_validation_MSE",
              "stage2_initialization": "stage1_best_validation_CI", "enable_compile": ENABLE_COMPILE,
              "batch_size": BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
              "stage1_epochs": STAGE1_EPOCHS, "stage2_epochs": STAGE2_EPOCHS,
              "stage1_patience": STAGE1_PATIENCE, "stage2_patience": STAGE2_PATIENCE,
              "stage1_lr": STAGE1_MAX_LR, "stage2_lr": STAGE2_MAX_LR,
              "affinity_unit": "raw_KIBA_score", "label_normalization": "none"}
    config_path = Path(OUTPUT_ROOT) / "experiment_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Existing results have a different config. Use a new --output-dir.")
    write_json(config_path, config)
    CONFIG_SHA256 = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    print(f"[CONFIG] KIBA raw scores; seeds={SEEDS}; sequential; output={OUTPUT_ROOT}")
    print(f"[CONFIG] Stage1={STAGE1_EPOCHS}/{STAGE1_PATIENCE}, Stage2={STAGE2_EPOCHS}/{STAGE2_PATIENCE}; "
          f"LR={STAGE1_MAX_LR}/{STAGE2_MAX_LR}; compile={ENABLE_COMPILE}")
    results, data = [], None
    for i, seed in enumerate(SEEDS):
        RUN_CACHE_DIR = str(Path(OUTPUT_ROOT) / f"seed_{seed}")
        Path(RUN_CACHE_DIR).mkdir(exist_ok=True)
        metrics_path = Path(RUN_CACHE_DIR) / f"test_metrics_seed_{seed}.json"
        if metrics_path.exists():
            saved = json.loads(metrics_path.read_text())
            if saved["config_sha256"] != CONFIG_SHA256 or saved["split_sha256"] != SPLIT_METADATA[seed]["split_sha256"]:
                raise RuntimeError("Saved seed result is incompatible. Use a new --output-dir.")
            if not (Path(RUN_CACHE_DIR) / f"test_predictions_seed_{seed}.csv").is_file():
                raise RuntimeError("Completed result lacks its prediction CSV; restore it or use a new output directory.")
            print(f"[SKIP] seed={seed}: compatible completed result")
            row = saved["metrics"]
        else:
            if data is None:
                data = load_data_and_plm()
            print(f"\n========== RUN {i + 1}/3 | SEED {seed} ==========")
            row = {"seed": seed, **{k: float(v) for k, v in run_cycle(seed, i, data).items()}}
            write_json(metrics_path, {"config_sha256": CONFIG_SHA256,
                       **SPLIT_METADATA[seed], "metrics": row})
        results.append(row)
        table = pd.DataFrame(results)
        table.to_csv(Path(OUTPUT_ROOT) / "metrics_per_seed.csv", index=False)
        summary = pd.DataFrame([
            {"metric": k, "mean": float(table[k].mean()),
             "std": float(table[k].std(ddof=1)), "n": int(table[k].count())}
            for k in ("MSE", "CI", "rm2", "Spearman", "Pearson")])
        summary.to_csv(Path(OUTPUT_ROOT) / "metrics_mean_std.csv", index=False)
        gc.collect()
        torch.cuda.empty_cache()
    print("\n[FINAL] Primary checkpoint: Stage-2 best validation MSE; raw KIBA scores")
    print(table[["seed", "MSE", "CI", "rm2", "Spearman", "Pearson"]].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"))
    for row in summary.itertuples():
        print(f"{row.metric}: {row.mean:.6f} ± {row.std:.6f} (n={row.n}, sample SD)")


if __name__ == "__main__":
    main()
