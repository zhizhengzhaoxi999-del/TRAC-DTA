# KIBA single-seed training and external-evaluation preparation.
# Based on the uploaded TRAC-DTA V3.1 full model. Model/optimizer/loss settings
# are preserved; seed=split seed=430; KIBA scores are used unchanged.
# Entry: python run.py train --model trac
# KIBA scores are used unchanged. No pKd conversion.
# Requires the original KIBA JSON files, Y.txt, and KIBA PLM cache.

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description='TRAC-DTA KIBA seed 430: train and export reproducible external-evaluation inputs')
    parser.add_argument('--data-dir', default='Data/KIBA')
    parser.add_argument('--plm-path', help='Default: DATA_DIR/plm_features_SOTA/plm_embeddings_sota_final.pt')
    parser.add_argument('--output-dir', default='kiba_seed430_external')
    parser.add_argument('--label-scale', choices=('kiba-score',), default='kiba-score',
                        help='KIBA scores are used unchanged; no label conversion.')
    parser.add_argument('--check-only', action='store_true', help='Check input files and label statistics without loading PLM tensors or starting training')
    parser.add_argument('--disable-compile', action='store_true')
    parser.add_argument('--feature-script', action='append', default=[],
                        help='Optional original embedding-generation script to preserve; repeat for separate drug/protein scripts')
    return parser.parse_args(argv)


def read_kiba_inputs(data_dir, label_scale):
    data_dir = Path(data_dir)
    with (data_dir / 'drug_smiles.json').open(encoding='utf-8') as stream:
        drug_map = json.load(stream)
    with (data_dir / 'protein_seq.json').open(encoding='utf-8') as stream:
        protein_map = json.load(stream)
    drug_ids, protein_ids = sorted(drug_map), sorted(protein_map)
    if not drug_ids or not protein_ids:
        raise ValueError('Drug and protein dictionaries must be nonempty')
    # Preserve the uploaded project loader's sorted-ID matrix convention.
    raw_y = np.loadtxt(data_dir / 'Y.txt')
    original_shape = list(raw_y.shape)
    expected = (len(drug_ids), len(protein_ids))
    if raw_y.shape != expected and raw_y.shape == expected[::-1]:
        raw_y = raw_y.T
    if raw_y.shape != expected:
        raise ValueError(f'Y.txt shape {raw_y.shape} does not match drug/target counts {expected}')
    observed = ~np.isnan(raw_y)
    values = raw_y[observed]
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError('Observed labels must be nonempty and finite; only NaN marks missing pairs')
    label_info = {
        'source_scale': label_scale or 'UNCONFIRMED', 'training_scale': 'KIBA score',
        'raw_matrix_shape': original_shape, 'aligned_matrix_shape': list(raw_y.shape),
        'n_drugs': len(drug_ids), 'n_targets': len(protein_ids),
        'n_observed_pairs': int(values.size),
        'raw_min': float(values.min()), 'raw_median': float(np.median(values)),
        'raw_max': float(values.max()),
        'matrix_order': 'sorted JSON keys, matching the uploaded TRAC-DTA loader; Y.txt must use this order',
        'normalization': 'none', 'prediction_inverse_transform': 'identity; predictions are KIBA score',
    }
    y = raw_y.copy()
    if label_scale != 'kiba-score':
        raise ValueError('KIBA labels must be used as KIBA scores, without pKd conversion.')
    label_info['transform'] = 'identity; KIBA score is not pKd'
    drug_indices, protein_indices = np.where(observed)
    return (drug_ids, protein_ids, [drug_map[k] for k in drug_ids],
            [protein_map[k] for k in protein_ids], y,
            drug_indices.astype(np.int64), protein_indices.astype(np.int64), label_info)


def check_inputs(args):
    data_dir = Path(args.data_dir)
    plm_path = Path(args.plm_path) if args.plm_path else data_dir / 'plm_features_SOTA/plm_embeddings_sota_final.pt'
    required = [data_dir / 'drug_smiles.json', data_dir / 'protein_seq.json', data_dir / 'Y.txt', plm_path]
    required += [Path(path) for path in args.feature_script]
    missing = [str(path) for path in required if not path.is_file()]
    print('[INPUT CHECK]')
    for path in required:
        print(f"{'OK     ' if path.is_file() else 'MISSING'} {path}")
    if missing:
        print('Restore the listed KIBA inputs or set --data-dir / --plm-path. Training cannot recreate missing raw data or embeddings.')
        return False
    *_, labels = read_kiba_inputs(data_dir, args.label_scale)
    print(json.dumps(labels, ensure_ascii=False, indent=2))
    print('PLM file exists; tensor shapes/ID mappings are checked when training loads it.')
    print('Check-only does not verify the biological ownership of Y.txt rows; retain the original matrix/JSON pairing.')
    return True


ARGS = parse_arguments() if __name__ == '__main__' else parse_arguments([])
if __name__ == '__main__':
    if not check_inputs(ARGS):
        raise SystemExit(2)
    if ARGS.check_only:
        raise SystemExit(0)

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
from rdkit import Chem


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
DATA_PATH = str(Path(ARGS.data_dir).resolve())
PLM_FEAT_PATH = str(Path(ARGS.plm_path).resolve()) if ARGS.plm_path else os.path.join(DATA_PATH, "plm_features_SOTA", "plm_embeddings_sota_final.pt")

# Use a new graph cache to bind graph order to this run's exported entity order.
RUN_CACHE_DIR = str(Path(ARGS.output_dir).resolve())
BASE_GRAPH_CACHE_DIR = os.path.join(RUN_CACHE_DIR, "graph_cache")
GRAPH_CACHE_PATH = os.path.join(BASE_GRAPH_CACHE_DIR, "graphs_processed_maxspeed.pt")
FEATURE_METADATA = {}
ENTITY_IDS = None
LABEL_INFO = None
PAIR_TABLE = None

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
ENABLE_COMPILE = not ARGS.disable_compile
COMPILE_MODE = "default"
COMPILE_DYNAMIC = True
COMPILE_FULLGRAPH = False

# The same seed controls initialization and the original interaction split.
SEEDS = [430]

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


def load_data_and_plm():
    global ENTITY_IDS, LABEL_INFO, FEATURE_METADATA
    drug_ids, prot_ids, drugs, prots, y, drug_indices, prot_indices, LABEL_INFO = read_kiba_inputs(DATA_PATH, ARGS.label_scale)
    ENTITY_IDS = (drug_ids, prot_ids)
    print('[LABELS] ' + json.dumps(LABEL_INFO, ensure_ascii=False))
    plm_data = torch.load(PLM_FEAT_PATH, map_location='cpu', weights_only=False)
    d_id2idx, p_id2idx = plm_data['drug_id2idx'], plm_data['prot_id2idx']
    FEATURE_METADATA = {
        'path': PLM_FEAT_PATH, 'cache_keys': list(plm_data),
        'tensors': {k: {'shape': list(plm_data[k].shape), 'dtype': str(plm_data[k].dtype)}
                    for k in ('drug_feats', 'drug_masks', 'prot_feats', 'prot_masks')},
        'model_metadata_from_cache': {k: plm_data[k] for k in ('metadata', 'model_info', 'drug_model', 'protein_model', 'prot_model', 'model_name') if k in plm_data},
        'model_identity_note': 'Model identity cannot be inferred from embedding dimensions; preserve original generator scripts.',
        'max_lengths_used': {'drug': SMILES_MAX_LEN, 'protein': PROT_MAX_LEN},
    }
    for ids, mapping, feat_key, mask_key, dim in (
        (drug_ids, d_id2idx, 'drug_feats', 'drug_masks', PLM_DRUG_DIM),
        (prot_ids, p_id2idx, 'prot_feats', 'prot_masks', PLM_PROT_DIM),
    ):
        features, masks = plm_data[feat_key], plm_data[mask_key]
        if features.ndim != 3 or features.shape[-1] != dim or tuple(masks.shape) != tuple(features.shape[:2]):
            raise ValueError(f'Incompatible PLM shape: {feat_key}={tuple(features.shape)}, {mask_key}={tuple(masks.shape)}, expected dimension={dim}')
        indices = [int(mapping[k]) for k in ids]
        if min(indices) < 0 or max(indices) >= features.shape[0] or len(set(indices)) != len(indices):
            raise ValueError(f'Invalid or duplicated feature-cache IDs for {feat_key}')
    with open(os.path.join(RUN_CACHE_DIR, 'feature_id_maps.json'), 'w', encoding='utf-8') as stream:
        json.dump({'drug_id2idx': {str(k): int(v) for k, v in d_id2idx.items()},
                   'prot_id2idx': {str(k): int(v) for k, v in p_id2idx.items()}}, stream, indent=2)
    d_gather = torch.tensor([d_id2idx[k] for k in drug_ids], dtype=torch.long)
    p_gather = torch.tensor([p_id2idx[k] for k in prot_ids], dtype=torch.long)
    d_feat = plm_data['drug_feats'][d_gather, :SMILES_MAX_LEN].float()
    p_feat = plm_data['prot_feats'][p_gather, :PROT_MAX_LEN].float()
    d_mask = plm_data['drug_masks'][d_gather, :SMILES_MAX_LEN].float()
    p_mask = plm_data['prot_masks'][p_gather, :PROT_MAX_LEN].float()
    return (drugs, prots, torch.nan_to_num(d_feat), d_mask, torch.nan_to_num(p_feat), p_mask,
            torch.tensor(drug_indices, dtype=torch.long), torch.tensor(prot_indices, dtype=torch.long),
            torch.tensor(y[drug_indices, prot_indices], dtype=torch.float32))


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
        final_pred = abs_pred.float() + float(calibration_scale) * gate.float() * delta.float()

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
    """Exact CI in O(n log n) time and O(n) memory; no pair sampling."""
    del max_pairs
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(y) != len(p) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('CI requires aligned finite inputs.')
    if not len(y):
        return 0.0
    order = np.argsort(y, kind='stable')
    y = y[order]
    ranks = np.searchsorted(np.unique(p), p[order]) + 1
    tree = np.zeros(int(ranks.max()) + 1, dtype=np.int64)
    def prefix(i):
        count = 0
        while i > 0:
            count += int(tree[i])
            i -= i & -i
        return count
    concordant, pairs, start = 0.0, 0, 0
    while start < len(y):
        end = start + 1
        while end < len(y) and y[end] == y[start]:
            end += 1
        for rank in ranks[start:end]:
            rank = int(rank)
            lower = prefix(rank - 1)
            concordant += lower + 0.5 * (prefix(rank) - lower)
        pairs += start * (end - start)
        for rank in ranks[start:end]:
            i = int(rank)
            while i < len(tree):
                tree[i] += 1
                i += i & -i
        start = end
    return float(concordant / pairs) if pairs else 0.0


def calculate_rm2(y_true, y_pred):
    """Roy's rm2 using squared Pearson correlation, not sklearn R2."""
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size < 2 or not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        return float("nan")
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    pred_sst = np.sum((y_pred - np.mean(y_pred)) ** 2)
    if sst == 0 or pred_sst == 0:
        return float("nan")
    r2 = float(pearsonr(y_true, y_pred)[0] ** 2)
    k = np.sum(y_true * y_pred) / np.sum(y_pred ** 2)
    r02 = 1.0 - np.sum((y_true - k * y_pred) ** 2) / sst
    return float(r2 * (1.0 - np.sqrt(np.abs(r2 - r02))))


def compute_metrics(y_true, y_pred, threshold=BINARY_THRESHOLD):
    del threshold
    y_t = y_true.detach().float().cpu().numpy().flatten()
    y_p = y_pred.detach().float().cpu().numpy().flatten()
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
def evaluate(model, raw_model, eval_indices, G, fixed_refs_np, fixed_mask_np, num_proteins, desc="Eval", calibration_scale=1.0, prediction_path=None, reference_path=None):
    raw_model.eval(); model.eval()
    bank, bank_mask = build_reference_bank(raw_model, fixed_refs_np, fixed_mask_np, G, num_proteins)
    if reference_path is not None:
        torch.save({'pair_embeddings': bank.detach().cpu(), 'mask': bank_mask.detach().cpu(),
                    'fixed_reference_indices': torch.as_tensor(fixed_refs_np),
                    'protein_ids': list(ENTITY_IDS[1]), 'seed': 430,
                    'checkpoint_sha256': file_sha256(os.path.join(RUN_CACHE_DIR,
                        'stage2_best_final_mse_seed_430.pth' if 'best-mse' in str(reference_path) else 'stage2_best_final_ci_seed_430.pth')),
                    'reference_labels_are_inputs': False}, reference_path)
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
    if prediction_path is not None:
        frame = export_predictions(prediction_path, eval_indices, G, fixed_refs_np, fixed_mask_np,
                                   true_all, abs_all, final_all, gate_all, delta_all, relconf_all)
        metrics.update({'MAE': float(frame.absolute_error_final.mean()),
                        'RMSE': float(np.sqrt(metrics['MSE'])),
                        'AbsMAE': float(frame.absolute_error_abs.mean()),
                        'AbsRMSE': float(np.sqrt(metrics['AbsMSE']))})
    return metrics



# =============================================================================
# Export only: snapshots, exact split/reference identities, and compact archives
# =============================================================================
def write_json(path, value):
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def make_archive(include_weights=False):
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    root = Path(RUN_CACHE_DIR)
    suffix = '_results.zip' if include_weights else '_metadata.zip'
    target = root.with_name(root.name + suffix)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or 'graph_cache' in path.relative_to(root).parts:
                continue
            if not include_weights and path.suffix in ('.pt', '.pth'):
                continue
            archive.write(path, path.relative_to(root.parent))
    print(f'[EXPORTED] {target}')
    return str(target)


def validate_split_references(n_pairs, protein_indices, train, validation, test, refs, mask):
    joined = np.concatenate((train, validation, test))
    if len(joined) != n_pairs or not np.array_equal(np.sort(joined), np.arange(n_pairs)):
        raise ValueError('Train/validation/test must be a disjoint complete partition')
    if refs.ndim != 2 or refs.shape != mask.shape or refs.shape[0] <= int(np.max(protein_indices)):
        raise ValueError('Reference tensor dimensions do not match target indices')
    if not np.isin(refs[mask], train).all():
        raise ValueError('References must come exclusively from this training split')
    rows = np.broadcast_to(np.arange(refs.shape[0])[:, None], refs.shape)
    if not np.array_equal(protein_indices[refs[mask]], rows[mask]):
        raise ValueError('A reference has a different target from its query group')


def export_preparation(seed, drugs, proteins, drug_indices, protein_indices, affinities, train, validation, test, refs, mask):
    global PAIR_TABLE
    from common import verify_source_split
    verify_source_split(Path(__file__).resolve().parent / 'work', drug_ids=ENTITY_IDS[0], protein_ids=ENTITY_IDS[1],
                        drug_indices=drug_indices, protein_indices=protein_indices, affinities=affinities,
                        train=train, validation=validation, test=test)
    root = Path(RUN_CACHE_DIR)
    drug_ids, protein_ids = ENTITY_IDS
    validate_split_references(len(affinities), protein_indices, train, validation, test, refs, mask)
    snapshot = root / 'source_data'
    snapshot.mkdir()
    source_hashes = {}
    for name in ('drug_smiles.json', 'protein_seq.json', 'Y.txt'):
        origin = Path(DATA_PATH) / name
        shutil.copy2(origin, snapshot / name)
        source_hashes[name] = file_sha256(snapshot / name)
    shutil.copy2(__file__, root / 'training_script.py')
    # Include the original feature-generation code only when it is actually supplied.
    if ARGS.feature_script:
        folder = root / 'feature_generation_scripts'
        folder.mkdir()
        for index, filename in enumerate(ARGS.feature_script):
            shutil.copy2(filename, folder / f'{index:02d}_{Path(filename).name}')
    effective_y = read_kiba_inputs(DATA_PATH, ARGS.label_scale)[4]
    np.savetxt(snapshot / 'Y_training_kiba.txt', effective_y, fmt='%.10g')
    np.savez_compressed(root / f'split_and_references_seed_{seed}.npz',
                        train_indices=train, validation_indices=validation, test_indices=test,
                        fixed_references=refs, fixed_reference_mask=mask,
                        pair_drug_indices=drug_indices, pair_protein_indices=protein_indices,
                        affinities_kiba=affinities)
    drug_rows = []
    for index, (identifier, smiles) in enumerate(zip(drug_ids, drugs)):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f'Invalid drug SMILES for {identifier}; refusing placeholder graphs')
        drug_rows.append({'drug_index': index, 'drug_id': identifier, 'smiles': smiles,
                          'canonical_isomeric_smiles': Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)})
    pd.DataFrame(drug_rows).to_csv(root / 'drug_entities.csv', index=False)
    protein_rows = []
    for index, (identifier, sequence) in enumerate(zip(protein_ids, proteins)):
        if not sequence:
            raise ValueError(f'Empty target sequence for {identifier}')
        protein_rows.append({'protein_index': index, 'protein_id': identifier, 'sequence': sequence,
                             'sequence_length': len(sequence),
                             'sequence_sha256': hashlib.sha256(sequence.encode()).hexdigest()})
    pd.DataFrame(protein_rows).to_csv(root / 'protein_entities.csv', index=False)
    split_names = np.empty(len(affinities), dtype=object)
    for name, indices in (('train', train), ('validation', validation), ('test', test)):
        split_names[indices] = name
    PAIR_TABLE = pd.DataFrame({
        'pair_index': np.arange(len(affinities)), 'drug_index': drug_indices,
        'protein_index': protein_indices,
        'drug_id': [drug_ids[i] for i in drug_indices],
        'protein_id': [protein_ids[i] for i in protein_indices],
        'affinity_kiba': affinities, 'split': split_names,
    })
    PAIR_TABLE.to_csv(root / 'interactions_all_splits.csv', index=False)
    reference_rows = []
    for protein_index, slot in np.argwhere(mask):
        pair_index = int(refs[protein_index, slot])
        drug_index = int(drug_indices[pair_index])
        reference_rows.append({'protein_index': int(protein_index), 'protein_id': protein_ids[protein_index],
                               'reference_slot': int(slot), 'reference_pair_index': pair_index,
                               'drug_index': drug_index, 'drug_id': drug_ids[drug_index], 'source_split': 'train'})
    pd.DataFrame(reference_rows, columns=['protein_index', 'protein_id', 'reference_slot',
                                         'reference_pair_index', 'drug_index', 'drug_id', 'source_split']).to_csv(root / 'same_target_references.csv', index=False)
    counts = {name: np.bincount(protein_indices[indices], minlength=len(proteins))
              for name, indices in (('train', train), ('validation', validation), ('test', test))}
    pd.DataFrame({'protein_index': np.arange(len(proteins)), 'protein_id': protein_ids,
                  'n_train_pairs': counts['train'], 'n_validation_pairs': counts['validation'],
                  'n_test_pairs': counts['test'], 'n_fixed_references': mask.sum(1),
                  'reference_available': mask.any(1)}).to_csv(root / 'target_reference_summary.csv', index=False)
    print('[PROVENANCE] Hashing the original PLM cache once; tensors remain on the server.')
    feature_info = dict(FEATURE_METADATA)
    feature_info['sha256'] = file_sha256(PLM_FEAT_PATH)
    feature_info['size_bytes'] = Path(PLM_FEAT_PATH).stat().st_size
    write_json(root / 'feature_cache_metadata.json', feature_info)
    packages = {}
    for package in ('torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'networkx', 'rdkit', 'tqdm'):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = 'not reported by package metadata'
    configs = {key: value for key, value in globals().items()
               if key.isupper() and isinstance(value, (str, int, float, bool, list))}
    write_json(root / 'run_manifest.json', {
        'dataset': 'KIBA', 'seed': seed, 'split_seed': seed,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'split_protocol': 'random interaction split; original np.random.seed(seed), shuffle, floor boundaries',
        'nominal_train_validation_test_ratio': [0.8, 0.1, 0.1],
        'n_train': len(train), 'n_validation': len(validation), 'n_test': len(test),
        'source_data_sha256': source_hashes, 'training_script_sha256': file_sha256(root / 'training_script.py'),
        'labels': LABEL_INFO, 'configuration': configs, 'python': platform.python_version(), 'packages': packages,
        'rm2_formula': 'r2*(1-sqrt(abs(r2-r02))); r2=Pearson**2; corrected implementation',
        'stage2_initialization': 'Stage1 validation Best-CI, matching the original full model',
        'external_primary_checkpoint': 'stage2_best_final_mse_seed_430.pth; source-validation MSE, fixed before Human evaluation',
        'checkpoint_policy': 'Best-MSE and Best-CI are selected using the original validation split and exported separately',
        'reference_policy': 'fixed same-target TRAIN feature references only; reference affinity labels are not inference inputs',
        'final_composition': 'float32(ABS) + float32(gate)*float32(delta)',
        'graph_cache_policy': 'rebuilt from this run entity order; not included in either archive',
        'chemical_identity_policy': 'canonical isomeric SMILES only; salts/tautomers are not automatically collapsed',
        'determinism_note': 'Fixed seed reproduces the split/reference selection; original CUDA/AMP settings do not guarantee bitwise-identical training.',
        'feature_generator_scripts_supplied': list(ARGS.feature_script),
    })
    make_archive(include_weights=False)


def export_predictions(path, eval_indices, G, fixed_refs, fixed_mask, y_true, y_abs, y_final, gates, deltas, confidence):
    frame = PAIR_TABLE.iloc[np.asarray(eval_indices)].copy().reset_index(drop=True)
    if not np.array_equal(frame.pair_index.to_numpy(), np.asarray(eval_indices)):
        raise ValueError('Prediction row order does not match exported split indices')
    true = y_true.detach().float().cpu().numpy()
    if not np.allclose(frame.affinity_kiba.to_numpy(), true, rtol=1e-6, atol=1e-6):
        raise ValueError('Prediction labels are not aligned with interaction IDs')
    for name, tensor in (('y_true', y_true), ('y_abs', y_abs), ('y_final', y_final),
                         ('gate', gates), ('delta', deltas), ('reference_confidence', confidence)):
        frame[name] = tensor.detach().float().cpu().numpy()
    frame['absolute_error_abs'] = np.abs(frame.y_true - frame.y_abs)
    frame['absolute_error_final'] = np.abs(frame.y_true - frame.y_final)
    frame['absolute_error_gain'] = frame.absolute_error_abs - frame.absolute_error_final
    protein_indices = frame.protein_index.to_numpy(dtype=np.int64)
    frame['n_valid_references'] = fixed_mask[protein_indices].sum(1)
    for slot in range(fixed_refs.shape[1]):
        frame[f'reference_pair_index_{slot}'] = np.where(fixed_mask[protein_indices, slot], fixed_refs[protein_indices, slot], -1)
    frame.to_csv(path, index=False)
    return frame


class RunLog:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


# =============================================================================
# 11. Training cycle
# =============================================================================
def run_cycle(seed, run_idx, data):
    del run_idx
    drugs, prots, d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, aff = data
    seed_everything(seed)

    total_len = len(aff)
    indices = np.arange(total_len)
    np.random.shuffle(indices)
    split_1 = int(0.1 * total_len)
    split_2 = int(0.2 * total_len)
    te_idx = indices[:split_1]
    val_idx = indices[split_1:split_2]
    tr_idx = indices[split_2:]
    print(f"[SPLIT] train/val/test = {len(tr_idx)}/{len(val_idx)}/{len(te_idx)} | Seed={seed}")

    prot_indices_cpu = p_idx.cpu().numpy()
    sampler = TargetGroupedBatchSampler(tr_idx, prot_indices_cpu, batch_size=BATCH_SIZE,
                                         group_size=TARGET_GROUP_SIZE, seed=seed)
    steps_per_epoch = len(sampler)
    fixed_refs_np, fixed_mask_np = select_fixed_train_references(
        tr_idx, prot_indices_cpu, num_proteins=len(prots), k=REL_K, seed=seed)
    export_preparation(seed, drugs, prots, d_idx.numpy(), p_idx.numpy(), aff.numpy(),
                       tr_idx, val_idx, te_idx, fixed_refs_np, fixed_mask_np)
    G = prepare_resident_data(d_plm, d_mask, p_plm, p_mask, d_idx, p_idx, aff, drugs, prots)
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
    training_history = []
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
        training_history.append({'stage': 1, 'epoch': epoch + 1, **vm})
        pd.DataFrame(training_history).to_csv(os.path.join(RUN_CACHE_DIR, 'validation_history.csv'), index=False)
        mse_imp = vm["AbsMSE"] < best_abs_mse
        ci_imp = vm["AbsCI"] > best_abs_ci
        if mse_imp:
            best_abs_mse = float(vm["AbsMSE"])
            best_abs_mse_state = {k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}
            torch.save(best_abs_mse_state, stage1_best_path)
        if ci_imp:
            best_abs_ci = float(vm["AbsCI"])
            best_abs_ci_state = {k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}
            torch.save(best_abs_ci_state, stage1_best_ci_path)
        stale = 0 if (mse_imp or ci_imp) else stale + 1
        marker=(" *BEST-MSE*" if mse_imp else "")+(" *BEST-CI*" if ci_imp else "")
        print(f"S1 Ep {epoch+1:03d} | LR {opt1.param_groups[0]['lr']:.2e} | Loss {loss_sum/steps:.4f} | "
              f"MSE {mse_sum/steps:.4f} | Rank {rank_sum/steps:.4f} | CL {cl_sum/steps:.4f} | "
              f"Val ABS MSE/CI {vm['AbsMSE']:.4f}/{vm['AbsCI']:.4f} | BestMSE {best_abs_mse:.4f} | BestCI {best_abs_ci:.4f}{marker}")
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
                residual_target=(y.float()-abs_pred.detach().float())
                residual_pred=gate.float()*delta.float()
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
        training_history.append({'stage': 2, 'epoch': epoch + 1, **vm})
        pd.DataFrame(training_history).to_csv(os.path.join(RUN_CACHE_DIR, 'validation_history.csv'), index=False)
        mse_imp=vm["MSE"]<best_mse; ci_imp=vm["CI"]>best_ci
        if mse_imp:
            best_mse=float(vm["MSE"]); best_mse_state={k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}; torch.save(best_mse_state,stage2_best_mse_path)
        if ci_imp:
            best_ci=float(vm["CI"]); best_ci_state={k:v.detach().cpu().clone() for k,v in raw_model.state_dict().items()}; torch.save(best_ci_state,stage2_best_ci_path)
        stale=0 if (mse_imp or ci_imp) else stale+1
        marker=(" *BEST-MSE*" if mse_imp else "")+(" *BEST-CI*" if ci_imp else "")
        print(f"S2 Ep {epoch+1:03d} | LR {opt2.param_groups[0]['lr']:.2e} | Loss {loss_sum/steps:.4f} | "
              f"Residual {res_sum/steps:.4f} | Dir {dir_sum/steps:.4f} | Rel {rel_sum/steps:.4f} | FinalRank {frank_sum/steps:.4f} | "
              f"Gate {gate_sum/steps:.3f} | |Delta| {delta_sum/steps:.4f} | "
              f"Val ABS {vm['AbsMSE']:.4f}/{vm['AbsCI']:.4f} | FINAL {vm['MSE']:.4f}/{vm['CI']:.4f} | "
              f"GAIN {vm['GainMSE']:+.4f}/{vm['GainCI']:+.4f}{marker}")
        if stale>=STAGE2_PATIENCE:
            print("[Stage2] Early Stopping."); break

    print("\n========== FINAL TEST ==========")
    results={}
    checkpoint_records = []
    for tag,state,path in [("Best-MSE",best_mse_state,stage2_best_mse_path),("Best-CI",best_ci_state,stage2_best_ci_path)]:
        if state is None: state=torch.load(path,map_location="cpu")
        raw_model.load_state_dict(state,strict=True)
        tm=evaluate(model,raw_model,te_idx,G,fixed_refs_np,fixed_mask_np,len(prots),
                    desc=f"TEST-{tag} Seed{seed}",calibration_scale=1.0,
                    prediction_path=os.path.join(RUN_CACHE_DIR, f"test_predictions_{tag.lower()}_seed_{seed}.csv"),
                    reference_path=os.path.join(RUN_CACHE_DIR, f"reference_bank_{tag.lower()}_seed_{seed}.pt"))
        results[tag]=tm
        checkpoint_records.append({'selection': tag, 'checkpoint': os.path.basename(path),
                                   'sha256': file_sha256(path), 'original_test_metrics': tm,
                                   'reference_bank': f'reference_bank_{tag.lower()}_seed_{seed}.pt'})
        write_json(os.path.join(RUN_CACHE_DIR, 'checkpoint_manifest.json'), checkpoint_records)
        print(f"Seed {seed} {tag}: MSE {tm['MSE']:.4f} | CI {tm['CI']:.4f} | R2 {tm['R2']:.4f} | "
              f"rm2 {tm['rm2']:.4f} | Pearson {tm['Pearson']:.4f} | Spearman {tm['Spearman']:.4f} | "
              f"ABS {tm['AbsMSE']:.4f}/{tm['AbsCI']:.4f} | GAIN {tm['GainMSE']:+.4f}/{tm['GainCI']:+.4f}")

    out=dict(results["Best-MSE"])
    out.update({f"BestCI_{k}":v for k,v in results["Best-CI"].items()})
    return out

def train_main():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=" * 78)
    print("TRAC-DTA V3.1: TCFM + Interaction-aware Fusion + Error-aware Relational Ranking")
    print("=" * 78)
    print(
        f"Device={DEVICE} | AMP={AMP_TYPE} | Batch={BATCH_SIZE} | Group={TARGET_GROUP_SIZE} | "
        f"K={REL_K} | Stage1LR={STAGE1_MAX_LR:.1e} | Stage2LR={STAGE2_MAX_LR:.1e} | compile={ENABLE_COMPILE}"
    )
    print(
        f"V3 Stage1: MSE={STAGE1_ALPHA_MSE} Rank={STAGE1_ALPHA_RANK} CL={STAGE1_ALPHA_CL} | "
        f"Stage2: Residual={STAGE2_ALPHA_RESIDUAL} Direction={STAGE2_ALPHA_DIRECTION} Reliability={STAGE2_ALPHA_RELIABILITY} FinalRank={STAGE2_ALPHA_FINAL_RANK}"
    )

    data = load_data_and_plm()
    results = []

    for i, seed in enumerate(SEEDS):
        res = run_cycle(seed, i, data)
        row = {"Seed": seed, **res}
        results.append(row)

    df = pd.DataFrame(results)
    print("\nFinal Results")
    print(df.to_string(index=False))

    out_csv = os.path.join(RUN_CACHE_DIR, "trac_dta_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"[INFO] Saved results to {out_csv}")


def main():
    root = Path(RUN_CACHE_DIR)
    # A new directory prevents mixing checkpoints/splits from different attempts.
    root.mkdir(parents=True, exist_ok=False)
    Path(BASE_GRAPH_CACHE_DIR).mkdir()
    terminal_out, terminal_err = sys.stdout, sys.stderr
    with (root / 'training.log').open('w', encoding='utf-8', buffering=1) as log:
        sys.stdout, sys.stderr = RunLog(terminal_out, log), RunLog(terminal_err, log)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError('This resident-GPU training script requires CUDA. Use --check-only to inspect files on a CPU machine.')
            write_json(root / 'run_status.json', {'status': 'running', 'seed': 430})
            train_main()
            write_json(root / 'run_status.json', {'status': 'completed', 'seed': 430})
            make_archive(include_weights=False)
            make_archive(include_weights=True)
        except BaseException as error:
            write_json(root / 'run_status.json', {'status': 'failed', 'seed': 430,
                                                 'error_type': type(error).__name__, 'error': str(error)})
            traceback.print_exc()
            make_archive(include_weights=False)
            raise
        finally:
            sys.stdout, sys.stderr = terminal_out, terminal_err


if __name__ == '__main__':
    main()
