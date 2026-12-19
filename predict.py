#!/usr/bin/env python3
"""
Standalone inference CLI for TRAC-DTA on arbitrary SMILES and protein sequences.

Supports:
  1. Single-pair prediction via --smiles and --sequence (plus optional up to 4
     same-target reference SMILES via --ref-smiles; reference affinity labels are
     NOT required at inference).
  2. Batch CSV prediction via --input-csv and --output-csv.
     Required columns: smiles, sequence
     Optional column : ref_smiles (semicolon-separated SMILES, up to 4 per row)

When no same-target reference SMILES are supplied, the Stage 2 residual gate
collapses to zero and the model returns the standalone Stage 1 prediction (y_ABS)
directly, matching the reference-free fallback protocol described in the paper.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.amp import autocast
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trac_dta.model import (  # noqa: E402
    DRUG_FEAT_DIM_RAW,
    PAIR_DIM,
    PROT_FEAT_DIM_RAW,
    REL_K,
    TRAC_DTA_Model,
    build_drug_graph,
    build_prot_graph,
    prepad_graphs,
    process_graph,
)

MAX_LEN_DRUG = 512
MAX_LEN_PROT = 1024
DEFAULT_DRUG_MODEL = "ibm/MoLFormer-XL-both-10pct"
DEFAULT_PROT_MODEL = "facebook/esm2_t36_3B_UR50D"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_checkpoint(model: TRAC_DTA_Model, checkpoint_path: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)}")

    # Strip torch.compile '_orig_mod.' prefix if present
    cleaned = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=True)


@torch.no_grad()
def encode_plm_unique(
    unique_items: List[str],
    model_name_or_path: str,
    device: torch.device,
    batch_size: int,
    is_protein: bool,
    fp32_prot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = MAX_LEN_PROT if is_protein else MAX_LEN_DRUG
    if is_protein:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        dtype = torch.float16 if (not fp32_prot and device.type == "cuda") else torch.float32
        encoder = AutoModel.from_pretrained(model_name_or_path, torch_dtype=dtype).to(device).eval()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        encoder = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=True).to(device).eval()

    chunks_feat, chunks_mask = [], []
    for start in range(0, len(unique_items), batch_size):
        batch = unique_items[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
            return_attention_mask=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        chunks_mask.append(inputs["attention_mask"].cpu())
        if is_protein:
            out = encoder(**inputs, output_hidden_states=True)
            emb = out.hidden_states[-1]
        else:
            out = encoder(**inputs)
            emb = out.last_hidden_state
        chunks_feat.append(emb.float().cpu())

    del encoder, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    feat_dim = chunks_feat[0].shape[2]
    total = len(unique_items)
    feats = torch.zeros((total, max_len, feat_dim), dtype=torch.float32)
    masks = torch.zeros((total, max_len), dtype=torch.float32)
    offset = 0
    for f_chunk, m_chunk in zip(chunks_feat, chunks_mask):
        bsz, seq_len, _ = f_chunk.shape
        feats[offset : offset + bsz, :seq_len, :] = f_chunk
        masks[offset : offset + bsz, :seq_len] = m_chunk
        offset += bsz
    return feats, masks


def build_graphs_for_unique(
    unique_smiles: List[str], unique_seqs: List[str]
) -> Dict[str, torch.Tensor]:
    drug_graphs = [process_graph(build_drug_graph(smi)) for smi in unique_smiles]
    prot_graphs = [process_graph(build_prot_graph(seq)) for seq in unique_seqs]

    dX, dA_raw, dM, dA_norm = prepad_graphs(drug_graphs, DRUG_FEAT_DIM_RAW)
    pX, pA_raw, pM, pA_norm = prepad_graphs(prot_graphs, PROT_FEAT_DIM_RAW)

    return {
        "dX": dX,
        "dA_bool": (dA_raw > 0),
        "dM": dM,
        "dA_norm": dA_norm,
        "pX": pX,
        "pA_bool": (pA_raw > 0),
        "pM": pM,
        "pA_norm": pA_norm,
    }


def slice_batch_inputs(
    d_indices: List[int],
    p_indices: List[int],
    d_plm: torch.Tensor,
    d_mask: torch.Tensor,
    p_plm: torch.Tensor,
    p_mask: torch.Tensor,
    graphs: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    bd = torch.tensor(d_indices, dtype=torch.long)
    bp = torch.tensor(p_indices, dtype=torch.long)
    real_d = max(1, int(graphs["dM"][bd].sum(dim=1).max().item()))
    real_p = max(1, int(graphs["pM"][bp].sum(dim=1).max().item()))

    return {
        "d_plm": d_plm[bd].to(device),
        "d_mask": d_mask[bd].to(device),
        "p_plm": p_plm[bp].to(device),
        "p_mask": p_mask[bp].to(device),
        "dx": graphs["dX"][bd][:, :real_d].to(device),
        "dadj_norm": graphs["dA_norm"][bd][:, :real_d, :real_d].to(device=device, dtype=torch.float32),
        "dadj_bool": graphs["dA_bool"][bd][:, :real_d, :real_d].to(device),
        "dnode_mask": graphs["dM"][bd][:, :real_d].to(device),
        "px": graphs["pX"][bp][:, :real_p].to(device),
        "padj_norm": graphs["pA_norm"][bp][:, :real_p, :real_p].to(device=device, dtype=torch.float32),
        "padj_bool": graphs["pA_bool"][bp][:, :real_p, :real_p].to(device),
        "pnode_mask": graphs["pM"][bp][:, :real_p].to(device),
    }


@torch.no_grad()
def predict_pairs(
    records: List[Dict[str, object]],
    checkpoint_path: Path,
    drug_model: str,
    prot_model: str,
    device: torch.device,
    batch_size: int = 32,
    plm_batch_size: int = 8,
    use_fp32: bool = False,
    calibration_scale: float = 1.0,
) -> List[Dict[str, object]]:
    # Deduplicate all query + reference SMILES and protein sequences
    unique_smiles: List[str] = []
    smiles_to_idx: Dict[str, int] = {}
    unique_seqs: List[str] = []
    seq_to_idx: Dict[str, int] = {}

    def register_smiles(smi: str) -> int:
        if smi not in smiles_to_idx:
            smiles_to_idx[smi] = len(unique_smiles)
            unique_smiles.append(smi)
        return smiles_to_idx[smi]

    def register_seq(seq: str) -> int:
        if seq not in seq_to_idx:
            seq_to_idx[seq] = len(unique_seqs)
            unique_seqs.append(seq)
        return seq_to_idx[seq]

    indexed = []
    for rec in records:
        q_d = register_smiles(str(rec["smiles"]).strip())
        q_p = register_seq(str(rec["sequence"]).strip())
        ref_list = [s.strip() for s in rec.get("ref_smiles", []) if s.strip()][:REL_K]
        ref_ds = [register_smiles(s) for s in ref_list]
        indexed.append((q_d, q_p, ref_ds))

    print(
        f"[INFO] Encoding {len(unique_smiles)} unique compound(s) and "
        f"{len(unique_seqs)} unique protein sequence(s)..."
    )
    d_plm, d_mask = encode_plm_unique(
        unique_smiles, drug_model, device=device, batch_size=max(1, plm_batch_size), is_protein=False
    )
    p_plm, p_mask = encode_plm_unique(
        unique_seqs,
        prot_model,
        device=device,
        batch_size=max(1, min(plm_batch_size, 8)),
        is_protein=True,
        fp32_prot=use_fp32,
    )
    graphs = build_graphs_for_unique(unique_smiles, unique_seqs)

    model = TRAC_DTA_Model().to(device).eval()
    load_checkpoint(model, checkpoint_path)
    print(f"[INFO] Loaded TRAC-DTA checkpoint strictly from {checkpoint_path}")

    amp_enabled = (device.type == "cuda") and (not use_fp32)
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    # Pre-encode any unique (ref_drug, target) pairs once via Stage 1 encode_only
    unique_ref_pairs: List[Tuple[int, int]] = []
    ref_pair_to_slot: Dict[Tuple[int, int], int] = {}
    for _, q_p, ref_ds in indexed:
        for r_d in ref_ds:
            key = (r_d, q_p)
            if key not in ref_pair_to_slot:
                ref_pair_to_slot[key] = len(unique_ref_pairs)
                unique_ref_pairs.append(key)

    ref_embeddings: Optional[torch.Tensor] = None
    if unique_ref_pairs:
        ref_emb_chunks = []
        for start in range(0, len(unique_ref_pairs), batch_size):
            chunk = unique_ref_pairs[start : start + batch_size]
            inputs = slice_batch_inputs(
                [c[0] for c in chunk],
                [c[1] for c in chunk],
                d_plm,
                d_mask,
                p_plm,
                p_mask,
                graphs,
                device,
            )
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                _, _, z_pair = model.encode_only(**inputs)
            ref_emb_chunks.append(z_pair.float().cpu())
        ref_embeddings = torch.cat(ref_emb_chunks, dim=0)

    results: List[Dict[str, object]] = []
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        bsz = len(chunk)
        inputs = slice_batch_inputs(
            [c[0] for c in chunk],
            [c[1] for c in chunk],
            d_plm,
            d_mask,
            p_plm,
            p_mask,
            graphs,
            device,
        )

        ext_ref_z = torch.zeros((bsz, REL_K, PAIR_DIM), dtype=torch.float32, device=device)
        ref_valid = torch.zeros((bsz, REL_K), dtype=torch.bool, device=device)
        if ref_embeddings is not None:
            for i, (_, q_p, ref_ds) in enumerate(chunk):
                for slot, r_d in enumerate(ref_ds):
                    emb_idx = ref_pair_to_slot[(r_d, q_p)]
                    ext_ref_z[i, slot] = ref_embeddings[emb_idx].to(device)
                    ref_valid[i, slot] = True

        with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            final_pred, abs_pred, _, _, _, _, gate, delta = model(
                **inputs,
                ref_valid=ref_valid,
                external_ref_z=ext_ref_z,
                calibration_scale=calibration_scale,
                absolute_only=False,
            )

        final_np = final_pred.float().cpu().numpy()
        abs_np = abs_pred.float().cpu().numpy()
        gate_np = gate.float().cpu().numpy()
        delta_np = delta.float().cpu().numpy()

        for i in range(bsz):
            orig = records[start + i]
            n_refs = len(chunk[i][2])
            row_out = dict(orig)
            row_out.pop("ref_smiles", None)
            row_out.update(
                {
                    "abs_pred": round(float(abs_np[i]), 6),
                    "final_pred": round(float(final_np[i]), 6),
                    "residual_delta": round(float(delta_np[i]), 6),
                    "gate": round(float(gate_np[i]), 6),
                    "num_references": n_refs,
                    "mode": "stage2_corrected" if n_refs > 0 else "stage1_fallback",
                }
            )
            results.append(row_out)

    return results


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="TRAC-DTA inference for arbitrary compound SMILES and protein sequences."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained TRAC-DTA .pth checkpoint.")

    # Single-pair inputs
    parser.add_argument("--smiles", type=str, default=None, help="Query ligand SMILES string (single-pair mode).")
    parser.add_argument("--sequence", type=str, default=None, help="Target protein amino-acid sequence (single-pair mode).")
    parser.add_argument(
        "--ref-smiles",
        type=str,
        nargs="*",
        default=[],
        help="Optional up to 4 same-target reference ligand SMILES (no reference affinity labels required).",
    )

    # Batch CSV inputs
    parser.add_argument("--input-csv", type=str, default=None, help="Batch input CSV with columns: smiles, sequence[, ref_smiles].")
    parser.add_argument("--output-csv", type=str, default=None, help="Batch output CSV path.")

    # Model & runtime options
    parser.add_argument("--drug-model", type=str, default=DEFAULT_DRUG_MODEL, help="MoLFormer repo ID or local snapshot path.")
    parser.add_argument("--prot-model", type=str, default=DEFAULT_PROT_MODEL, help="ESM-2 3B repo ID or local snapshot path.")
    parser.add_argument("--batch-size", type=int, default=32, help="TRAC-DTA forward batch size.")
    parser.add_argument("--plm-batch-size", type=int, default=8, help="Batch size for online PLM encoding.")
    parser.add_argument("--calibration-scale", type=float, default=1.0, help="Scaling factor on Stage 2 residual update.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    parser.add_argument("--fp32", action="store_true", help="Force full FP32 inference (disables AMP).")
    parser.add_argument("--hf-endpoint", type=str, default=None, help="Optional custom Hugging Face endpoint URL.")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    if args.input_csv:
        records = []
        with open(args.input_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if "smiles" not in (reader.fieldnames or []) or "sequence" not in (reader.fieldnames or []):
                raise ValueError("Input CSV must contain 'smiles' and 'sequence' columns.")
            for row in reader:
                refs_raw = row.get("ref_smiles", "") or ""
                row["ref_smiles"] = [s.strip() for s in refs_raw.split(";") if s.strip()][:REL_K]
                records.append(row)
    else:
        if not args.smiles or not args.sequence:
            raise ValueError("Provide either (--smiles and --sequence) or --input-csv.")
        records = [
            {
                "smiles": args.smiles,
                "sequence": args.sequence,
                "ref_smiles": list(args.ref_smiles[:REL_K]),
            }
        ]

    device = resolve_device(args.device)
    outputs = predict_pairs(
        records=records,
        checkpoint_path=Path(args.checkpoint),
        drug_model=args.drug_model,
        prot_model=args.prot_model,
        device=device,
        batch_size=args.batch_size,
        plm_batch_size=args.plm_batch_size,
        use_fp32=args.fp32,
        calibration_scale=args.calibration_scale,
    )

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(outputs[0].keys()) if outputs else []
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(outputs)
        print(f"[DONE] Wrote {len(outputs)} prediction(s) to {out_path}")
    else:
        print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, indent=2))


if __name__ == "__main__":
    main()
