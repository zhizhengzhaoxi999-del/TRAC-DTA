#!/usr/bin/env python3
"""
Unified PLM feature extraction for TRAC-DTA (DAVIS, KIBA, or custom datasets).

Extracts frozen token-level MoLFormer (768-d, max length 512) and residue-level
ESM-2 3B (2,560-d, max length 1,024) embeddings and saves them in the exact
tensor format expected by TRAC-DTA training and evaluation scripts.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MAX_LEN_DRUG = 512
MAX_LEN_PROT = 1024
DEFAULT_DRUG_MODEL = "ibm/MoLFormer-XL-both-10pct"
DEFAULT_PROT_MODEL = "facebook/esm2_t36_3B_UR50D"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_drug_model(model_name_or_path: str, device: torch.device):
    print(f"[INFO] Loading drug language model: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=True)
    return tokenizer, model.to(device).eval()


def load_prot_model(model_name_or_path: str, device: torch.device, use_fp16: bool = True):
    print(f"[INFO] Loading protein language model: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    model = AutoModel.from_pretrained(model_name_or_path, torch_dtype=dtype)
    return tokenizer, model.to(device).eval()


@torch.no_grad()
def extract_embeddings_and_masks(
    sequences,
    tokenizer,
    model,
    device: torch.device,
    batch_size: int,
    is_protein: bool = False,
):
    embeddings = []
    masks = []
    model.eval()
    max_len_limit = MAX_LEN_PROT if is_protein else MAX_LEN_DRUG
    label = "Prot" if is_protein else "Drug"

    for start in tqdm(range(0, len(sequences), batch_size), desc=f"Extracting ({label})"):
        batch_seqs = sequences[start : start + batch_size]
        inputs = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len_limit,
            return_attention_mask=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        masks.append(inputs["attention_mask"].cpu())

        if is_protein:
            outputs = model(**inputs, output_hidden_states=True)
            emb = outputs.hidden_states[-1]
        else:
            outputs = model(**inputs)
            emb = outputs.last_hidden_state

        embeddings.append(emb.float().cpu())

    feat_dim = embeddings[0].shape[2]
    total_samples = sum(t.shape[0] for t in embeddings)
    final_feats = torch.zeros((total_samples, max_len_limit, feat_dim), dtype=torch.float32)
    final_masks = torch.zeros((total_samples, max_len_limit), dtype=torch.float32)

    offset = 0
    for batch_feat, batch_mask in zip(embeddings, masks):
        bsz, seq_len, _ = batch_feat.shape
        final_feats[offset : offset + bsz, :seq_len, :] = batch_feat
        final_masks[offset : offset + bsz, :seq_len] = batch_mask
        offset += bsz

    return final_feats, final_masks


def parse_args():
    parser = argparse.ArgumentParser(description="Extract MoLFormer and ESM-2 embeddings for TRAC-DTA.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="KIBA",
        choices=["KIBA", "DAVIS"],
        help="Benchmark dataset name under Data/ (ignored if --data-dir is set).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Custom directory containing drug_smiles.json and protein_seq.json.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .pt file path (default: <data_dir>/plm_features_SOTA/plm_embeddings_sota_final.pt).",
    )
    parser.add_argument("--drug-model", type=str, default=DEFAULT_DRUG_MODEL, help="Hugging Face repo ID or local path for MoLFormer.")
    parser.add_argument("--prot-model", type=str, default=DEFAULT_PROT_MODEL, help="Hugging Face repo ID or local path for ESM-2.")
    parser.add_argument("--drug-batch-size", type=int, default=24, help="Batch size for drug SMILES encoding.")
    parser.add_argument("--prot-batch-size", type=int, default=8, help="Batch size for protein sequence encoding.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    parser.add_argument("--fp32-prot", action="store_true", help="Load ESM-2 in float32 instead of float16 on CUDA.")
    parser.add_argument("--hf-endpoint", type=str, default=None, help="Optional custom Hugging Face endpoint URL.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir) if args.data_dir else (repo_root / "Data" / args.dataset)
    drug_json = data_dir / "drug_smiles.json"
    prot_json = data_dir / "protein_seq.json"

    if not drug_json.exists() or not prot_json.exists():
        raise FileNotFoundError(f"Expected drug_smiles.json and protein_seq.json in {data_dir}")

    output_file = Path(args.output) if args.output else (data_dir / "plm_features_SOTA" / "plm_embeddings_sota_final.pt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"[INFO] Data directory : {data_dir}")
    print(f"[INFO] Output file    : {output_file}")
    print(f"[INFO] Device         : {device}")

    with drug_json.open("r", encoding="utf-8") as f:
        d_data = json.load(f)
    with prot_json.open("r", encoding="utf-8") as f:
        p_data = json.load(f)

    # Sort keys deterministically to match Y.txt row/column alignment
    d_keys = sorted(d_data.keys())
    p_keys = sorted(p_data.keys())
    drugs = [d_data[k] for k in d_keys]
    prots = [p_data[k] for k in p_keys]

    drug_id2idx = {k: i for i, k in enumerate(d_keys)}
    prot_id2idx = {k: i for i, k in enumerate(p_keys)}

    d_tok, d_model = load_drug_model(args.drug_model, device)
    print(f"[INFO] Extracting drug embeddings (N={len(drugs)})...")
    d_emb, d_mask = extract_embeddings_and_masks(
        drugs, d_tok, d_model, device=device, batch_size=args.drug_batch_size, is_protein=False
    )
    del d_model, d_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()

    p_tok, p_model = load_prot_model(args.prot_model, device, use_fp16=not args.fp32_prot)
    print(f"[INFO] Extracting protein embeddings (N={len(prots)})...")
    p_emb, p_mask = extract_embeddings_and_masks(
        prots, p_tok, p_model, device=device, batch_size=args.prot_batch_size, is_protein=True
    )
    del p_model, p_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "drug_feats": d_emb,
        "drug_masks": d_mask,
        "prot_feats": p_emb,
        "prot_masks": p_mask,
        "drug_ids": d_keys,
        "prot_ids": p_keys,
        "drug_id2idx": drug_id2idx,
        "prot_id2idx": prot_id2idx,
        "model_info": {
            "drug_model": args.drug_model,
            "prot_model": args.prot_model,
            "padding_strategy": "fixed_max_len",
            "max_len_drug": MAX_LEN_DRUG,
            "max_len_prot": MAX_LEN_PROT,
        },
    }
    torch.save(payload, output_file)
    print(f"[DONE] Saved PLM embeddings to {output_file}")
    print(f"       drug_feats={tuple(d_emb.shape)}, prot_feats={tuple(p_emb.shape)}")


if __name__ == "__main__":
    main()
