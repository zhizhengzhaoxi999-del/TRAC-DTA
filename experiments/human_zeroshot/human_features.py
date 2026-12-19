"""Generate only unseen Human entity PLM features, fixed generation seed 430."""
import gc
import json
from pathlib import Path

import numpy as np
import torch

from common import ROOT, SEED, sha, identity, save_json, source_data, checked_human


def feature_maps(source):
    drugs, proteins = {}, {}
    for name, smi in zip(source['drug_ids'], source['canonical_smiles']):
        drugs.setdefault(smi, str(name))
    for name, seq in zip(source['protein_ids'], source['sequences']):
        proteins.setdefault(seq, str(name))
    return drugs, proteins


def generate(drug_location, protein_location, allow_download=False):
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    from huggingface_hub import snapshot_download
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError('Generate PLM features in the CUDA environment.')
    audit = json.loads((ROOT / 'work/preparation.json').read_text())
    cache_path = Path(audit['feature_cache_path'])
    meta_path = ROOT / 'work/trac/feature_cache_metadata.json'
    if not meta_path.exists():
        raise RuntimeError('Train TRAC first; its cache identity must be recorded.')
    meta = json.loads(meta_path.read_text())
    cache_sha = sha(cache_path)
    if cache_sha != meta['sha256']:
        raise RuntimeError('KIBA feature cache differs from the one used in TRAC training.')
    cache = torch.load(cache_path, map_location='cpu', mmap=True, weights_only=False)
    source = source_data()
    rows = checked_human()
    old_drugs, old_proteins = feature_maps(source)
    new_drugs = sorted({r['smiles'] for r in rows} - set(old_drugs))
    new_proteins = sorted({r['sequence'] for r in rows} - set(old_proteins))
    folder = ROOT / 'work/plm'
    folder.mkdir(exist_ok=True)
    report = dict(seed=SEED, source_cache_sha256=cache_sha, Human_csv_sha256=audit['human_csv_sha256'],
                  new_drugs=len(new_drugs), new_proteins=len(new_proteins),
                  reused_drugs=len({r['smiles'] for r in rows} & set(old_drugs)),
                  reused_proteins=len({r['sequence'] for r in rows} & set(old_proteins)),
                  generation='sorted entity strings; MoLFormer FP32 batches of 24, ESM-2 3B FP16 batches of 1; longest batch padding, fixed final lengths',
                  feature_seed_selection=False, probe_results=[], models={}, source_cache_model_info=cache.get('model_info'),
                  torch_version=torch.__version__, transformers_version=transformers.__version__)
    prior = folder / 'report.json'
    if prior.exists():
        previous = json.loads(prior.read_text())
        for key in ('source_cache_sha256', 'Human_csv_sha256', 'seed'):
            if previous[key] != report[key]:
                raise RuntimeError('PLM output provenance changed; use a fresh experiment directory.')
    for protein, location, texts in ((False, drug_location, new_drugs), (True, protein_location, new_proteins)):
        kind, length, dim = ('protein', 1024, 2560) if protein else ('drug', 512, 768)
        if not texts:
            continue
        path = Path(location).expanduser()
        try:
            snapshot = str(path.resolve()) if path.is_dir() else snapshot_download(location, local_files_only=True)
            kwargs = dict(local_files_only=True, trust_remote_code=not protein)
            tokenizer = AutoTokenizer.from_pretrained(snapshot, **kwargs)
            model = AutoModel.from_pretrained(snapshot, **kwargs, **({'torch_dtype': torch.float16} if protein else {}))
            origin = dict(requested=location, snapshot=snapshot)
        except Exception as exc:
            if not allow_download or path.is_dir():
                raise RuntimeError('Missing complete PLM snapshot: ' + location + '. Use --drug-model/--protein-model local directories or --download-models.') from exc
            revision = 'compat-v4' if not protein and int(transformers.__version__.split('.')[0]) < 5 else None
            config = AutoConfig.from_pretrained(location, revision=revision, trust_remote_code=not protein)
            revision = getattr(config, '_commit_hash', None) or revision
            kwargs = dict(revision=revision, trust_remote_code=not protein)
            tokenizer = AutoTokenizer.from_pretrained(location, **kwargs)
            model = AutoModel.from_pretrained(location, **kwargs, **({'torch_dtype': torch.float16} if protein else {}))
            origin = dict(requested=location, revision=revision)
        model = model.cuda().eval()
        origin['deterministic_eval'] = getattr(model.config, 'deterministic_eval', None)
        report['models'][kind] = origin

        def encode(batch):
            inp = tokenizer(batch, return_tensors='pt', padding='longest', truncation=True,
                            max_length=length, return_attention_mask=True)
            inp = {k: v.cuda() for k, v in inp.items()}
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True).hidden_states[-1] if protein else model(**inp).last_hidden_state
            if out.shape[-1] != dim:
                raise RuntimeError('Incorrect PLM output dimension: ' + kind)
            if not torch.isfinite(out).all():
                raise RuntimeError('Nonfinite generated PLM features: ' + kind)
            return out.float().cpu(), inp['attention_mask'].float().cpu()

        # Label-free short and long source probes; source ID mappings, not tensor order assumptions.
        entries = sorted(zip(source['protein_ids' if protein else 'drug_ids'], source['sequences' if protein else 'smiles']),
                         key=lambda x: (len(x[1]), x[0]))
        for name, text in (entries[0], entries[-1]):
            actual, mask = encode([str(text)])
            index = int(cache['prot_id2idx' if protein else 'drug_id2idx'][str(name)])
            expected_mask = cache['prot_masks' if protein else 'drug_masks'][index, :length].float()
            aligned = torch.zeros_like(expected_mask)
            aligned[:mask.shape[1]] = mask[0]
            if not torch.equal(aligned, expected_mask):
                raise RuntimeError(kind + ' source-cache tokenizer/mask mismatch.')
            valid = mask[0].bool()
            cached = cache['prot_feats' if protein else 'drug_feats'][index, :mask.shape[1]].float()[valid]
            x, y = actual[0][valid].double().flatten(), cached.double().flatten()
            relative = float((x - y).norm() / y.norm().clamp_min(1e-30))
            cosine = float(torch.nn.functional.cosine_similarity(x[None], y[None]).item())
            stochastic = not protein and origin['deterministic_eval'] is False
            report['probe_results'].append(dict(kind=kind, entity_id=str(name), relative_RMSE=relative,
                                                cosine=cosine, cache_identity_required=not stochastic))
            if not np.isfinite([relative, cosine]).all() or (not stochastic and (relative > .01 or cosine < .9999)):
                raise RuntimeError(kind + ' source-cache numerical comparison failed.')
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        batch_size = 1 if protein else 24
        # Recompute the complete fixed drug order on resume: skipping stochastic forwards would alter RNG consumption.
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            feats, masks = encode(batch)
            for i, text in enumerate(batch):
                f = torch.zeros((length, dim), dtype=torch.float16 if protein else torch.float32)
                m = torch.zeros(length)
                f[:feats.shape[1]] = feats[i]
                m[:masks.shape[1]] = masks[i]
                destination = folder / (kind + '_' + identity(text) + '.pt')
                temporary = destination.with_suffix('.tmp')
                torch.save(dict(text=text, features=f, mask=m, seed=SEED,
                                source_cache_sha256=cache_sha, Human_csv_sha256=audit['human_csv_sha256']), temporary)
                temporary.replace(destination)
            print(kind, min(start + batch_size, len(texts)), '/', len(texts), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    report.update(status='completed', historical_stochastic_drug_RNG_recovered=False)
    save_json(folder / 'report.json', report)
    print('Human PLM features completed. No labels were inputs to the PLMs.', flush=True)
