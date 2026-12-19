"""Frozen source-trained models; a single common Human prediction/metric table."""
import gc
import importlib.util
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from common import ROOT, sha, identity, save_json, source_data, checked_human, binary_metrics, sse_digest
from human_features import feature_maps


def trac_predictions(rows, batch_size=2):
    if not torch.cuda.is_available():
        raise RuntimeError('Run the frozen TRAC predictor on the server GPU.')
    audit = json.loads((ROOT / 'work/preparation.json').read_text())
    report = json.loads((ROOT / 'work/plm/report.json').read_text())
    folder = ROOT / 'work/trac'
    if json.loads((folder / 'run_status.json').read_text())['status'] != 'completed':
        raise RuntimeError('TRAC source training did not complete.')
    cache_path = audit['feature_cache_path']
    if report['status'] != 'completed' or report['Human_csv_sha256'] != audit['human_csv_sha256']:
        raise RuntimeError('Human PLM preparation did not complete for the frozen list.')
    if report['source_cache_sha256'] != sha(cache_path):
        raise RuntimeError('KIBA cache changed after feature generation.')
    checkpoint = folder / 'stage2_best_final_mse_seed_430.pth'
    bank_path = folder / 'reference_bank_best-mse_seed_430.pt'
    recorded = next(r for r in json.loads((folder / 'checkpoint_manifest.json').read_text()) if r['selection'] == 'Best-MSE')
    if recorded['sha256'] != sha(checkpoint):
        raise RuntimeError('TRAC checkpoint changed after source selection.')
    spec = importlib.util.spec_from_file_location('trac_model', ROOT / 'train_trac_kiba.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TRAC_DTA_Model().cuda().eval()
    model.requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    cache = torch.load(cache_path, map_location='cpu', mmap=True, weights_only=False)
    bank = torch.load(bank_path, map_location='cpu', weights_only=False)
    if bank['checkpoint_sha256'] != sha(checkpoint):
        raise RuntimeError('Reference bank and predictor checkpoints differ.')
    source = source_data()
    if list(bank['protein_ids']) != list(source['protein_ids']):
        raise RuntimeError('Reference-bank target order differs from source order.')
    refs, mask = bank['fixed_reference_indices'].numpy(), bank['mask'].numpy().astype(bool)
    if not np.isin(refs[mask], source['train']).all():
        raise RuntimeError('Reference bank contains a nontraining pair.')
    targets = np.broadcast_to(np.arange(len(refs))[:, None], refs.shape)
    if not np.array_equal(source['protein_indices'][refs[mask]], targets[mask]):
        raise RuntimeError('Reference bank includes a different target.')
    old_drugs, old_proteins = feature_maps(source)
    ref_by_sequence = {}
    for i, seq in enumerate(source['sequences']):
        if mask[i].any():
            ref_by_sequence.setdefault(seq, i)
    dtype = module.AMP_TYPE

    @lru_cache(maxsize=32)
    def plm(text, protein):
        mapping, prefix = (old_proteins, 'prot') if protein else (old_drugs, 'drug')
        if text in mapping:
            index = int(cache[prefix + '_id2idx'][mapping[text]])
            limit = 1024 if protein else 512
            return torch.nan_to_num(cache[prefix + '_feats'][index, :limit].float()), cache[prefix + '_masks'][index, :limit].float()
        kind = 'protein' if protein else 'drug'
        value = torch.load(ROOT / 'work/plm' / (kind + '_' + identity(text) + '.pt'), map_location='cpu', weights_only=False)
        if value['text'] != text or value['seed'] != 430 or value['source_cache_sha256'] != report['source_cache_sha256'] or value['Human_csv_sha256'] != audit['human_csv_sha256']:
            raise RuntimeError('Unaligned/new PLM feature provenance.')
        return value['features'].float(), value['mask'].float()

    @lru_cache(maxsize=32)
    def graph(text, protein):
        g = module.build_prot_graph(text) if protein else module.build_drug_graph(text)
        x, a = module.process_graph(g)
        if x is None:
            raise RuntimeError('Cannot create an entity graph.')
        x, a = torch.from_numpy(x).float(), torch.from_numpy(a).float()
        aug = a + torch.eye(len(x))
        inv = aug.sum(1).pow(-.5)
        norm = (inv[:, None] * aug * inv[None, :]).half()
        return x, norm, a > 0

    predictions, availability = [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            inputs = {}
            for prefix, protein in (('d', False), ('p', True)):
                texts = [r['sequence'] if protein else r['smiles'] for r in chunk]
                features = [plm(s, protein) for s in texts]
                inputs[prefix + '_plm'] = torch.stack([f[0] for f in features]).cuda().to(dtype)
                inputs[prefix + '_mask'] = torch.stack([f[1] for f in features]).cuda().to(dtype)
                graphs = [graph(s, protein) for s in texts]
                n = max(len(g[0]) for g in graphs)
                x = torch.zeros(len(chunk), n, 21 if protein else 78)
                norm = torch.zeros(len(chunk), n, n)
                adj = torch.zeros(len(chunk), n, n, dtype=torch.bool)
                nodes = torch.zeros(len(chunk), n)
                for i, (xx, nn, aa) in enumerate(graphs):
                    size = len(xx)
                    x[i, :size] = xx
                    norm[i, :size, :size] = nn
                    adj[i, :size, :size] = aa
                    nodes[i, :size] = 1
                inputs[prefix + 'x'] = x.cuda()
                inputs[prefix + 'adj_norm'] = norm.cuda().to(dtype)
                inputs[prefix + 'adj_bool'] = adj.cuda()
                inputs[prefix + 'node_mask'] = nodes.cuda().to(dtype)
            z = torch.zeros(len(chunk), 4, 512, dtype=dtype, device='cuda')
            valid = torch.zeros(len(chunk), 4, dtype=torch.bool, device='cuda')
            for i, r in enumerate(chunk):
                target = ref_by_sequence.get(r['sequence'])
                availability.append(target is not None)
                if target is not None:
                    z[i] = bank['pair_embeddings'][target].to('cuda', dtype)
                    valid[i] = bank['mask'][target].cuda().bool()
            with torch.autocast('cuda', dtype=dtype):
                # Always take the model's FINAL output. With no valid reference, its gate is zero.
                out = model(**inputs, ref_valid=valid, external_ref_z=z)
            predictions.extend(out[0].float().cpu().tolist())
            print('TRAC-DTA Human', min(start + batch_size, len(rows)), '/', len(rows), flush=True)
    return predictions, availability, dict(checkpoint_sha256=sha(checkpoint), bank_sha256=sha(bank_path))


def baseline_predictions(name, rows, sse_path):
    from baselines import model_for, entity_tensors, Pairs, predict
    from torch.utils.data import DataLoader
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    folder = ROOT / 'work' / name
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest['status'] != 'completed' or manifest['source_npz_sha256'] != sha(ROOT / 'work/source.npz'):
        raise RuntimeError(name + ' source training incomplete or split mismatch.')
    checkpoint = folder / 'best_mse.pt'
    if manifest['checkpoint_sha256'] != sha(checkpoint):
        raise RuntimeError(name + ' checkpoint changed.')
    if name == 'smff' and manifest['SMFF_source_SSE_digest'] != sse_digest(source_data()['sequences'], sse_path):
        raise RuntimeError('SMFF source secondary structures changed after training.')
    chosen = torch.load(checkpoint, map_location='cpu', weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model_for(name).to(device).eval()
    model.load_state_dict(chosen['state_dict'], strict=True)
    model.requires_grad_(False)
    drugs = sorted({r['smiles'] for r in rows})
    proteins = sorted({r['sequence'] for r in rows})
    dmap, pmap = {s: i for i, s in enumerate(drugs)}, {s: i for i, s in enumerate(proteins)}
    f = entity_tensors(name, drugs, proteins, sse_path)
    di = np.asarray([dmap[r['smiles']] for r in rows])
    pi = np.asarray([pmap[r['sequence']] for r in rows])
    dataset = Pairs(f, name, di, pi, np.zeros(len(rows)), np.arange(len(rows)))
    scores, _ = predict(model, DataLoader(dataset, batch_size=32, shuffle=False), device)
    return scores.tolist(), dict(checkpoint_sha256=sha(checkpoint), source_validation_MSE=chosen['validation_MSE'])


def evaluate(sse_path, trac_batch=2):
    rows = checked_human()
    result = pd.DataFrame(rows)
    provenance = {}
    scores, available, provenance['TRAC-DTA'] = trac_predictions(rows, trac_batch)
    result['reference_available'] = available
    result['TRAC-DTA'] = scores
    gc.collect()
    torch.cuda.empty_cache()
    for name, title in (('deepdta', 'DeepDTA'), ('smff', 'SMFF-DTA')):
        result[title], provenance[title] = baseline_predictions(name, rows, sse_path)
        gc.collect()
        torch.cuda.empty_cache()
    metrics = []
    for group, selected in (('all', result), ('reference_available', result[result.reference_available]),
                            ('reference_unavailable', result[~result.reference_available])):
        for title in ('TRAC-DTA', 'DeepDTA', 'SMFF-DTA'):
            values = binary_metrics(selected.label, selected[title])
            metrics.append(dict(model=title, group=group, **values))
    result.to_csv(ROOT / 'work/Human_predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(ROOT / 'work/Human_comparison.csv', index=False)
    save_json(ROOT / 'work/Human_report.json', dict(status='completed', seed=430, Human_training=False,
                                                  score_direction='larger predicted KIBA score ranks stronger interaction; fixed, not selected using Human labels',
                                                  metrics=metrics, provenance=provenance,
                                                  limits=['Single training seed; not a multi-seed robustness claim.',
                                                          'Human evaluates binary interaction ranking, not affinity accuracy.',
                                                          'No exact source-pair overlap after canonical-isomeric-SMILES/exact-sequence exclusion; homologs may remain.',
                                                          'The no-reference case follows the complete TRAC model zero-correction rule.',
                                                          'Historical stochastic MoLFormer features are reused for known entities; new features use a prespecified seed.']))
    print(pd.DataFrame(metrics).query("group == 'all'").to_string(index=False), flush=True)
