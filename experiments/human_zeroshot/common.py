"""Shared identities, fixed source split and label-free external preparation."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 430


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def fixed_split(n):
    order = np.random.RandomState(SEED).permutation(n)
    a, b = int(0.1 * n), int(0.2 * n)
    return order[b:], order[a:b], order[:a]


def canonical(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('Invalid SMILES: ' + smiles[:80])
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_source(data_dir):
    data_dir = Path(data_dir)
    drugs = json.loads((data_dir / 'drug_smiles.json').read_text())
    proteins = json.loads((data_dir / 'protein_seq.json').read_text())
    did, pid = sorted(drugs), sorted(proteins)
    y = np.loadtxt(data_dir / 'Y.txt')
    expected = (len(did), len(pid))
    if y.shape != expected and y.shape == expected[::-1]:
        y = y.T
    if y.shape != expected:
        raise ValueError('KIBA matrix shape differs from the sorted-ID convention of the uploaded model.')
    di, pi = np.where(~np.isnan(y))
    labels = y[di, pi].astype(np.float32)
    if len(labels) < 10 or not np.isfinite(labels).all():
        raise ValueError('Empty/invalid source labels.')
    if len(np.unique(labels)) <= 2:
        raise ValueError('Expected continuous KIBA scores, not binary labels.')
    dseq, pseq = [drugs[k] for k in did], [proteins[k] for k in pid]
    if any(s != s.strip().upper() or not s for s in pseq):
        raise ValueError('Source protein sequences must be nonempty uppercase strings; do not silently alter model inputs.')
    return dict(drug_ids=np.asarray(did), protein_ids=np.asarray(pid),
                smiles=np.asarray(dseq), sequences=np.asarray(pseq),
                canonical_smiles=np.asarray([canonical(s) for s in dseq]),
                drug_indices=di, protein_indices=pi, affinities=labels,
                **dict(zip(('train', 'validation', 'test'), fixed_split(len(labels)))))


def verify_source_split(work, **actual):
    with np.load(Path(work) / 'source.npz', allow_pickle=False) as saved:
        for key, value in actual.items():
            if not np.array_equal(saved[key], np.asarray(value)):
                raise ValueError('TRAC/source preparation mismatch: ' + key)


def load_sse(path):
    path = Path(path)
    if not path.exists():
        return {}, None
    obj = json.loads(path.read_text())
    if not obj.get('method') or not obj.get('source') or not isinstance(obj.get('by_sequence'), dict):
        raise ValueError('SSE JSON requires method, source and by_sequence; see README.')
    for seq, structure in obj['by_sequence'].items():
        if not isinstance(structure, str) or set(structure) - set('HEC'):
            raise ValueError('SSE must contain only H/E/C, indexed by the full input sequence.')
        if len(structure) not in (len(seq), min(len(seq), 1200)):
            raise ValueError('SSE/sequence length mismatch: ' + identity(seq))
    return obj['by_sequence'], {k: obj[k] for k in ('method', 'source')}


def sse_digest(sequences, path):
    mapping, info = load_sse(path)
    used = {str(s): mapping[str(s)][:1200] for s in sorted(set(sequences))}
    return identity(json.dumps(dict(metadata=info, by_sequence=used), sort_keys=True))


def clean_human(path, source, canonicalizer=canonical):
    """No prediction or score is available during selection; labels only deduplicate conflicts."""
    from alphabets import CHARISOSMISET, CHARPROTSET, CHARPHYCHESET
    source_pairs = {(source['canonical_smiles'][d], source['sequences'][p])
                    for d, p in zip(source['drug_indices'], source['protein_indices'])}
    records, excluded = defaultdict(list), []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 3 or fields[-1] not in ('0', '1'):
            raise ValueError(f'Human row {number}: expected SMILES SEQUENCE 0-or-1, three columns.')
        raw, seq, label = fields
        reason = None
        try:
            smi = canonicalizer(raw)
        except ValueError:
            reason = 'invalid_SMILES'
            smi = raw
        if set(smi[:100]) - set(CHARISOSMISET):
            reason = 'unsupported_SMILES_character'
        if not seq or set(seq) - (set(CHARPROTSET) & set(CHARPHYCHESET)):
            reason = 'unsupported_protein_character'
        if (smi, seq) in source_pairs:
            reason = 'pair_present_in_KIBA_any_split'
        row = dict(sample_id=f'h{number:06d}', source_line=number, raw_smiles=raw,
                   smiles=smi, sequence=seq, label=int(label))
        if reason:
            excluded.append(dict(row, reason=reason))
        else:
            records[(smi, seq)].append(row)
    result = []
    for group in records.values():
        if len({r['label'] for r in group}) != 1:
            excluded.extend(dict(r, reason='conflicting_duplicate_labels') for r in group)
        else:
            result.append(group[0])
            excluded.extend(dict(r, reason='duplicate_pair') for r in group[1:])
    result.sort(key=lambda r: r['source_line'])
    if {r['label'] for r in result} != {0, 1}:
        raise ValueError('Filtered Human must contain both classes.')
    return result, excluded


def prepare(project, human_file, sse_file):
    work = ROOT / 'work'
    work.mkdir(exist_ok=True)
    data = Path(project) / 'Data/KIBA'
    source_files = [data / n for n in ('drug_smiles.json', 'protein_seq.json', 'Y.txt')]
    cache = data / 'plm_features_SOTA/plm_embeddings_sota_final.pt'
    for p in source_files + [Path(human_file)]:
        if not p.is_file():
            raise FileNotFoundError(str(p))
    inputs = {str(p.resolve()): sha(p) for p in source_files + [Path(human_file)]}
    audit_file = work / 'preparation.json'
    if audit_file.exists() and json.loads(audit_file.read_text())['input_sha256'] != inputs:
        raise RuntimeError('Inputs changed. Use a fresh unpacked experiment directory; do not mix attempts.')
    source = load_source(data)
    if (work / 'source.npz').exists():
        verify_source_split(work, **source)
    else:
        np.savez_compressed(work / 'source.npz', **source)
    rows, exclusions = clean_human(human_file, source)
    pd.DataFrame(rows).to_csv(work / 'human_fixed.csv', index=False)
    pd.DataFrame(exclusions, columns=list(rows[0]) + ['reason']).to_csv(work / 'human_exclusions.csv', index=False)
    dups = Counter(source['sequences'].tolist())
    source_ref = np.bincount(source['protein_indices'][source['train']], minlength=len(source['sequences']))
    available = {seq for seq, n in zip(source['sequences'], source_ref) if n > 0}
    sse, sse_info = load_sse(sse_file)
    unique_source = sorted(set(source['sequences']))
    unique_human = sorted({r['sequence'] for r in rows})
    missing_source = [s for s in unique_source if s not in sse]
    missing_human = [s for s in unique_human if s not in sse]
    missing = sorted(set(missing_source + missing_human))
    with (work / 'secondary_structure_needed.fasta').open('w') as f:
        for seq in missing:
            f.write('>' + identity(seq) + '\n' + seq + '\n')
    report = dict(protocol='KIBA regression training -> frozen Human interaction discrimination', seed=SEED,
                  input_sha256=inputs, source_data_dir=str(data.resolve()), human_source_path=str(Path(human_file).resolve()),
                  feature_cache_path=str(cache.resolve()), feature_cache_exists=cache.is_file(),
                  source_counts={k: len(source[k]) for k in ('drug_ids', 'protein_ids', 'affinities', 'train', 'validation', 'test')},
                  source_label_min=float(source['affinities'].min()), source_label_max=float(source['affinities'].max()),
                  source_label_transform='identity; higher KIBA score ranks stronger interaction',
                  source_order='sorted JSON keys, uploaded loader convention; biological Y row/column ownership not independently verified here',
                  duplicate_source_sequences=sum(n - 1 for n in dups.values()),
                  human_pairs=len(rows), human_drugs=len({r['smiles'] for r in rows}), human_targets=len(unique_human),
                  human_class_counts=dict(Counter(str(r['label']) for r in rows)),
                  human_reference_available=sum(r['sequence'] in available for r in rows),
                  exclusion_counts=dict(Counter(r['reason'] for r in exclusions)),
                  overlap_identity='canonical isomeric SMILES + exact full sequence; no salt/tautomer collapse or homology exclusion',
                  human_csv_sha256=sha(work / 'human_fixed.csv'), source_npz_sha256=sha(work / 'source.npz'),
                  sse_path=str(Path(sse_file).resolve()), sse_metadata=sse_info,
                  SMFF_missing_KIBA_SSE=len(missing_source), SMFF_missing_Human_SSE=len(missing_human),
                  source_checkpoint_selection='validation MSE for all three final models; TRAC Stage1 Best-CI initialization preserved',
                  Human_training=False, Human_threshold_tuning=False,
                  primary_metrics=['AUROC', 'AUPRC_AP'], secondary_metric='AUPRC_trapezoid',
                  feature_generation_seed=SEED, feature_seed_selection=False)
    save_json(audit_file, report)
    return report


def source_data():
    audit = ROOT / 'work/preparation.json'
    if audit.exists() and sha(ROOT / 'work/source.npz') != json.loads(audit.read_text())['source_npz_sha256']:
        raise RuntimeError('Frozen source split changed.')
    return dict(np.load(ROOT / 'work/source.npz', allow_pickle=False))


def checked_human():
    audit = json.loads((ROOT / 'work/preparation.json').read_text())
    if sha(ROOT / 'work/human_fixed.csv') != audit['human_csv_sha256']:
        raise RuntimeError('Frozen Human list changed.')
    if sha(ROOT / 'work/source.npz') != audit['source_npz_sha256']:
        raise RuntimeError('Frozen source split changed.')
    return pd.read_csv(ROOT / 'work/human_fixed.csv', keep_default_na=False).to_dict('records')


def binary_metrics(labels, scores):
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
    y, p = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if len(y) != len(p) or not np.isfinite(p).all() or set(y) - {0, 1}:
        raise ValueError('Unaligned/nonfinite predictions or invalid binary labels.')
    out = dict(n=len(y), n_positive=int((y == 1).sum()), n_negative=int((y == 0).sum()))
    if set(y) != {0, 1}:
        return dict(out, AUROC=None, AUPRC_AP=None, AUPRC_trapezoid=None)
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(out, AUROC=float(roc_auc_score(y, p)), AUPRC_AP=float(average_precision_score(y, p)),
                AUPRC_trapezoid=float(auc(recall, precision)))

