"""Run both models on an exact-sequence-compatible KIBA common subset.

Place this file beside the previously delivered run_all.py in MLP.
    python -u run_common_kiba.py --audit-only
    python -u run_common_kiba.py

Creates new data under results/KIBA_scaffold_COMMON_EXACT_1_42_222/.
Original Data/KIBA files are never modified. Excluded target records are selected
by exact sequence compatibility, never by affinity or model performance.
Both models are re-split and retrained on the same retained interaction records.
Original entity IDs/order and PLM tensors remain unchanged; unsupported columns
in a NEW Y.txt are set to NaN. Only observed, compatible target records are used.

Expected with the reported inputs: 117210 -> 112587 pairs, 4623 excluded.
This is a KIBA common-subset scaffold comparison, not a full-KIBA result.
Fixed training order is inherited: LightDTA 1/42/222 -> Ours 1/42/222.
Any extra training options are forwarded to run_all.py.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import subprocess
import sys
import csv

import numpy as np

# Validated uploaded sequence SHA256s, not a fuzzy or same-family mapping table.
# Annotations checked against UniProt JSON; variants/isoforms are NOT substituted.
EVIDENCE = {'P11309': {'local_sha256': 'cbbfcc670c8d3cfe5351d9417fad177009931986ab5207bc8bd5898e389de502', 'candidate_sha256': '35409fcf5ac4df0180702c932f4c82e7e2959bc4babb93d6ba13c815bd171a5f', 'offset': 91, 'differences': None, 'uniprot_annotation_matches': [{'type': 'annotated_isoform_exact_match', 'feature_id': 'VSP_059829', 'description': 'in isoform 2'}]}, 'P27448': {'local_sha256': '0798437def06af18f0ee151fb68a7ef37e16370ca11546ce6c0bc2b644f3a960', 'candidate_sha256': '10093b04dfae2567ee4f393403b3bdd2e4103a2a0edefc5d80a84b8dceb15917', 'offset': -1, 'differences': [{'pos': 410, 'local': 'S', 'candidate': 'F'}], 'uniprot_annotation_matches': [{'difference': {'pos': 410, 'local': 'S', 'candidate': 'F'}, 'type': 'Natural variant', 'feature_id': 'VAR_080189', 'description': 'in dbSNP:rs10137161'}]}, 'P30530': {'local_sha256': '0e1b606ba4a2733bcc0bfda24d9072606dc3876638804d08520b6d5c668ea019', 'candidate_sha256': 'b378c692fe54f77cd269f715da18aa61c22934c2b9c0e8e617b2233fb415085a', 'offset': -1, 'differences': [{'pos': 266, 'local': 'D', 'candidate': 'N'}], 'uniprot_annotation_matches': [{'difference': {'pos': 266, 'local': 'D', 'candidate': 'N'}, 'type': 'Natural variant', 'feature_id': 'VAR_057990', 'description': 'in dbSNP:rs7249222'}]}, 'Q04912': {'local_sha256': '223384aa416b5e9b85eba0bd82b798c35b38f8ae4325c35ff46c78dbac5325ed', 'candidate_sha256': 'd0d8424eae05473de0a8a526c4370dbde8ff98609b47c7d48171674b3d345b5a', 'offset': -1, 'differences': [{'pos': 1195, 'local': 'G', 'candidate': 'S'}], 'uniprot_annotation_matches': [{'difference': {'pos': 1195, 'local': 'G', 'candidate': 'S'}, 'type': 'Natural variant', 'feature_id': 'VAR_061749', 'description': 'in dbSNP:rs7433231'}]}, 'Q13555': {'local_sha256': '31f836097bc35990d4f0613e6d520ecc6cbe1f2dd30c48715ede5ad888b8093a', 'candidate_sha256': '5507a657348d8ed7fe54c10c4622c7784bc4a986b63a0bc90dd79005c6eea75e', 'offset': -1, 'differences': [{'pos': 396, 'local': 'G', 'candidate': 'A'}, {'pos': 398, 'local': 'V', 'candidate': 'S'}], 'uniprot_annotation_matches': []}, 'Q9BZL6': {'local_sha256': '7a79f4548d327c1deb8e6cfaf41d42b9b7d7cc08b967f053dce0266984386a89', 'candidate_sha256': '42ab77c39f6dd21b4feec3982b6b2eb6c9a9b494c995253c2aa92bb16efa7ccf', 'offset': -1, 'differences': [{'pos': 835, 'local': 'A', 'candidate': 'V'}], 'uniprot_annotation_matches': [{'difference': {'pos': 835, 'local': 'A', 'candidate': 'V'}, 'type': 'Natural variant', 'feature_id': 'VAR_061531', 'description': 'in dbSNP:rs314665'}]}, 'Q9HBY8': {'local_sha256': '6d08b504b5879d39fb4beb4a3193b009df8267998691df1fcf0ffe7f4e168d0a', 'candidate_sha256': 'ea0221aa3079c484a7f5c1a6b9331f3c4aff343f61ee2a62b4f6f9dc2fe7efaf', 'offset': 60, 'differences': None, 'uniprot_annotation_matches': [{'type': 'annotated_isoform_exact_match', 'feature_id': 'VSP_060876', 'description': 'in isoform 2'}]}}


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def normalize(seq):
    return ''.join(str(seq).split()).upper()


def seqhash(seq):
    return hashlib.sha256(normalize(seq).encode()).hexdigest()


def prepare(data_path,light_data,output):
    data_path,light_data,output=map(lambda p:Path(p).resolve(),[data_path,light_data,output])
    input_paths={name:data_path/name for name in ['drug_smiles.json','protein_seq.json','Y.txt']}
    input_paths['ppi_data.pkl']=light_data/'PPI/ppi_data.pkl'
    for path in input_paths.values():
        if not path.is_file():
            raise FileNotFoundError(str(path))
    drugs=json.loads(input_paths['drug_smiles.json'].read_text())
    proteins=json.loads(input_paths['protein_seq.json'].read_text())
    drug_ids,protein_ids=sorted(drugs),sorted(proteins)
    affinity=np.loadtxt(input_paths['Y.txt'])
    if affinity.shape==(len(protein_ids),len(drug_ids)):
        affinity=affinity.T
    if affinity.shape!=(len(drug_ids),len(protein_ids)) or np.isinf(affinity).any():
        raise ValueError('Affinity matrix/entity dimensions or values are invalid')
    with open(input_paths['ppi_data.pkl'],'rb') as f:
        _,_,index=pickle.load(f,encoding='latin1')
    if not isinstance(index,dict):
        raise ValueError('Expected a sequence -> PPI-node dictionary')
    available={normalize(s) for s in index}
    candidate_hashes={seqhash(s) for s in index}
    observed=~np.isnan(affinity)
    excluded=[]
    for j,pid in enumerate(protein_ids):
        count=int(observed[:,j].sum())
        if not count or normalize(proteins[pid]) in available:
            continue
        # Reject a different input mismatch instead of filtering unreviewed targets.
        if pid not in EVIDENCE or seqhash(proteins[pid])!=EVIDENCE[pid]['local_sha256']:
            raise ValueError(f'Unreviewed target sequence mismatch: {pid}. No derived data written.')
        if EVIDENCE[pid]['candidate_sha256'] not in candidate_hashes:
            raise ValueError(f'{pid}: LightDTA features differ from the uploaded audit. No derived data written.')
        excluded.append(dict(protein_id=pid,protein_index=j,excluded_pairs=count,
                             reason='no exact sequence match in official LightDTA PPI inputs'))
    n_before=int(observed.sum())
    filtered=affinity.copy()
    for row in excluded:
        filtered[:,row['protein_index']]=np.nan
    n_after=int(np.isfinite(filtered).sum())
    if not n_after:
        raise ValueError('No common observed interactions remain')
    if n_before-n_after!=sum(row['excluded_pairs'] for row in excluded):
        raise RuntimeError('Filtered interaction count mismatch')
    config={
        'protocol':'KIBA_COMMON_EXACT_SEQUENCE_v1',
        'source_data':str(data_path),'light_data':str(light_data),
        'source_sha256':{name:sha256(p) for name,p in input_paths.items()},
        'original_observed_pairs':n_before,'retained_observed_pairs':n_after,
        'excluded_pairs':n_before-n_after,'excluded_targets':excluded,
        'retained_observed_targets':int(np.isfinite(filtered).any(axis=0).sum()),
        'retained_observed_drugs':int(np.isfinite(filtered).any(axis=1).sum()),
        'seeds':[1,42,222],
        'entity_lists':'Original complete IDs/order retained to align original PLM arrays; only compatible observed pairs remain.',
        'labels':'Raw KIBA values retained without transformations.',
        'comparison_scope':'KIBA common exact-sequence subset, not full original KIBA.',
    }
    output.mkdir(parents=True,exist_ok=True)
    metadata=output/'common_subset_audit.json'
    if metadata.exists() and json.loads(metadata.read_text())!=config:
        raise RuntimeError('Common-subset source/protocol changed. Use a new --output-dir.')
    derived=output/'prepared_kiba';derived.mkdir(exist_ok=True)
    # Verify already-prepared files rather than overwriting a changed dataset.
    for name in ['drug_smiles.json','protein_seq.json']:
        p=derived/name
        if p.exists() and p.read_bytes()!=input_paths[name].read_bytes():
            raise RuntimeError('Existing derived entity file differs: '+str(p))
    target_y=derived/'Y.txt'
    if target_y.exists():
        old=np.loadtxt(target_y)
        if not np.array_equal(old,filtered,equal_nan=True):
            raise RuntimeError('Existing derived affinities differ. Use a new output directory.')
    for name in ['drug_smiles.json','protein_seq.json']:
        p=derived/name
        if not p.exists():
            p.write_bytes(input_paths[name].read_bytes())
    if not target_y.exists():
        np.savetxt(target_y,filtered,fmt='%.18g')
    metadata.write_text(json.dumps(config,indent=2,ensure_ascii=False))
    with open(output/'excluded_targets.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['protein_id','protein_index','excluded_pairs','reason'])
        writer.writeheader();writer.writerows(excluded)
    (output/'sequence_mismatch_evidence.json').write_text(json.dumps(EVIDENCE,indent=2))
    print(f'[COMMON] Original={n_before}; excluded={n_before-n_after}; retained={n_after}; '
          f'excluded targets={len(excluded)}',flush=True)
    print('[COMMON] Original data untouched; new training input: '+str(derived),flush=True)
    return derived


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-path',default='Data/KIBA')
    parser.add_argument('--light-data',default='Data/KIBA')
    parser.add_argument('--plm-path',default=None)
    parser.add_argument('--output-dir',default='results/KIBA_scaffold_COMMON_EXACT_1_42_222')
    parser.add_argument('--audit-only',action='store_true')
    args,extra=parser.parse_known_args()
    original=Path(args.data_path).resolve();output=Path(args.output_dir).resolve()
    light=Path(args.light_data).resolve()
    runner=Path(__file__).resolve().with_name('run_all.py')
    if not runner.is_file():
        raise FileNotFoundError('Place run_common_kiba.py beside the existing run_all.py in MLP')
    plm=Path(args.plm_path or original/'plm_features_SOTA/plm_embeddings_sota_final.pt').resolve()
    if not plm.is_file():
        raise FileNotFoundError('Original PLM features missing: '+str(plm))
    derived=prepare(original,light,output)
    command=[sys.executable,'-u',str(runner),'--data-path',str(derived),'--light-data',str(light),
             '--plm-path',str(plm),'--output-dir',str(output),*extra]
    if args.audit_only:
        command.append('--audit-only')
    print('[RUN] '+str(command),flush=True)
    subprocess.run(command,check=True)


if __name__=='__main__':
    main()
