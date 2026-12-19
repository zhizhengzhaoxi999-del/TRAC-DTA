#!/usr/bin/env python3
"""KIBA -> Human: TRAC-DTA, DeepDTA and SMFF-DTA, one split/training seed (430)."""
import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from common import ROOT, prepare, save_json, source_data, load_sse, checked_human


def small_archive(name, final=False):
    target = ROOT / name
    names = ['environment.json', 'preparation.json', 'human_fixed.csv', 'human_exclusions.csv', 'secondary_structure_needed.fasta', 'last_error.json']
    if final:
        names += ['Human_report.json', 'Human_predictions.csv', 'Human_comparison.csv', 'plm/report.json',
                  'trac/run_manifest.json', 'trac/checkpoint_manifest.json', 'trac/validation_history.csv',
                  'deepdta/manifest.json', 'deepdta/validation_history.csv', 'smff/manifest.json', 'smff/validation_history.csv']
    with ZipFile(target, 'w', ZIP_DEFLATED) as z:
        for name in names:
            path = ROOT / 'work' / name
            if path.is_file():
                z.write(path, name)
        z.write(ROOT / 'sources.json', 'sources.json')
    print('REPORT:', target, flush=True)


def check_cache(project):
    import torch
    source = source_data()
    path = Path(project) / 'Data/KIBA/plm_features_SOTA/plm_embeddings_sota_final.pt'
    cache = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    info = cache.get('model_info') or {}
    drug_model = str(info.get('drug_model', cache.get('drug_model', ''))).lower()
    protein_model = str(info.get('prot_model', info.get('protein_model', cache.get('protein_model', '')))).lower()
    if 'molformer' not in drug_model or 'esm2' not in protein_model or not any(s in protein_model for s in ('3b', 't36')):
        raise ValueError('KIBA PLM identity is not confirmed as MoLFormer + ESM-2 3B. Send the preflight report and original generator metadata; dimensions alone are insufficient. model_info=' + str(info))
    shapes = {}
    for prefix, ids, dim in (('drug', source['drug_ids'], 768), ('prot', source['protein_ids'], 2560)):
        mapping = cache[prefix + '_id2idx']
        f, m = cache[prefix + '_feats'], cache[prefix + '_masks']
        if f.shape[1] < (512 if prefix == 'drug' else 1024):
            raise ValueError('Expected original fixed-length 512/1024 PLM cache: ' + prefix)
        indices = [int(mapping[str(k)]) for k in ids]
        if f.ndim != 3 or f.shape[-1] != dim or tuple(m.shape) != tuple(f.shape[:2]):
            raise ValueError('PLM dimension/mask mismatch: ' + prefix)
        if min(indices) < 0 or max(indices) >= len(f) or len(indices) != len(set(indices)):
            raise ValueError('Invalid PLM entity ID map: ' + prefix)
        shapes[prefix] = dict(features=list(f.shape), masks=list(m.shape), dtype=str(f.dtype))
    return dict(model_info=cache.get('model_info'), tensors=shapes, torch_version=torch.__version__,
                cuda_available=torch.cuda.is_available())


def check_runtime():
    import torch
    info = dict(python=platform.python_version(), torch=torch.__version__,
                torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if info['cuda_available']:
        info.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    torch_architectures=torch.cuda.get_arch_list())
        try:
            types = [torch.float32, torch.float16]
            if torch.cuda.is_bf16_supported():
                types.append(torch.bfloat16)
            for dtype in types:
                x = torch.ones(16, 16, device='cuda', dtype=dtype)
                assert torch.isfinite(x @ x).all().item()
            torch.cuda.synchronize()
            info['cuda_compute_check'] = 'passed'
        except Exception as exc:
            info.update(cuda_compute_check='failed', cuda_error=str(exc))
            save_json(ROOT / 'work/environment.json', info)
            raise RuntimeError('PyTorch cannot execute this GPU. Check the PyTorch/CUDA build for the reported GPU before training; see environment.json.') from exc
    else:
        info['cuda_compute_check'] = 'not run; CUDA unavailable'
    save_json(ROOT / 'work/environment.json', info)
    return info


def train(args):
    audit = json.loads((ROOT / 'work/preparation.json').read_text())
    source_data()
    models = ('trac', 'deepdta', 'smff') if args.model == 'all' else (args.model,)
    if 'smff' in models:
        sse, _ = load_sse(args.sse_json)
        missing = set(source_data()['sequences']) - set(sse)
        if missing:
            raise RuntimeError(f'SMFF lacks {len(missing)} KIBA secondary structures. Run python run.py sse before training all three.')
    for name in models:
        if name == 'trac':
            command = [sys.executable, str(ROOT / 'train_trac_kiba.py'), '--data-dir', audit['source_data_dir'],
                       '--plm-path', audit['feature_cache_path'], '--label-scale', 'kiba-score',
                       '--output-dir', str(ROOT / 'work/trac')]
            if args.disable_compile:
                command.append('--disable-compile')
        else:
            command = [sys.executable, str(ROOT / 'run.py'), 'train-baseline', '--model', name,
                       '--sse-json', str(Path(args.sse_json).resolve())]
        subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    sub.add_parser('environment', help='Check PyTorch/CUDA and a small GPU computation; no dataset or model download')
    p = sub.add_parser('prepare', help='Check source/cache identities and freeze the common Human list; no training')
    p.add_argument('--project-dir', default=str(ROOT.parent))
    p.add_argument('--human-file', default=str(ROOT / 'Human_original.txt'))
    p.add_argument('--sse-json', default=str(ROOT / 'work/secondary_structure.json'))
    p = sub.add_parser('sse', help='Generate H/E/C with fixed S4PRED for both datasets; downloads missing S4PRED code/weights')
    p.add_argument('--s4pred-dir', default=str(ROOT / 'work/s4pred'))
    p.add_argument('--sse-json', default=str(ROOT / 'work/secondary_structure.json'))
    p = sub.add_parser('train', help='Source-only training in isolated processes; sequentially for one GPU')
    p.add_argument('--model', choices=['all', 'trac', 'deepdta', 'smff'], default='all')
    p.add_argument('--sse-json', default=str(ROOT / 'work/secondary_structure.json'))
    p.add_argument('--disable-compile', action='store_true')
    p = sub.add_parser('train-baseline', help='Internal isolated baseline trainer')
    p.add_argument('--model', choices=['deepdta', 'smff'], required=True)
    p.add_argument('--sse-json', default=str(ROOT / 'work/secondary_structure.json'))
    p = sub.add_parser('features', help='Generate Human PLM inputs, fixed generation seed 430')
    p.add_argument('--drug-model', default='ibm/MoLFormer-XL-both-10pct')
    p.add_argument('--protein-model', default='facebook/esm2_t36_3B_UR50D')
    p.add_argument('--download-models', action='store_true')
    p = sub.add_parser('evaluate', help='Freeze all three source-trained predictors and evaluate Human')
    p.add_argument('--sse-json', default=str(ROOT / 'work/secondary_structure.json'))
    p.add_argument('--trac-batch-size', type=int, default=2)
    args = parser.parse_args()
    (ROOT / 'work').mkdir(exist_ok=True)
    (ROOT / 'work/last_error.json').unlink(missing_ok=True)
    try:
        if args.step == 'environment':
            print(json.dumps(check_runtime(), ensure_ascii=False, indent=2), flush=True)
            small_archive('environment_report.zip')
        elif args.step == 'prepare':
            environment = check_runtime()
            report = prepare(args.project_dir, args.human_file, args.sse_json)
            report['environment'] = environment
            report['PLM_cache_check'] = check_cache(args.project_dir)
            report['missing_packages'] = [m for m in ('torch', 'rdkit', 'networkx', 'scipy', 'sklearn', 'tqdm', 'transformers', 'huggingface_hub', 'Bio') if importlib.util.find_spec(m) is None]
            save_json(ROOT / 'work/preparation.json', report)
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            small_archive('preflight_report.zip')
        elif args.step == 'sse':
            from secondary_structure import generate
            generate(args.s4pred_dir, args.sse_json)
            audit = json.loads((ROOT / 'work/preparation.json').read_text())
            sse, info = load_sse(args.sse_json)
            audit.update(SMFF_missing_KIBA_SSE=len(set(source_data()['sequences']) - set(sse)),
                         SMFF_missing_Human_SSE=len({r['sequence'] for r in checked_human()} - set(sse)),
                         sse_path=str(Path(args.sse_json).resolve()), sse_metadata=info)
            save_json(ROOT / 'work/preparation.json', audit)
        elif args.step == 'train':
            train(args)
        elif args.step == 'train-baseline':
            from baselines import train as baseline_train
            baseline_train(args.model, args.sse_json)
        elif args.step == 'features':
            from human_features import generate
            generate(args.drug_model, args.protein_model, args.download_models)
        else:
            from evaluate_human import evaluate
            if args.trac_batch_size < 1:
                raise ValueError('Batch size must be positive.')
            evaluate(args.sse_json, args.trac_batch_size)
            small_archive('kiba_human_results.zip', final=True)
    except Exception as exc:
        save_json(ROOT / 'work/last_error.json', dict(step=args.step, error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
        small_archive('failure_report.zip', final=True)
        raise


if __name__ == '__main__':
    main()
