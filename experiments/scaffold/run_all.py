#!/usr/bin/env python3
"""One command, one server/GPU: LightDTA 1/42/222 -> Ours 1/42/222."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import common as C

HERE=Path(__file__).resolve().parent


def resolve_light_data(explicit,project):
    if explicit:
        return Path(explicit).resolve()
    candidates=[project/'LightDTA-final/data/kiba',project/'LightDTA-final/data/KIBA',
                project/'LightDTA/data/kiba',project/'LightDTA/data/KIBA',
                project/'data/kiba',project/'data/KIBA',project/'Data/KIBA']
    for candidate in candidates:
        if all((candidate/s).is_file() for s in ['pro_data.pkl','PPI/ppi_data.pkl','PPI/ppi_data_wv.emb']):
            return candidate.resolve()
    raise FileNotFoundError('Could not locate LightDTA KIBA features. Set --light-data to the directory '
                            'containing pro_data.pkl, PPI/ppi_data.pkl, PPI/ppi_data_wv.emb. '
                            'These are external official input features, not the TRAC-DTA PLM file.')


def build_jobs(args):
    jobs=[]
    common=['--data-path',str(args.data_path),'--light-data',str(args.light_data),'--output',str(args.output_dir),
            '--teacher-epochs',str(args.teacher_epochs),'--student-epochs',str(args.student_epochs),
            '--batch',str(args.light_batch),'--lr',str(args.light_lr),'--patience',str(args.light_patience)]
    jobs.append(('preflight',[args.python_light,'-u',str(HERE/'lightdta_worker.py'),*common,'--audit-only']))
    for seed in C.SEEDS:
        jobs.append((f'lightdta_seed_{seed}',[args.python_light,'-u',str(HERE/'lightdta_worker.py'),*common,'--seed',str(seed)]))
    own=[args.python_ours,'-u',str(HERE/'trac_dta_kiba_scaffold_3seeds.py'),
         '--data-path',str(args.data_path),'--plm-path',str(args.plm_path),
         '--output-dir',str(args.output_dir/'ours')]
    if args.no_compile:
        own.append('--no-compile')
    jobs.append(('ours_seeds_1_42_222',own))
    return jobs


def execute(name,command,log_dir,env):
    """Stream stdout/stderr to terminal and file; fail before the next task on error."""
    print('\n'+'='*72+'\n[JOB] '+name+'\n'+str(command),flush=True)
    log_dir.mkdir(parents=True,exist_ok=True)
    with open(log_dir/f'{name}.log','a',buffering=1,encoding='utf-8') as log:
        log.write('\n[START] '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+json.dumps(command)+'\n')
        child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                               text=True,bufsize=1,env=env)
        try:
            for line in child.stdout:
                print(line,end='',flush=True);log.write(line)
            code=child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
            raise
        log.write(f'[EXIT] {code}\n')
        if code:
            raise RuntimeError(f'{name} failed (exit={code}). See {log_dir/name}.log. Later tasks were not started.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path',default='Data/KIBA')
    parser.add_argument('--light-data',default=None,help='Official LightDTA KIBA processed feature directory')
    parser.add_argument('--plm-path',default=None)
    parser.add_argument('--output-dir',default='results/KIBA_scaffold_LightDTA_then_Ours_1_42_222')
    parser.add_argument('--gpu',default='0',help='One physical CUDA GPU index')
    parser.add_argument('--python-light',default=sys.executable,help='Optional LightDTA environment Python')
    parser.add_argument('--python-ours',default=sys.executable,help='Optional TRAC-DTA environment Python')
    parser.add_argument('--teacher-epochs',type=int,default=2000)
    parser.add_argument('--student-epochs',type=int,default=2000)
    parser.add_argument('--light-patience',type=int,default=100)
    parser.add_argument('--light-batch',type=int,default=512)
    parser.add_argument('--light-lr',type=float,default=.0005)
    parser.add_argument('--no-compile',action='store_true',help='Disable compile only for Ours')
    parser.add_argument('--audit-only',action='store_true',help='Prepare/audit splits and LightDTA features without training')
    args=parser.parse_args()
    if not args.gpu.isdigit():
        parser.error('--gpu must identify exactly one physical GPU, such as 0')
    if min(args.teacher_epochs,args.student_epochs,args.light_patience,args.light_batch)<=0 or args.light_lr<=0:
        parser.error('Epochs, patience, batch size and LR must be positive')
    args.data_path=Path(args.data_path).resolve()
    args.output_dir=Path(args.output_dir).resolve()
    args.plm_path=Path(args.plm_path or args.data_path/'plm_features_SOTA/plm_embeddings_sota_final.pt').resolve()
    # Resolve all external inputs BEFORE any multi-hour training starts.
    args.light_data=resolve_light_data(args.light_data,Path.cwd())
    missing=[str(p) for p in [args.data_path/'drug_smiles.json',args.data_path/'protein_seq.json',
                             args.data_path/'Y.txt',args.plm_path] if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing input files:\n'+'\n'.join(missing))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    C.configure(args.data_path,args.output_dir/'ours')
    C.prepare_scaffold_splits(C.SEEDS)
    jobs=build_jobs(args)
    C.write_json(args.output_dir/'execution_plan.json',dict(seeds=C.SEEDS,gpu=args.gpu,
                 shared_splits=str(args.output_dir/'ours/splits'),order=[dict(name=n,command=c) for n,c in jobs],
                 teacher='fresh supervised teacher per split, trained on train only; validation MSE selection',
                 feature_access='PPI/structure/random-walk input features; no affinity labels from validation/test for fitting'))
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=args.gpu
    env['PYTHONUNBUFFERED']='1'
    log_dir=args.output_dir/'logs'
    print('[PLAN] LightDTA seeds 1 -> 42 -> 222; then Ours seeds 1 -> 42 -> 222.',flush=True)
    for i,(name,command) in enumerate(jobs):
        execute(name,command,log_dir,env)
        if i==0 and args.audit_only:
            print('[DONE] Shared splits and external LightDTA features audited. No training started.')
            return
    C.comparison(args.data_path,args.output_dir)
    print('[DONE] All six seed runs completed. Results: '+str(args.output_dir),flush=True)


if __name__=='__main__':
    main()
