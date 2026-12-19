"""Official RWNet + TDNet, retrained on each shared KIBA scaffold split.
No published affinity checkpoint is loaded. Uses upstream KD objective exactly;
changes evaluation to validation-only checkpoint selection and final test once.
"""
import argparse
import copy
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from rdkit import Chem
from tqdm import tqdm

import common as C
from lightdta_official import RWNet, TDNet
from lightdta_graph import smile_to_graph


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='latin1')


def as_array(value):
    return np.asarray(value.toarray() if hasattr(value, 'toarray') else value)


def protein_edges(value, n):
    # Upstream pro_data.pkl stores [2,E] (molecular edges use [E,2]).
    edge=np.asarray(value,dtype=np.int64)
    if edge.size==0:
        return torch.empty((2,0),dtype=torch.long)
    if edge.ndim!=2:
        raise ValueError('Protein edge_index must be a matrix')
    if edge.shape[0]!=2 and edge.shape[1]==2:
        edge=edge.T
    if edge.shape[0]!=2 or edge.min()<0 or edge.max()>=n:
        raise ValueError('Invalid protein graph edges; expected [2,E]')
    return torch.as_tensor(edge.copy(),dtype=torch.long)


def load_features(data_path, light_data):
    """Validate exact sequence mappings, PPI node order and external feature shapes.

    Drug graphs are recomputed with unmodified upstream 78-D atom features.
    No protein gets a guessed mapping or a zero-feature replacement.
    """
    C.DATA_PATH=str(data_path)
    drugs,prots,drug_ids,prot_ids,di,pi,y=C.load_affinity_table()
    light_data=Path(light_data)
    paths={'pro_data':light_data/'pro_data.pkl', 'ppi':light_data/'PPI'/'ppi_data.pkl',
           'walk':light_data/'PPI'/'ppi_data_wv.emb'}
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing official LightDTA feature files:\n'+'\n'.join(missing))
    pro_data=load_pickle(paths['pro_data'])
    adj,features,index=load_pickle(paths['ppi'])
    adj=as_array(adj)
    features=as_array(features).astype(np.float32)
    if not isinstance(index,dict):
        raise ValueError('PPI index must map exact protein sequences to node indices')
    n=len(index)
    if sorted(int(v) for v in index.values())!=list(range(n)):
        raise ValueError('PPI indices must uniquely cover 0..N-1')
    if adj.shape!=(n,n) or features.ndim!=2 or features.shape[0]!=n:
        raise ValueError('PPI adjacency/features and sequence indices disagree')
    if not np.isfinite(adj).all() or not np.isfinite(features).all():
        raise ValueError('Non-finite PPI features/adjacency')
    walk={}
    with open(paths['walk']) as f:
        head=f.readline().split()
        if len(head)!=2:
            raise ValueError('Random-walk .emb must have the word2vec N D header')
        emb_n,emb_dim=map(int,head)
        if emb_n!=n or emb_dim!=64:
            raise ValueError(f'Expected {n} PPI nodes and 64-D random-walk features; got {head}')
        for line in f:
            words=line.split()
            if not words:
                continue
            node=int(words[0])
            if node in walk or len(words)!=emb_dim+1:
                raise ValueError('Duplicate/invalid node in random-walk embedding')
            walk[node]=np.asarray([float(v) for v in words[1:]],dtype=np.float32)
    if sorted(walk)!=list(range(n)):
        raise ValueError('Random-walk node IDs do not cover PPI node IDs')
    walk_features=np.stack([walk[i] for i in range(n)])
    if not np.isfinite(walk_features).all():
        raise ValueError('Non-finite random-walk features')
    # Canonical sequence normalization removes whitespace and capitalization only.
    # No truncation, approximate matching or mutant->wildtype substitution.
    normalize=lambda seq: ''.join(str(seq).split()).upper()
    normalized={}
    for seq,node in index.items():
        key=normalize(seq)
        if key in normalized and normalized[key]!=int(node):
            raise ValueError('Ambiguous normalized PPI sequence mapping')
        normalized[key]=int(node)
    target_nodes=np.full(len(prots),-1,dtype=np.int64)
    missing_targets=[]
    for j in np.unique(pi):
        if normalize(prots[j]) not in normalized:
            missing_targets.append(dict(protein_index=int(j),protein_id=prot_ids[j],length=len(prots[j])))
        else:
            target_nodes[j]=normalized[normalize(prots[j])]
    if missing_targets:
        raise ValueError('KIBA targets missing from LightDTA PPI features. No samples were silently removed. '
                         'Provide matching KIBA feature files. Missing targets: '+json.dumps(missing_targets))
    # pro_graph batching order must be numeric PPI-node order, not dict insertion order.
    ordered=[None]*n
    for seq,node in index.items():
        if seq not in pro_data:
            raise ValueError(f'PPI node {node} lacks a protein contact graph in pro_data.pkl')
        size,x,edge=pro_data[seq]
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=33 or x.shape[0]!=int(size) or len(x)==0 or not np.isfinite(x).all():
            raise ValueError(f'PPI node {node}: expected finite [residues,33] protein features')
        ordered[int(node)]=Data(x=torch.tensor(x),edge_index=protein_edges(edge,len(x)))
    pro_batch=Batch.from_data_list(ordered)
    edge=np.argwhere(adj==1).T.copy()
    mol_graphs={}
    for j in tqdm(np.unique(di),desc='LightDTA molecular graphs'):
        size,x,e=smile_to_graph(drugs[j])
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=(int(size),78) or not np.isfinite(x).all():
            raise ValueError(f'Drug {drug_ids[j]}: invalid upstream 78-D graph features')
        mol_graphs[int(j)]=Data(x=torch.tensor(x),edge_index=torch.as_tensor(np.asarray(e).T.copy(),dtype=torch.long))
    return dict(drugs=drugs,prots=prots,di=di,pi=pi,y=y,mol_graphs=mol_graphs,
                target_nodes=target_nodes,pro_batch=pro_batch,ppi_edge=torch.as_tensor(edge,dtype=torch.long),
                ppi_features=torch.tensor(features),walk_features=torch.tensor(walk_features),
                feature_files={k:str(v.resolve()) for k,v in paths.items()},
                feature_sha256={k:C.sha256_file(v) for k,v in paths.items()})


class PairDataset(Dataset):
    def __init__(self,ctx,indices):
        self.ctx=ctx
        self.indices=np.asarray(indices,dtype=np.int64)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self,i):
        idx=int(self.indices[i]);ctx=self.ctx
        graph=ctx['mol_graphs'][int(ctx['di'][idx])]
        mol=Data(x=graph.x,edge_index=graph.edge_index,y=torch.tensor([ctx['y'][idx]],dtype=torch.float32))
        pro=Data(seq_num=torch.tensor([ctx['target_nodes'][ctx['pi'][idx]]],dtype=torch.long))
        return mol,pro,idx


def collate(items):
    return Batch.from_data_list([x[0] for x in items]),Batch.from_data_list([x[1] for x in items]),torch.tensor([x[2] for x in items],dtype=torch.long)


def make_loader(ctx,ids,batch,shuffle):
    return DataLoader(PairDataset(ctx,ids),batch_size=batch,shuffle=shuffle,
                      num_workers=0,collate_fn=collate,pin_memory=torch.cuda.is_available())


def forward(model,kind,mol,pro,gpu):
    if kind=='teacher':
        return model(mol,pro,gpu['ppi_edge'],gpu['ppi_features'],gpu['pro_graph'])[0].view(-1)
    return model(mol,pro,gpu['ppi_edge'],gpu['walk_features'])[0].view(-1)


@torch.no_grad()
def predict(model,kind,loader,gpu,device):
    model.eval();ids=[];ys=[];preds=[]
    for mol,pro,pair_ids in loader:
        mol,pro=mol.to(device),pro.to(device)
        pred=forward(model,kind,mol,pro,gpu)
        ids.append(pair_ids.numpy());ys.append(mol.y.detach().cpu().numpy())
        preds.append(pred.detach().cpu().numpy())
    return np.concatenate(ids),np.concatenate(ys),np.concatenate(preds)


def load_checkpoint(path,device):
    return torch.load(path,map_location=device,weights_only=False)


def fit(model,kind,train,val,gpu,device,args,out,teacher_targets=None):
    """Only val MSE controls checkpoint selection and early stopping."""
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    best=float('inf');stale=0;history=[];best_epoch=None
    epochs=args.teacher_epochs if kind=='teacher' else args.student_epochs
    checkpoint=out/f'best_{kind}.pt'
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.;seen=0
        for mol,pro,pair_ids in train:
            mol,pro=mol.to(device),pro.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction=forward(model,kind,mol,pro,gpu)
            mse=F.mse_loss(prediction,mol.y.view(-1))
            loss=mse
            if kind=='student':
                teacher_y=teacher_targets[pair_ids.to(device)]
                if not torch.isfinite(teacher_y).all():
                    raise RuntimeError('Distillation requested a non-training target')
                # Exactly the upstream training_for_DTA.py objective, T=.5, alpha=.5.
                kd=.5*F.mse_loss(prediction/.5,teacher_y/.5)+.5*mse
                loss=mse+kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{kind} non-finite training loss at epoch {epoch}')
            loss.backward();optimizer.step()
            loss_sum+=float(loss.detach())*len(pair_ids);seen+=len(pair_ids)
        _,truth,prediction=predict(model,kind,val,gpu,device)
        val_mse=float(np.mean((truth.astype(np.float64)-prediction)**2))
        if not np.isfinite(val_mse):
            raise FloatingPointError(f'{kind} non-finite validation MSE')
        if val_mse<best:
            best,best_epoch,stale=val_mse,epoch,0
            torch.save({'state_dict':model.state_dict(),'epoch':epoch,'val_MSE':best},checkpoint)
        else:
            stale+=1
        history.append(dict(epoch=epoch,training_loss=loss_sum/seen,val_MSE=val_mse,
                            best_val_MSE=best,best_epoch=best_epoch,stale=stale))
        pd.DataFrame(history).to_csv(out/f'{kind}_history.csv',index=False)
        print(f'[SEED {args.seed}][{kind}] ep={epoch}/{epochs} loss={loss_sum/seen:.6f} '
              f'val_MSE={val_mse:.6f} best={best:.6f} stop={stale}/{args.patience}',flush=True)
        if stale>=args.patience:
            break
    model.load_state_dict(load_checkpoint(checkpoint,device)['state_dict'])
    return dict(best_epoch=best_epoch,best_val_MSE=best,epochs_run=len(history))


def run(args):
    C.configure(args.data_path,Path(args.output)/'ours')
    ctx=load_features(args.data_path,args.light_data)
    if args.audit_only:
        C.write_json(Path(args.output)/'light_feature_audit.json',{
            'observed_drugs':len(np.unique(ctx['di'])),'observed_targets':len(np.unique(ctx['pi'])),
            'ppi_nodes':ctx['ppi_features'].shape[0],'feature_sha256':ctx['feature_sha256'],
            'mapping':'exact normalized sequence; no filtering or proxy features'})
        print('[PASS] LightDTA features/mappings valid; no training started.',flush=True)
        return
    device=torch.device('cpu' if args.cpu else 'cuda:0')
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use the original training environment.')
    seed=args.seed
    if seed not in C.SEEDS:
        raise ValueError('Fixed experiment seeds are 1,42,222')
    out=Path(args.output)/'lightdta'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((Path(args.output)/'ours/splits/dataset_manifest.json').read_text())
    audit=json.loads((Path(args.output)/f'ours/splits/split_audit_seed_{seed}.json').read_text())
    with np.load(Path(args.output)/f'ours/splits/split_seed_{seed}.npz') as f:
        tr,val,te=(f[k].copy() for k in ['train','val','test'])
    config=dict(seed=seed,sample_sha256=manifest['sample_sha256'],split_sha256=audit['split_sha256'],
                teacher_epochs=args.teacher_epochs,student_epochs=args.student_epochs,
                lr=args.lr,batch=args.batch,patience=args.patience,unit='raw_KIBA_score',
                selection='best_validation_MSE',kd='MSE + .5*MSE(pred/.5,teacher/.5) + .5*MSE(pred,y)',
                teacher='retrained_on_this_training_split_only',feature_sha256=ctx['feature_sha256'],
                torch_version=torch.__version__,torch_geometric_version=__import__('torch_geometric').__version__,
                script_sha256={p.name:C.sha256_file(p) for p in [Path(__file__),Path(__file__).with_name('lightdta_official.py'),Path(__file__).with_name('lightdta_graph.py'),Path(C.__file__)]})
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise RuntimeError('LightDTA seed config changed. Use a new --output-dir.')
    C.write_json(config_path,config)
    done=out/f'test_metrics_seed_{seed}.json'
    if done.exists():
        frame=pd.read_csv(out/f'test_predictions_seed_{seed}.csv')
        C.check_predictions(frame,seed,args.data_path,Path(args.output)/'ours','y_pred')
        print(f'[SKIP] LightDTA seed {seed} already complete.',flush=True)
        return
    seed_everything(seed)
    pro_batch=ctx['pro_batch'].to(device)
    gpu={k:ctx[k].to(device) for k in ['ppi_edge','ppi_features','walk_features']}
    gpu['pro_graph']=(pro_batch.x,pro_batch.edge_index,torch.arange(ctx['ppi_features'].shape[0],device=device),pro_batch.batch)
    train=make_loader(ctx,tr,args.batch,True);validation=make_loader(ctx,val,args.batch,False)
    teacher=TDNet(num_features_ppi=ctx['ppi_features'].shape[1]).to(device)
    if (out/'teacher_done.json').exists():
        teacher.load_state_dict(load_checkpoint(out/'best_teacher.pt',device)['state_dict'])
        teacher_info=json.loads((out/'teacher_done.json').read_text())
    else:
        teacher_info=fit(teacher,'teacher',train,validation,gpu,device,args,out)
        C.write_json(out/'teacher_done.json',teacher_info)
    # Cache deterministic train-only teacher targets once; no teacher inference on test.
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad=False
    ids,truth,teacher_pred=predict(teacher,'teacher',make_loader(ctx,tr,args.batch,False),gpu,device)
    if not np.array_equal(ids,tr):
        raise RuntimeError('Teacher training target order mismatch')
    teacher_targets=torch.full((len(ctx['y']),),float('nan'),device=device)
    teacher_targets[torch.as_tensor(tr,device=device)]=torch.as_tensor(teacher_pred,device=device)
    np.savez_compressed(out/'teacher_train_predictions.npz',pair_index=ids,y_pred=teacher_pred)
    del teacher
    if device.type=='cuda':
        torch.cuda.empty_cache()
    seed_everything(seed)
    student=RWNet().to(device)
    student_info=fit(student,'student',train,validation,gpu,device,args,out,teacher_targets)
    ids,truth,prediction=predict(student,'student',make_loader(ctx,te,args.batch,False),gpu,device)
    frame=pd.DataFrame(dict(pair_index=ids,drug_index=ctx['di'][ids],protein_index=ctx['pi'][ids],
                            y_true=truth,y_pred=prediction))
    values=C.check_predictions(frame,seed,args.data_path,Path(args.output)/'ours','y_pred')
    frame.to_csv(out/f'test_predictions_seed_{seed}.csv',index=False)
    C.write_json(done,dict(seed=seed,sample_sha256=manifest['sample_sha256'],
                          split_sha256=audit['split_sha256'],metrics=values,
                          teacher=teacher_info,student=student_info))
    print(f'[DONE] LightDTA seed={seed}: '+json.dumps(values),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-path',required=True)
    parser.add_argument('--light-data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--seed',type=int,choices=C.SEEDS,default=1)
    parser.add_argument('--teacher-epochs',type=int,default=2000)
    parser.add_argument('--student-epochs',type=int,default=2000)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--lr',type=float,default=.0005)
    parser.add_argument('--patience',type=int,default=100)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--cpu',action='store_true',help='For tiny smoke tests; full experiment uses CUDA')
    args=parser.parse_args()
    if min(args.teacher_epochs,args.student_epochs,args.batch,args.patience)<=0 or args.lr<=0:
        parser.error('Epochs, batch size, patience and learning rate must be positive')
    run(args)


if __name__=='__main__':
    main()
