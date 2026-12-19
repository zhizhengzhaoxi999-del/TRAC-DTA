"""DeepDTA architecture port and author SMFF-DTA, with source-only training."""
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from alphabets import CHARISOSMISET, CHARPROTSET, CHARPROTSTRUSET, CHARPHYCHESET
from common import ROOT, SEED, sha, save_json, source_data, load_sse, sse_digest


def encode(text, alphabet, limit):
    out = np.zeros(limit, dtype=np.int64)
    for i, c in enumerate(text[:limit]):
        out[i] = alphabet[c]
    return out


class DeepDTA(nn.Module):
    """Author categorical CNN architecture; KIBA kernels 8/12, lengths 100/1000."""
    def __init__(self):
        super().__init__()
        self.drug_embed = nn.Embedding(65, 128)
        self.protein_embed = nn.Embedding(26, 128)
        self.drug_cnn = self.branch(8)
        self.protein_cnn = self.branch(12)
        self.head = nn.Sequential(nn.Linear(192, 1024), nn.ReLU(), nn.Dropout(.1),
                                  nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(.1),
                                  nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 1))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.uniform_(m.weight, -.05, .05)
        nn.init.normal_(self.head[-1].weight, mean=0, std=.05)

    @staticmethod
    def branch(kernel):
        return nn.Sequential(nn.Conv1d(128, 32, kernel), nn.ReLU(),
                             nn.Conv1d(32, 64, kernel), nn.ReLU(),
                             nn.Conv1d(64, 96, kernel), nn.ReLU())

    def forward(self, drug, protein):
        d = self.drug_cnn(self.drug_embed(drug).transpose(1, 2)).amax(2)
        p = self.protein_cnn(self.protein_embed(protein).transpose(1, 2)).amax(2)
        return self.head(torch.cat((d, p), dim=1)).flatten()


def model_for(name):
    if name == 'deepdta':
        return DeepDTA()
    from smff_model import SMFFDTA
    if name != 'smff':
        raise ValueError(name)
    return SMFFDTA()


def entity_tensors(name, smiles, sequences, sse_path):
    length = 1000 if name == 'deepdta' else 1200
    result = {
        'drug': torch.from_numpy(np.stack([encode(s, CHARISOSMISET, 100) for s in smiles])),
        'protein': torch.from_numpy(np.stack([encode(s, CHARPROTSET, length) for s in sequences])),
    }
    if name == 'smff':
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
        from smff_atoms import atomFeatures
        sse, _ = load_sse(sse_path)
        missing = [s for s in sequences if s not in sse]
        if missing:
            raise RuntimeError(f'SMFF-DTA needs real SSE for {len(missing)} sequences. Import H/E/C inputs first; no placeholder fallback.')
        fps = []
        for s in smiles:
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.int64)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        result.update(fp=torch.from_numpy(np.stack(fps)),
                      atom=torch.tensor(np.stack([atomFeatures(s) for s in smiles]), dtype=torch.float32),
                      sse=torch.from_numpy(np.stack([encode(sse[s], CHARPROTSTRUSET, length) for s in sequences])),
                      phyche=torch.from_numpy(np.stack([encode(s, CHARPHYCHESET, length) for s in sequences])))
    return result


class Pairs(Dataset):
    def __init__(self, features, name, di, pi, labels, indices):
        self.features, self.name = features, name
        self.di, self.pi, self.labels, self.indices = di, pi, labels, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        j = self.indices[index]
        d, p, f = self.di[j], self.pi[j], self.features
        if self.name == 'deepdta':
            inputs = (f['drug'][d], f['protein'][p])
        else:
            inputs = (f['drug'][d], f['fp'][d], f['atom'][d], f['protein'][p], f['sse'][p], f['phyche'][p])
        return (*inputs, np.float32(self.labels[j]))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    result, labels = [], []
    for batch in loader:
        prediction = model(*(x.to(device) for x in batch[:-1])).float().flatten().cpu().numpy()
        result.append(prediction)
        labels.append(batch[-1].numpy())
    return np.concatenate(result), np.concatenate(labels)


def train(name, sse_path, epochs=None, batch_size=None):
    if not torch.cuda.is_available():
        raise RuntimeError('Run full baseline training in the server CUDA environment.')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    data = source_data()
    feature = entity_tensors(name, data['smiles'], data['sequences'], sse_path)
    defaults = dict(deepdta=dict(epochs=100, patience=15, batch_size=256, lr=1e-3, weight_decay=0, eps=1e-7),
                    smff=dict(epochs=300, patience=50, batch_size=128, lr=2e-5, weight_decay=1e-4, eps=1e-8))
    config = defaults[name].copy()
    if epochs is not None:
        config['epochs'] = epochs
    if batch_size is not None:
        config['batch_size'] = batch_size
    folder = ROOT / 'work' / name
    folder.mkdir(exist_ok=False)
    loaders = {}
    for split in ('train', 'validation', 'test'):
        dataset = Pairs(feature, name, data['drug_indices'], data['protein_indices'], data['affinities'], data[split])
        loaders[split] = DataLoader(dataset, batch_size=config['batch_size'], shuffle=(split == 'train'),
                                    num_workers=0, generator=torch.Generator().manual_seed(SEED))
    device = torch.device('cuda')
    model = model_for(name).to(device)
    opt_type = torch.optim.Adam if name == 'deepdta' else torch.optim.AdamW
    opt = opt_type(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'], eps=config['eps'])
    best, stale, history = float('inf'), 0, []
    source_sha = sha(ROOT / 'work/source.npz')
    manifest = dict(model=name, seed=SEED, split_seed=SEED, config=config, source_npz_sha256=source_sha,
                    checkpoint_selection='minimum KIBA validation MSE', Human_training=False,
                    SMFF_source_SSE_digest=sse_digest(data['sequences'], sse_path) if name == 'smff' else None)
    save_json(folder / 'manifest.json', dict(manifest, status='running'))
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loaders['train']:
            opt.zero_grad(set_to_none=True)
            target = batch[-1].to(device)
            prediction = model(*(x.to(device) for x in batch[:-1])).flatten()
            loss = nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite source training loss.')
            loss.backward()
            opt.step()
            total += loss.item() * len(target)
            n += len(target)
        pred, target = predict(model, loaders['validation'], device)
        mse = float(np.mean((pred.astype(np.float64) - target) ** 2))
        if not np.isfinite(mse):
            raise RuntimeError('Nonfinite source validation score.')
        improved = mse < best
        if improved:
            best, stale = mse, 0
            torch.save(dict(state_dict={k: v.cpu().clone() for k, v in model.state_dict().items()},
                            **manifest, epoch=epoch, validation_MSE=mse), folder / 'best_mse.pt')
        else:
            stale += 1
        history.append(dict(epoch=epoch, train_MSE=total / n, validation_MSE=mse))
        pd.DataFrame(history).to_csv(folder / 'validation_history.csv', index=False)
        print(f'{name} Ep {epoch:03d} | Train MSE {total/n:.6f} | Val MSE {mse:.6f} | Best {best:.6f}' + (' *BEST*' if improved else ''), flush=True)
        if stale >= config['patience']:
            break
    chosen = torch.load(folder / 'best_mse.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(chosen['state_dict'], strict=True)
    pred, target = predict(model, loaders['test'], device)
    pd.DataFrame(dict(pair_index=data['test'], true_KIBA=target, prediction=pred)).to_csv(folder / 'KIBA_test_predictions.csv', index=False)
    save_json(folder / 'manifest.json', dict(manifest, status='completed', best_epoch=chosen['epoch'],
                                            best_validation_MSE=best, checkpoint_sha256=sha(folder / 'best_mse.pt'),
                                            KIBA_test_MSE=float(np.mean((pred.astype(np.float64) - target) ** 2))))
    print(name, 'source training completed; Human data were not loaded.', flush=True)
