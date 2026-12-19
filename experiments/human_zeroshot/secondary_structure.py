"""Fixed S4PRED preprocessing on both source and external proteins."""
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

from common import ROOT, identity, save_json, sha, source_data, checked_human

REVISION = '7f309dfc9a8155efdf30113fb4cb0affb40aeb7e'
BLOBS = {'network.py': '82a24cbab1f62b703dbfe974f4ea32e1a621e551',
         'utilities.py': 'f57f67c4f71416f149bf48b8949c65c97abcbbf7',
         'run_model.py': '5beb665b20f8f5324ebc42fe8d9e169b11831251',
         'LICENSE': 'f288702d2fa16d3cdf0035b15a9fcbc552cd88e7'}
WEIGHTS_MD5 = 'e04ad7d10b61551f7e07a86b65bb88dc'


def download(url, destination):
    temporary = destination.with_suffix(destination.suffix + '.download')
    print('Downloading', url, flush=True)
    with urlopen(url, timeout=60) as response, temporary.open('wb') as f:
        shutil.copyfileobj(response, f, length=1024 * 1024)
    temporary.replace(destination)


def setup(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in BLOBS.items():
        path = folder / name
        if not path.exists():
            bundled = ROOT / 'vendor/s4pred' / name
            if bundled.is_file():
                shutil.copyfile(bundled, path)
            else:
                download(f'https://raw.githubusercontent.com/psipred/s4pred/{REVISION}/{name}', path)
        data = path.read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if blob != expected:
            raise RuntimeError('S4PRED source checksum mismatch: ' + name)
    weights = folder / 'weights'
    wanted = {f'weights_{i}.pt' for i in range(1, 6)}
    if not all((weights / n).exists() for n in wanted):
        archive = folder / 'weights.tar.gz'
        if not archive.exists():
            download('http://bioinfadmin.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz', archive)
        h = hashlib.md5()
        with archive.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != WEIGHTS_MD5:
            raise RuntimeError('S4PRED weights checksum mismatch; do not use a partial archive.')
        weights.mkdir(exist_ok=True)
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in wanted:
                    with tar.extractfile(member) as src, (weights / name).open('wb') as dest:
                        shutil.copyfileobj(src, dest)
        if not all((weights / n).exists() for n in wanted):
            raise RuntimeError('S4PRED archive lacks expected weights.')
    validate_weights(folder)
    return {n: sha(weights / n) for n in sorted(wanted)}


def validate_weights(folder):
    """Reject incomplete or incompatible files before launching GPU inference."""
    import torch
    spec = importlib.util.spec_from_file_location('_s4pred_weight_check', Path(folder) / 'network.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.device('meta'):
        expected = module.GRUnet().state_dict()
    for i in range(1, 6):
        path = Path(folder) / 'weights' / f'weights_{i}.pt'
        try:
            state = torch.load(path, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or set(state) != set(expected):
                raise ValueError('parameter names differ from the pinned S4PRED network')
            if any(not isinstance(state[k], torch.Tensor) or state[k].shape != v.shape for k, v in expected.items()):
                raise ValueError('parameter shapes differ from the pinned S4PRED network')
        except Exception as exc:
            raise RuntimeError(f'Invalid S4PRED weights: {path}. Use the official weights.tar.gz with MD5 {WEIGHTS_MD5}; the existing files were not replaced.') from exc
        del state


def parse_prediction(path, sequence, identifier):
    lines = Path(path).read_text().splitlines()
    if len(lines) != 3 or lines[0] != '>' + identifier or lines[1] != sequence:
        raise ValueError('S4PRED output sequence/ID mismatch: ' + identifier)
    if len(lines[2]) != len(sequence) or set(lines[2]) - set('HEC'):
        raise ValueError('S4PRED output length/alphabet mismatch: ' + identifier)
    return lines[2]


def generate(folder, output_file):
    weights = setup(Path(folder))
    source = source_data()
    sequences = sorted(set(source['sequences']) | {r['sequence'] for r in checked_human()})
    fasta = ROOT / 'work/sse_all_sequences.fasta'
    with fasta.open('w') as f:
        for seq in sequences:
            f.write('>' + identity(seq).upper() + '\n' + seq + '\n')
    pred_dir = ROOT / 'work/s4pred_predictions'
    pred_dir.mkdir(exist_ok=True)
    command = [sys.executable, str(Path(folder).resolve() / 'run_model.py'), '--device', 'gpu',
               '--outfmt', 'fas', '--silent', '--save-files', '--outdir', str(pred_dir), str(fasta)]
    subprocess.run(command, check=True)
    mapping = {seq: parse_prediction(pred_dir / (identity(seq).upper() + '.fas'), seq, identity(seq).upper()) for seq in sequences}
    save_json(output_file, dict(method='S4PRED v1.2.4, fixed five-model ensemble, full input sequences',
                               source='https://github.com/psipred/s4pred/tree/' + REVISION,
                               code_revision=REVISION, weights_sha256=weights,
                               note='Independent SMFF-DTA feature reproduction; the SMFF authors did not publish their SSE generator. Same preprocessing is used for KIBA and Human.',
                               by_sequence=mapping))
    print('Secondary structures generated:', len(mapping), flush=True)
