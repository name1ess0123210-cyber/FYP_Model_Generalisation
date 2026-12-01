"""Evaluate saved CIFAR-10 checkpoints with fixed, unaugmented data."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from metrics import classification_metrics

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def make_loaders(batch_size, workers, device):
    # Reuse precisely the original split indices and the original evaluation transform.
    # val_dataset is the full official training dataset WITHOUT augmentation.
    from dataset import train_subset, val_subset, val_dataset, test_dataset
    train_ids = list(train_subset.indices)
    val_ids = list(val_subset.indices)
    if (len(train_ids), len(val_ids), len(test_dataset)) != (45000, 5000, 10000):
        raise ValueError('Unexpected dataset size')
    if len(set(train_ids) | set(val_ids)) != 50000 or set(train_ids) & set(val_ids):
        raise ValueError('Training/validation split is not a disjoint partition')
    expected = torch.randperm(50000, generator=torch.Generator().manual_seed(42)).tolist()
    if train_ids != expected[:45000] or val_ids != expected[45000:]:
        raise ValueError('Dataset indices do not match original split seed 42')
    if list(val_dataset.classes) != CLASSES or list(test_dataset.classes) != CLASSES:
        raise ValueError('Unexpected class mapping')
    splits = {'train': (Subset(val_dataset, train_ids), train_ids),
              'val': (val_subset, val_ids),
              'test': (test_dataset, list(range(len(test_dataset))))}
    return {name: (DataLoader(ds, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=device.type=='cuda'), ids)
            for name, (ds, ids) in splits.items()}


@torch.inference_mode()
def infer(model, loader, device, max_batches=None):
    model.eval()
    logits, labels = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits.append(model(x.to(device, non_blocking=True)).cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def plot_results(folder, split, metrics, bins):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm = np.asarray(metrics['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(8,7))
    img = ax.imshow(cm, cmap='Blues')
    fig.colorbar(img, ax=ax)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted label', ylabel='True label', title=f'{split}: confusion matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(10):
        for j in range(10):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(folder/f'{split}_confusion_matrix.png',dpi=160); plt.close(fig)
    populated = [b for b in bins if b['count']]
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    ax.bar([(b['lower']+b['upper'])/2 for b in populated],
           [b['accuracy'] for b in populated], width=0.9/len(bins), alpha=.45,
           label='Bin accuracy')
    ax.scatter([b['confidence'] for b in populated],[b['accuracy'] for b in populated],
               s=22,label='Mean confidence / accuracy')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Confidence',ylabel='Accuracy',
           title=f'{split}: reliability (ECE={metrics["ece"]:.4f})')
    ax.legend(); fig.tight_layout(); fig.savefig(folder/f'{split}_reliability.png',dpi=160); plt.close(fig)


def evaluate_run(name, loaders, device, n_bins, smoke, validation_only,
                 results_dir, checkpoints_dir):
    from models.resnet import ResNet18
    result = results_dir / name
    checkpoint = checkpoints_dir / name / 'best.pth'
    config = json.loads((result/'config.json').read_text(encoding='utf-8'))
    # Only load checkpoints from your own training runs: these contain Python RNG objects.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['config'] != config:
        raise ValueError(f'{name}: checkpoint config differs from config.json')
    if (name != f"{config['experiment']}_seed{config['seed']}" or config['smoke_test']
            or config['dataset'] != 'CIFAR-10' or config['split_seed'] != 42
            or config['architecture'] != 'ResNet18 (kuangliu/pytorch-cifar)'
            or config['epochs'] != 200 or config['batch_size'] != 128
            or [config[k] for k in ('train_size','val_size','test_size')] != [45000,5000,10000]):
        raise ValueError(f'{name}: incompatible training configuration')
    if state['epoch'] != state['best_epoch'] or not 1 <= state['epoch'] <= config['epochs']:
        raise ValueError(f'{name}: checkpoint is not the recorded best epoch')
    p = float(config['dropout'])
    # Baseline ResNet18 has no dropout argument; updated version does.
    model = ResNet18(dropout=p) if p else ResNet18()
    model.load_state_dict(state['model'], strict=True)
    model.to(device).eval()
    best_epoch = state['best_epoch']; best_val = state['best_val_acc']
    del state
    destination = result / ('evaluation_validation' if validation_only else 'evaluation')
    if not smoke and destination.exists():
        raise FileExistsError(f'{destination} already exists; preserve or rename it before rerunning')
    splits = ['train','val'] if validation_only else ['train','val','test']
    report = {'run':name,'config':config,'best_epoch':best_epoch,'best_val_acc_pct':best_val,
              'checkpoint_sha256':sha256(checkpoint),'n_bins':n_bins,'classes':CLASSES,
              'accuracy_unit':'percent','ece_unit':'fraction','brier_definition':'mean sum across classes',
              'torch_version':torch.__version__,'device':str(device),
              'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
              'evaluation_source_sha256': {str(p.relative_to(ROOT)):sha256(p) for p in
                   [ROOT/'src'/f for f in ('evaluate.py','metrics.py','dataset.py','models/resnet.py')]},
              'splits':{}}
    tmp = None if smoke else Path(tempfile.mkdtemp(prefix='.evaluation_tmp_',dir=result))
    try:
        for split in splits:
            loader, ids = loaders[split]
            logits, labels = infer(model, loader, device, 2 if smoke else None)
            if not smoke and len(labels) != len(ids):
                raise RuntimeError(f'{split}: incomplete inference')
            m, probs, bins = classification_metrics(logits, labels, n_bins)
            print(f'{name} {split}: n={len(labels)} acc={m["accuracy_pct"]:.4f}% NLL={m["nll"]:.6f} ECE={m["ece"]:.6f} Brier={m["brier"]:.6f}',flush=True)
            report['splits'][split] = m
            if tmp is not None:
                np.savez_compressed(tmp/f'{split}_predictions.npz', logits=logits, labels=labels,
                                    probabilities=probs, sample_indices=np.asarray(ids))
                with (tmp/f'{split}_calibration_bins.csv').open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=list(bins[0])); writer.writeheader(); writer.writerows(bins)
                plot_results(tmp,split,m,bins)
        if smoke:
            print(f'SMOKE TEST PASSED: {name} (partial data, no results saved)',flush=True)
            return
        # Compare with the original validation and, if available, final test result.
        checks = {'val_accuracy_delta_pp': report['splits']['val']['accuracy_pct'] - best_val}
        if abs(checks['val_accuracy_delta_pp']) > 0.05:
            raise RuntimeError(f'{name}: validation accuracy mismatch: {checks}')
        if 'test' in splits:
            report['generalisation_gap_pp'] = report['splits']['train']['accuracy_pct'] - report['splits']['test']['accuracy_pct']
            original = result/'final_test.json'
            if original.exists():
                old = json.loads(original.read_text(encoding='utf-8'))
                if old['best_epoch'] != best_epoch:
                    raise RuntimeError(f'{name}: original test checkpoint mismatch')
                checks.update(test_accuracy_delta_pp=report['splits']['test']['accuracy_pct']-old['test_acc'],
                              test_nll_delta=report['splits']['test']['nll']-old['test_loss'])
                if abs(checks['test_accuracy_delta_pp']) > 0.05 or abs(checks['test_nll_delta']) > .005:
                    raise RuntimeError(f'{name}: original test result mismatch: {checks}')
        report['consistency_checks'] = checks
        write_json(tmp/'metrics.json',report)
        tmp.rename(destination)
        print(f'Saved {destination}',flush=True)
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', default=['B0_seed42','B0_seed43','B0_seed44'])
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bins', type=int, default=15)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results',
                        help='Parent of run result folders; relative to project root')
    parser.add_argument('--checkpoints-dir', type=Path, default=ROOT/'checkpoints',
                        help='Parent of run checkpoint folders; relative to project root')
    args=parser.parse_args()
    if args.workers < 0 or args.bins < 1 or any(not re.fullmatch(r'[A-Za-z0-9_-]+',r) for r in args.runs):
        parser.error('Invalid workers, bins or run names')
    os.chdir(ROOT)
    results_dir = args.results_dir.resolve()
    checkpoints_dir = args.checkpoints_dir.resolve()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    device=torch.device(args.device)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    loaders=make_loaders(128,args.workers,device)
    for name in args.runs:
        evaluate_run(name,loaders,device,args.bins,args.smoke_test,args.validation_only,
                     results_dir,checkpoints_dir)


if __name__=='__main__':
    main()
