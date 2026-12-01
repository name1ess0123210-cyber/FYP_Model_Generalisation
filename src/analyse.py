"""Summarise completed independent seed runs; no GPU or model loading."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default='B0')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results',
                        help='Parent of run result folders; relative to project root')
    args=parser.parse_args()
    results_dir = (ROOT / args.results_dir).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.experiment) or len(set(args.seeds)) != len(args.seeds) or len(args.seeds)<3:
        parser.error('Use a valid experiment name and at least three distinct seeds')
    reports=[]
    for seed in args.seeds:
        name=f'{args.experiment}_seed{seed}'
        r=json.loads((results_dir/name/'evaluation'/'metrics.json').read_text(encoding='utf-8'))
        if r['run']!=name or r['config']['seed']!=seed:
            raise ValueError(f'Unexpected report: {name}')
        reports.append(r)
    keys=('architecture','dataset','split_seed','train_size','val_size','test_size','batch_size',
          'epochs','learning_rate','momentum','weight_decay','dropout','mixup_alpha','scheduler')
    first=reports[0]
    for r in reports[1:]:
        if any(r['config'][k]!=first['config'][k] for k in keys) or r['n_bins']!=first['n_bins'] or r['classes']!=first['classes']:
            raise ValueError('Incompatible runs; do not pool these seeds')
    rows=[]
    for r in reports:
        row={'seed':r['config']['seed'],'best_epoch':r['best_epoch'],'generalisation_gap_pp':r['generalisation_gap_pp']}
        for split in ('train','val','test'):
            for metric in ('accuracy_pct','nll','ece','brier'):
                row[f'{split}_{metric}']=r['splits'][split][metric]
        for cls,acc in zip(r['classes'],r['splits']['test']['per_class_accuracy_pct']):
            row[f'test_accuracy_pct_{cls}']=acc
        rows.append(row)
    summary=[]
    for k in rows[0]:
        if k in ('seed','best_epoch'): continue
        values=[r[k] for r in rows]
        if any(v is None for v in values):
            raise ValueError(f'Missing class or metric: {k}; check full test set')
        summary.append({'metric':k,'n_seeds':len(values),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)})
    output=results_dir/f'{args.experiment}_evaluation_summary'
    output.mkdir(exist_ok=False)
    with (output/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (output/'mean_std.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    (output/'summary.json').write_text(json.dumps({'experiment':args.experiment,'seeds':args.seeds,'n_bins':first['n_bins'],'metrics':summary},indent=2)+'\n',encoding='utf-8')
    for row in summary:
        print(f'{row["metric"]}: {row["mean"]:.6f} +/- {row["sample_sd"]:.6f}')
    print(f'Saved {output}')

if __name__=='__main__':
    main()
