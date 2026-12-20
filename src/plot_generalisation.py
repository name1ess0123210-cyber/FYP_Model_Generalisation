"""Compare best-checkpoint CIFAR-10 accuracy and generalisation gaps.

Run from project root: py -3.11 src/plot_generalisation.py
If B0 metrics are unavailable, explicitly pass --baseline-csv PATH to the
supplied baseline_report_reference.csv (rounded values transcribed from Table 3).
Requires matplotlib; no GPU/model loading. Reads metrics.json, not history.csv.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
IDS = ['B0', 'D1', 'D2', 'W1', 'W2', 'M1', 'M2']
SEEDS = [42, 43, 44]
FIELDS = ['train_acc_pct', 'val_acc_pct', 'test_acc_pct', 'gap_pp']
COLOURS = ['#777777', '#0072B2', '#0072B2', '#009E73', '#009E73', '#D55E00', '#D55E00']


def read_run(path, exp, seed):
    data = json.loads(path.read_text(encoding='utf-8'))
    cfg = data['config']
    if data['run'] != f'{exp}_seed{seed}' or cfg['experiment'] != exp or cfg['seed'] != seed:
        raise ValueError(f'Run mismatch: {path}')
    if cfg['dataset'] != 'CIFAR-10' or cfg['split_seed'] != 42 or cfg['epochs'] != 200:
        raise ValueError(f'Incompatible configuration: {path}')
    expected = dict(B0=(0,0,0), D1=(.2,0,0), D2=(.5,0,0), W1=(0,.0001,0), W2=(0,.0005,0), M1=(0,0,.2), M2=(0,0,1))
    if tuple(cfg[k] for k in ('dropout','weight_decay','mixup_alpha')) != expected[exp]:
        raise ValueError(f'Wrong regularisation settings: {path}')
    if data['accuracy_unit'] != 'percent' or not 1 <= data['best_epoch'] <= 200:
        raise ValueError(f'Invalid accuracy unit or epoch: {path}')
    vals = []
    for split, size in [('train',45000),('val',5000),('test',10000)]:
        m = data['splits'][split]
        if m['n_samples'] != size or not math.isfinite(m['accuracy_pct']) or not 0 <= m['accuracy_pct'] <= 100:
            raise ValueError(f'Invalid {split} metrics: {path}')
        vals.append(m['accuracy_pct'])
    gap = data['generalisation_gap_pp']
    if not math.isclose(gap, vals[0]-vals[2], abs_tol=1e-8):
        raise ValueError(f'Gap mismatch: {path}')
    return dict(experiment=exp, seed=seed, best_epoch=data['best_epoch'],
                **dict(zip(FIELDS, vals+[gap])), source='metrics.json')


def find_run(root, exp, seed):
    name = f'{exp}_seed{seed}'
    paths = [p/'evaluation'/'metrics.json' for p in root.rglob(name) if p.is_dir()]
    paths = [p for p in paths if p.is_file()]
    if len(paths)>1:
        raise ValueError(f'Duplicate metrics files for {name}: {paths}')
    return paths[0] if paths else None


def read_reference(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        raw = list(csv.DictReader(f))
    rows = [dict(experiment='B0', seed=int(r['seed']), best_epoch=int(r['best_epoch']),
                 **{k:float(r[k]) for k in FIELDS}, source='Baseline Report Table 3 (rounded)') for r in raw]
    if sorted(r['seed'] for r in rows) != SEEDS or any(not math.isfinite(r[k]) for r in rows for k in FIELDS):
        raise ValueError('Invalid baseline reference')
    return sorted(rows,key=lambda r:r['seed'])


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'generalisation_summary')
    parser.add_argument('--baseline-csv', type=Path, help='Explicit fallback if all B0 metrics are missing')
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error('Results directory does not exist')
    rows = []
    for exp in IDS:
        paths = [find_run(args.results_dir, exp, s) for s in SEEDS]
        if exp=='B0' and not any(paths) and args.baseline_csv:
            rows.extend(read_reference(args.baseline_csv)); continue
        if not all(paths):
            raise FileNotFoundError(f'Missing metrics for {exp}: {[s for s,p in zip(SEEDS,paths) if p is None]}')
        rows.extend(read_run(p,exp,s) for s,p in zip(SEEDS,paths))
    summaries = []
    for exp in IDS:
        group = [r for r in rows if r['experiment']==exp]
        out = dict(experiment=exp, n_seeds=len(group), source=group[0]['source'])
        for k in FIELDS:
            values = [r[k] for r in group]
            out.update({k+'_mean':mean(values), k+'_sd':stdev(values)})
        summaries.append(out)
    for out in summaries:
        out['test_change_vs_B0_pp'] = out['test_acc_pct_mean']-summaries[0]['test_acc_pct_mean']
        out['gap_change_vs_B0_pp'] = out['gap_pp_mean']-summaries[0]['gap_pp_mean']
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'per_seed.csv',rows)
    write_csv(args.output_dir/'generalisation_summary.csv',summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
    fallback = rows[0]['source'] != 'metrics.json'
    for metric, ylabel, filename in [('test_acc_pct','Test accuracy (%)','test_accuracy.png'),('gap_pp','Generalisation gap (pp)','generalisation_gap.png')]:
        fig, ax = plt.subplots(figsize=(8.2,4.8))
        means = [r[metric+'_mean'] for r in summaries]
        sds = [r[metric+'_sd'] for r in summaries]
        if metric=='gap_pp':
            ax.bar(range(7),means,color=COLOURS,alpha=.26,width=.62,zorder=1)
            ax.set_ylim(0,9)
        else:
            ax.set_ylim(min(r[metric] for r in rows)-.4,max(r[metric] for r in rows)+.65)
        ax.axhline(means[0],linestyle='--',color='#777777',linewidth=1,alpha=.65,zorder=1)
        for i, exp in enumerate(IDS):
            group = [r for r in rows if r['experiment']==exp]
            ax.scatter([i-.20,i,i+.20],[r[metric] for r in group],color=COLOURS[i],alpha=.65,s=24,zorder=3,edgecolors='none')
            ax.errorbar(i,means[i],yerr=sds[i],fmt='D',color=COLOURS[i],capsize=5,markersize=6,linewidth=1.6,zorder=4)
            ax.annotate(f'{means[i]:.2f}',(i, max(means[i]+sds[i],max(r[metric] for r in group))),xytext=(0,7),textcoords='offset points',ha='center',fontsize=10)
        ax.set_xticks(range(7),IDS);ax.set_xlim(-.55,6.55);ax.set_ylabel(ylabel);ax.set_xlabel('Experiment configuration')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.legend(handles=[Line2D([0],[0],marker='D',color='#444444',linestyle='none',label='Mean ± sample SD'),Line2D([0],[0],marker='o',color='#777777',linestyle='none',label='Individual seed'),Line2D([0],[0],color='#777777',linestyle='--',label='B0 mean')],loc='upper left' if metric=='test_acc_pct' else 'upper right',fontsize=9,ncol=3,frameon=False,bbox_to_anchor=(0,1.08,1,.1),mode='expand')
        if fallback: fig.text(.5,.015,'B0: rounded seed values from Baseline Report, Table 3; other runs: metrics.json.',ha='center',fontsize=9,color='#555555')
        fig.tight_layout(rect=(0,.045 if fallback else 0,1,.93));fig.savefig(args.output_dir/filename,bbox_inches='tight');plt.close(fig)
    print(f'Saved results to {args.output_dir}')


if __name__=='__main__':
    main()
