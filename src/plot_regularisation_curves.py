"""Summarise three-seed training histories and plot learning curves; no GPU needed."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

IDS = ('D1', 'D2', 'W1', 'W2', 'M1', 'M2')
SEEDS = (42, 43, 44)
METHODS = {'D': 'dropout', 'W': 'weight_decay', 'M': 'mixup'}
LABELS = {'B0':'B0 (baseline)', 'D1':'D1 (p=0.2)', 'D2':'D2 (p=0.5)',
          'W1':'W1 (WD=0.0001)', 'W2':'W2 (WD=0.0005)',
          'M1':'M1 (alpha=0.2)', 'M2':'M2 (alpha=1.0)'}
COLORS = {'B':'#555555', 'D':'#0072B2', 'W':'#009E73', 'M':'#D55E00'}
METRICS = ('train_acc', 'val_acc', 'train_loss', 'val_loss', 'lr')
EPOCHS = np.arange(1, 201)


def read_history(stream, name):
    rows = list(csv.DictReader(stream))
    if [int(r['epoch']) for r in rows] != list(EPOCHS):
        raise ValueError(f'{name}: expected epochs 1-200 in order')
    arr = np.array([[float(r[k]) for k in METRICS] for r in rows])
    if not np.isfinite(arr).all():
        raise ValueError(f'{name}: non-finite metrics')
    if ((arr[:, :2] < 0) | (arr[:, :2] > 100)).any() or (arr[:, 2:] < 0).any():
        raise ValueError(f'{name}: invalid metric range')
    return arr


def load_regularisation(args):
    data = {}
    if args.zip:
        with zipfile.ZipFile(args.zip) as z:
            for exp in IDS:
                runs = []
                for seed in SEEDS:
                    suffix = f'{METHODS[exp[0]]}/{exp}_seed{seed}/history.csv'
                    paths = [n for n in z.namelist() if n == suffix or n.endswith('/' + suffix)]
                    if len(paths) != 1:
                        raise ValueError(f'Expected one {suffix}, found {len(paths)}')
                    with z.open(paths[0]) as f:
                        runs.append(read_history(io.TextIOWrapper(f, encoding='utf-8-sig'), paths[0]))
                data[exp] = np.stack(runs)
    else:
        for exp in IDS:
            runs = []
            for seed in SEEDS:
                p = args.results_dir / METHODS[exp[0]] / f'{exp}_seed{seed}' / 'history.csv'
                with p.open(encoding='utf-8-sig', newline='') as f:
                    runs.append(read_history(f, p))
            data[exp] = np.stack(runs)
    if args.baseline_dir:
        runs = []
        for seed in SEEDS:
            p = args.baseline_dir / f'B0_seed{seed}' / 'history.csv'
            with p.open(encoding='utf-8-sig', newline='') as f:
                runs.append(read_history(f, p))
        data = {'B0': np.stack(runs), **data}
    return data


def write_tables(data, out):
    with (out/'epoch_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        stats = ('mean', 'sample_sd', 'min', 'max')
        w.writerow(['experiment','epoch','n_seeds']+[f'{m}_{s}' for m in METRICS for s in stats])
        for exp, a in data.items():
            mean, sd, lo, hi = a.mean(0), a.std(0, ddof=1), a.min(0), a.max(0)
            for i, epoch in enumerate(EPOCHS):
                w.writerow([exp, epoch, len(SEEDS)]+[v for j in range(len(METRICS)) for v in (mean[i,j], sd[i,j], lo[i,j], hi[i,j])])
    with (out/'training_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['experiment','final_train_acc_pct','final_val_acc_pct','final_val_acc_sd_pp','final_train_loss','final_val_loss','final_val_loss_sd','min_mean_val_loss_epoch','min_mean_val_loss','loss_increase_from_min_pct','peak_mean_val_acc_epoch','peak_mean_val_acc_pct'])
        for exp,a in data.items():
            m=a.mean(0); i=m[:,3].argmin(); j=m[:,1].argmax(); end=m[-1]
            w.writerow([exp,end[0],end[1],a[:,-1,1].std(ddof=1),end[2],end[3],a[:,-1,3].std(ddof=1),i+1,m[i,3],100*(end[3]/m[i,3]-1),j+1,m[j,1]])


def style_axis(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_xlim(1,200)
    ax.set_xticks([1,50,100,150,200])
    ax.set_xlabel('Epoch')


def comparison(data, out, metric, ylabel, filename):
    j=METRICS.index(metric)
    fig,ax=plt.subplots(figsize=(9,4.9),layout='constrained')
    for exp,a in data.items():
        ax.plot(EPOCHS,a.mean(0)[:,j],color=COLORS[exp[0]],
                linestyle='--' if exp.endswith('2') else '-',lw=1.8,label=LABELS[exp])
    style_axis(ax); ax.set_ylabel(ylabel)
    if metric=='val_acc':
        ax.set_ylim(30,100)
        inset = ax.inset_axes([.49,.09,.48,.42])
        for exp,a in data.items():
            inset.plot(EPOCHS,a.mean(0)[:,j],color=COLORS[exp[0]],
                       linestyle='--' if exp.endswith('2') else '-',lw=1.25)
        inset.set_xlim(140,200); inset.set_ylim(90,96.5)
        inset.set_xticks([140,160,180,200]); inset.set_yticks([90,92,94,96])
        inset.set_title('Late training (epochs 140-200)',fontsize=9)
        inset.tick_params(labelsize=8); inset.grid(axis='y',alpha=.2)
    else: ax.set_ylim(bottom=0)
    # Reserve separate space for legend so it never obscures learning curves.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center', ncol=3,frameon=False,fontsize=9)
    fig.savefig(out/filename,dpi=300,facecolor='white'); plt.close(fig)


def panels(data,out, kind):
    exps=list(data); cols=2; rows=(len(exps)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(10,2.9*rows),sharex=True,sharey=True,layout='constrained',squeeze=False)
    ix=(0,1) if kind=='acc' else (2,3)
    for exp,ax in zip(exps,axes.flat):
        a=data[exp]
        for j,c,label in zip(ix,('#0072B2','#D55E00'),('Training','Validation')):
            v=a[:,:,j]; ax.plot(EPOCHS,v.mean(0),color=c,lw=1.5,label=label)
            ax.fill_between(EPOCHS,v.min(0),v.max(0),color=c,alpha=.12,linewidth=0)
        style_axis(ax); ax.set_title(LABELS[exp]+(' | mixed training' if exp.startswith('M') else ''),fontsize=10)
        ax.set_ylabel('Accuracy (%)' if kind=='acc' else 'Cross-entropy loss')
        if kind=='acc': ax.set_ylim(0,100)
        else: ax.set_ylim(bottom=0)
    for ax in list(axes.flat)[len(exps):]: ax.set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    fig.savefig(out/f'train_val_{kind}_panels.png',dpi=300,facecolor='white'); plt.close(fig)


def main():
    root=Path(__file__).resolve().parent.parent
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--results-dir',type=Path,default=root/'results'/'regularisation')
    g.add_argument('--zip',type=Path,help='Read original regularisation ZIP without extracting it')
    p.add_argument('--baseline-dir',type=Path,help='Optional parent of B0_seed42/43/44')
    p.add_argument('--output-dir',type=Path,default=root/'results'/'regularisation'/'training_comparison')
    args=p.parse_args()
    data=load_regularisation(args)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10})
    write_tables(data,args.output_dir)
    comparison(data,args.output_dir,'val_acc','Validation accuracy (%)','validation_accuracy.png')
    comparison(data,args.output_dir,'val_loss','Validation cross-entropy loss','validation_loss.png')
    panels(data,args.output_dir,'acc'); panels(data,args.output_dir,'loss')
    print(f'Saved {len(data)} configurations x {len(SEEDS)} seeds to {args.output_dir}')

if __name__=='__main__':
    main()
