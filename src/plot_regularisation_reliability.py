"""Summarise CIFAR-10 best-checkpoint test reliability and plot pooled bins.
Run: py -3.11 src/plot_regularisation_reliability.py
If B0 raw files are absent, supply --baseline-csv baseline_reliability_reference.csv.
Only numpy and matplotlib required. No checkpoints or GPU required.
"""
import argparse, csv, json, math
from pathlib import Path
from statistics import mean, stdev
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IDS = ['B0','D1','D2','W1','W2','M1','M2']
SEEDS = [42,43,44]
FIELDS = ['accuracy_pct','nll','ece','brier','confidence_pct','signed_gap_pp']
EXPECTED = dict(B0=(0,0,0),D1=(.2,0,0),D2=(.5,0,0),W1=(0,.0001,0),W2=(0,.0005,0),M1=(0,0,.2),M2=(0,0,1))

def find(root, exp, seed):
    paths = [p/'evaluation' for p in root.rglob(f'{exp}_seed{seed}') if p.is_dir() and (p/'evaluation'/'metrics.json').is_file()]
    if len(paths)>1: raise ValueError(f'Duplicate run: {exp}_seed{seed}')
    return paths[0] if paths else None

def read_run(path, exp, seed):
    d = json.loads((path/'metrics.json').read_text(encoding='utf-8'))
    cfg=d['config']; m=d['splits']['test']
    if d['run'] != f'{exp}_seed{seed}' or cfg['experiment']!=exp or cfg['seed']!=seed or cfg['dataset']!='CIFAR-10' or cfg['split_seed']!=42 or cfg['epochs']!=200 or tuple(cfg[k] for k in ('dropout','weight_decay','mixup_alpha'))!=EXPECTED[exp]:
        raise ValueError(f'Incompatible run: {path}')
    if d['n_bins']!=15 or d['accuracy_unit']!='percent' or d['ece_unit']!='fraction' or d['brier_definition']!='mean sum across classes' or m['n_samples']!=10000:
        raise ValueError(f'Incompatible metric definitions: {path}')
    with (path/'test_calibration_bins.csv').open(encoding='utf-8-sig',newline='') as f: b=list(csv.DictReader(f))
    edges=np.array([[float(x['lower']),float(x['upper'])] for x in b]); expected=np.column_stack((np.arange(15)/15,np.arange(1,16)/15))
    if edges.shape!=(15,2) or not np.allclose(edges,expected,rtol=0,atol=1e-12): raise ValueError(f'Invalid bin edges: {path}')
    n=np.array([int(x['count']) for x in b]); a=np.array([float(x['accuracy']) if k else 0 for x,k in zip(b,n)]); c=np.array([float(x['confidence']) if k else 0 for x,k in zip(b,n)])
    used=n>0
    if np.any(n<0) or n.sum()!=10000 or not np.isfinite(a).all() or not np.isfinite(c).all() or np.any((a<0)|(a>1)) or np.any(c[used]<edges[used,0]-1e-10) or np.any(c[used]>edges[used,1]+1e-10) or not np.allclose(n*a,np.round(n*a),rtol=0,atol=1e-6): raise ValueError(f'Invalid bin statistics: {path}')
    acc=np.dot(n,a)/n.sum(); conf=np.dot(n,c)/n.sum(); ece=np.dot(n,abs(a-c))/n.sum()
    if not math.isclose(acc*100,m['accuracy_pct'],abs_tol=1e-8) or not math.isclose(ece,m['ece'],abs_tol=1e-10): raise ValueError(f'Bin/metric mismatch: {path}')
    if not all(math.isfinite(m[k]) and m[k]>=0 for k in ['nll','ece','brier']): raise ValueError(f'Invalid metric: {path}')
    row=dict(experiment=exp,seed=seed,source='raw metrics and calibration bins',accuracy_pct=m['accuracy_pct'],nll=m['nll'],ece=m['ece'],brier=m['brier'],confidence_pct=100*conf,signed_gap_pp=100*(conf-acc))
    return row, np.stack((n,n*a,n*c))

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-dir',type=Path,default=ROOT/'results');p.add_argument('--output-dir',type=Path,default=ROOT/'results'/'reliability_summary');p.add_argument('--baseline-csv',type=Path);args=p.parse_args()
    if not args.results_dir.is_dir(): p.error('Results directory not found')
    rows=[]; pooled={}
    for exp in IDS:
        paths=[find(args.results_dir,exp,s) for s in SEEDS]
        if exp=='B0' and not any(paths) and args.baseline_csv:
            with args.baseline_csv.open(encoding='utf-8-sig',newline='') as f: ref=list(csv.DictReader(f))
            if sorted(int(r['seed']) for r in ref)!=SEEDS: raise ValueError('Invalid B0 seeds')
            rows.extend(dict(experiment='B0',seed=int(r['seed']),source='Baseline Report Table 3 (rounded)',**{k:float(r[k]) for k in FIELDS}) for r in sorted(ref,key=lambda r:int(r['seed'])));continue
        if not all(paths): raise FileNotFoundError(f'Missing raw evaluation for {exp}: {paths}')
        data=[read_run(path,exp,s) for path,s in zip(paths,SEEDS)]
        rows.extend(r for r,b in data);pooled[exp]=np.sum([b for r,b in data],axis=0)
    summaries=[];bins=[]
    for exp in IDS:
        group=[r for r in rows if r['experiment']==exp];out=dict(experiment=exp,n_seeds=3,source=group[0]['source'])
        for k in FIELDS: out.update({k+'_mean':mean(r[k] for r in group),k+'_sd':stdev(r[k] for r in group)})
        out.update(pooled_ece='',highest_bin_fraction_pct='',highest_bin_accuracy_pct='',highest_bin_confidence_pct='',highest_bin_share_of_errors_pct='')
        if exp in pooled:
            n,correct,cs=pooled[exp];a=np.divide(correct,n,out=np.zeros(15),where=n>0);c=np.divide(cs,n,out=np.zeros(15),where=n>0)
            out.update(pooled_ece=np.dot(n,abs(a-c))/n.sum(),highest_bin_fraction_pct=100*n[-1]/n.sum(),highest_bin_accuracy_pct=100*a[-1] if n[-1] else '',highest_bin_confidence_pct=100*c[-1] if n[-1] else '',highest_bin_share_of_errors_pct=100*(n[-1]-correct[-1])/(n-correct).sum() if (n-correct).sum() else '')
            for i in range(15): bins.append(dict(experiment=exp,lower=i/15,upper=(i+1)/15,count=int(n[i]),accuracy=a[i] if n[i] else '',confidence=c[i] if n[i] else '',fraction=n[i]/n.sum(),incorrect_count=round(n[i]-correct[i])))
        summaries.append(out)
    args.output_dir.mkdir(parents=True,exist_ok=True);write(args.output_dir/'reliability_per_seed.csv',rows);write(args.output_dir/'reliability_summary.csv',summaries);write(args.output_dir/'pooled_calibration_bins.csv',bins)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
    plot_ids=list(pooled); cols=3; nrows=math.ceil(len(plot_ids)/cols)
    for kind in ['reliability','confidence']:
        fig,axes=plt.subplots(nrows,cols,figsize=(10,3.2*nrows),squeeze=False,sharex=True,sharey=True)
        for ax,exp in zip(axes.flat,plot_ids):
            n,correct,cs=pooled[exp]; mask=n>0; a=np.divide(correct,n,out=np.zeros(15),where=mask);c=np.divide(cs,n,out=np.zeros(15),where=mask)
            s=next(r for r in summaries if r['experiment']==exp)
            if kind=='reliability':
                ax.plot([0,1],[0,1],ls='--',color='.6',lw=1)
                ax.plot(c[mask],a[mask],lw=1,color='C0',alpha=.65)
                ax.scatter(c[mask],a[mask],s=9+125*np.sqrt(n[mask]/n.sum()),color='C0',alpha=.8,edgecolors='white',linewidths=.35,clip_on=False)
                ax.set(xlim=(0,1),ylim=(0,1),title=f"{exp} | mean ECE {s['ece_mean']:.4f}")
            else:
                ax.bar((np.arange(15)+.5)/15,100*n/n.sum(),width=.9/15,alpha=.75)
                ax.set(xlim=(0,1),ylim=(0,100),title=f"{exp} | mean conf. {s['confidence_pct_mean']:.2f}%")
            ax.grid(alpha=.2); ax.set_axisbelow(True)
        for ax in list(axes.flat)[len(plot_ids):]: ax.set_visible(False)
        fig.supxlabel('Mean prediction confidence in bin' if kind=='reliability' else 'Prediction confidence',y=.065);fig.supylabel('Empirical accuracy' if kind=='reliability' else 'Predictions (%)')
        foot=('Pooled over three seeds (30,000 predictions per configuration). Marker size increases with bin count.' if kind=='reliability' else '15 equal-width bins; pooled over three seeds (30,000 predictions per configuration).')
        if 'B0' not in pooled: foot+=' B0 bins unavailable; see baseline report.'
        fig.text(.5,.012,foot,ha='center',fontsize=8);fig.tight_layout(rect=(.03,.105,1,1));fig.savefig(args.output_dir/('reliability_diagrams.png' if kind=='reliability' else 'confidence_distribution.png'),bbox_inches='tight');plt.close(fig)
    print(f'Saved to {args.output_dir}')
if __name__=='__main__': main()
