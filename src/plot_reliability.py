"""Plot pooled top-label calibration and confidence-bin counts across repeated runs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_bins(path):
    d = pd.read_csv(path)
    cols = ['lower', 'upper', 'count', 'accuracy', 'confidence']
    if not set(cols).issubset(d.columns):
        raise ValueError(f'{path}: missing required columns')
    d = d[cols].apply(pd.to_numeric, errors='raise').sort_values('lower').reset_index(drop=True)
    lo, hi, n = (d[c].to_numpy() for c in cols[:3])
    if len(d) == 0 or not np.isfinite(d[cols[:3]].to_numpy()).all() or not np.isclose(lo[0], 0) or not np.isclose(hi[-1], 1) or not np.allclose(lo[1:], hi[:-1]) or np.any(hi <= lo):
        raise ValueError(f'{path}: invalid bin edges')
    if np.any(n < 0) or np.any(n != np.floor(n)) or n.sum() == 0:
        raise ValueError(f'{path}: invalid counts')
    used = n > 0
    a, c = d.accuracy.to_numpy(), d.confidence.to_numpy()
    if not np.isfinite(a[used]).all() or not np.isfinite(c[used]).all() or np.any((a[used] < 0) | (a[used] > 1)) or np.any((c[used] < lo[used]-1e-8) | (c[used] > hi[used]+1e-8)):
        raise ValueError(f'{path}: invalid accuracy/confidence in nonempty bins')
    if not np.allclose(n[used]*a[used], np.round(n[used]*a[used]), atol=1e-6, rtol=0):
        raise ValueError(f'{path}: accuracy does not match integer correct counts')
    d.loc[~used, ['accuracy', 'confidence']] = np.nan
    return d


def summarise(d):
    n = d['count'].to_numpy(); a = d.accuracy.fillna(0).to_numpy(); c = d.confidence.fillna(0).to_numpy()
    w = n/n.sum()
    return dict(n_predictions=int(n.sum()), accuracy=np.dot(w,a), mean_confidence=np.dot(w,c), signed_gap=np.dot(w,c-a), ece=np.dot(w,np.abs(c-a)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path('results/baseline'))
    p.add_argument('--experiment', default='B0')
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    p.add_argument('--split', choices=['train','val','test'], default='test')
    p.add_argument('--files', type=Path, nargs='+', help='Explicit CSV paths, in the same order as --seeds')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds): p.error('Seeds must be unique')
    paths = args.files or [args.results_dir/f'{args.experiment}_seed{s}'/'evaluation'/f'{args.split}_calibration_bins.csv' for s in args.seeds]
    if len(paths) != len(args.seeds): p.error('--files and --seeds must have equal length')
    if len({x.resolve() for x in paths}) != len(paths): p.error('Input files must be distinct')
    ds = [read_bins(x) for x in paths]
    edges = ds[0][['lower','upper']].to_numpy()
    if any(len(d)!=len(edges) or not np.allclose(d[['lower','upper']].to_numpy(),edges,rtol=0,atol=1e-10) for d in ds):
        raise ValueError('All runs must have identical bin boundaries')
    stats = pd.DataFrame([dict(seed=s, **summarise(d)) for s,d in zip(args.seeds,ds)])
    counts = np.stack([d['count'].to_numpy() for d in ds]); n=counts.sum(axis=0)
    pooled = ds[0][['lower','upper']].copy(); pooled['count']=n
    for col in ['accuracy','confidence']:
        totals = (counts*np.stack([d[col].fillna(0).to_numpy() for d in ds])).sum(axis=0)
        pooled[col] = np.divide(totals,n,out=np.full(len(n),np.nan),where=n>0)
    pooled['signed_gap']=pooled.confidence-pooled.accuracy
    pooled['fraction']=n/n.sum()
    output=args.output_dir or args.results_dir/f'{args.experiment}_reliability_figures'
    output.mkdir(parents=True, exist_ok=True)
    prefix=args.split
    pooled.to_csv(output/f'{prefix}_pooled_calibration_bins.csv',index=False)
    stats.to_csv(output/f'{prefix}_calibration_per_seed.csv',index=False)
    metrics = stats.drop(columns=['seed','n_predictions'])
    metrics.agg(['mean','std']).T.to_csv(output/f'{prefix}_calibration_mean_std.csv',index_label='metric')
    fig, ax = plt.subplots(figsize=(6.5,5.7))
    ax.plot([0,1],[0,1],'--',label='Perfect calibration',color='0.4',linewidth=1.4)
    for s,d in zip(args.seeds,ds):
        use=d['count']>0
        ax.plot(d.loc[use,'confidence'],d.loc[use,'accuracy'],'.-',alpha=.5,linewidth=1,markersize=4,label=f'Seed {s}')
    use=n>0
    ax.plot(pooled.loc[use,'confidence'],pooled.loc[use,'accuracy'],'o-',color='black',linewidth=2,markersize=5,label='Pooled (count-weighted)')
    ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel='Mean confidence',ylabel='Empirical accuracy',title=f'{args.experiment}: {prefix.capitalize()} reliability diagram')
    ax.set_aspect('equal',adjustable='box'); ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(output/f'{prefix}_combined_reliability.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.4)); lo=pooled.lower.to_numpy(); hi=pooled.upper.to_numpy()
    ax.bar(lo,100*n/n.sum(),width=hi-lo,align='edge',edgecolor='white')
    ax.set(xlim=(0,1),ylim=(0,105),xlabel='Confidence bin',ylabel='Share of predictions (%)',title=f'{args.experiment}: {prefix.capitalize()} confidence distribution')
    ax.annotate(f'{100*n[-1]/n.sum():.2f}%',((lo[-1]+hi[-1])/2,100*n[-1]/n.sum()),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(output/f'{prefix}_confidence_distribution.png',dpi=300);plt.close(fig)
    print(stats.to_string(index=False)); print('Pooled:',summarise(pooled));print('Saved to',output)

if __name__=='__main__':
    main()
