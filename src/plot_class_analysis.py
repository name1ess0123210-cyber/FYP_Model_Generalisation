"""Run with Python 3.10+ and numpy, pandas, matplotlib. Optional argument: path to results/."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
base=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else base.parent/"results"
out=root/"class_analysis"
if not root.is_dir(): raise FileNotFoundError(root)
out.mkdir(exist_ok=True)
names='Airplane Automobile Bird Cat Deer Dog Frog Horse Ship Truck'.split()
ks='B0 D1 D2 W1 W2 M1 M2'.split()
v={};mats={};rows=[];summary=[];raw=[];pooled=[]
for k in ks:
 arr=[]
 for s in (42,43,44):
  run=f'{k}_seed{s}'
  files=list(root.rglob(run+'/evaluation/metrics.json'))
  if len(files)!=1: raise ValueError(f'Expected one metrics.json for {run}, got {files}')
  d=json.loads(files[0].read_text(encoding='utf-8-sig'))
  assert d['run']==run and d['config']['seed']==s and d['config']['experiment']==k
  t=d['splits']['test'];a=np.array(t['confusion_matrix'])
  assert a.shape==(10,10) and (a>=0).all() and (a.sum(1)==1000).all()
  assert np.allclose(a.diagonal()/10,t['per_class_accuracy_pct']) and np.isclose(a.trace()/100,t['accuracy_pct'])
  arr.append(a)
  rows.append([k,s,a.trace()/100,*a.diagonal()/10])
  raw.extend([[k,s,n,*r] for n,r in zip(names,a)])
 v[k]=np.diagonal(arr,axis1=1,axis2=2)/10
 mats[k]=np.sum(arr,0)
 pooled.extend([[k,n,*r] for n,r in zip(names,mats[k])])
 summary.extend([[k,n,b.mean(),b.std(ddof=1)] for n,b in zip(names,v[k].T)])
 print(k,mats[k].trace()/300,mats[k][3,5],mats[k][5,3])
for file,data,cols in [('accuracy_by_seed',rows,['id','seed','overall_pct',*names]),('accuracy_summary',summary,['id','class','mean_pct','sample_sd_pp']),('matrix_by_seed',raw,['id','seed','true_class',*names]),('matrix_pooled',pooled,['id','true_class',*names])]:
 pd.DataFrame(data,columns=cols).to_csv(out/(file+'.csv'),index=False,float_format='%.6f')
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
with (out/'per_class_table.tex').open('w',encoding='utf8') as f:
 for group in [ks[:4],ks[4:]]:
  print(r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'c'*len(group)+r'@{}}\toprule',file=f)
  print('Class & '+' & '.join(group)+r' \\ \midrule',file=f)
  for j,name in enumerate(names):
   a=[v[k][:,j] for k in group]
   print(name+' & '+' & '.join(f'${b.mean():.2f} \\pm {b.std(ddof=1):.2f}$' for b in a)+r' \\',file=f)
  print(r'\bottomrule\end{tabular*}\par\medskip',file=f)
fig,axes=plt.subplots(4,2,figsize=(10,14))
fig.subplots_adjust(left=.055,right=.985,top=.97,bottom=.025,hspace=.35,wspace=.18)
norm=Normalize(0,max(m[~np.eye(10,dtype=bool)].max() for m in mats.values()))
for ax,(k,m),title in zip(axes.flat,mats.items(),['Baseline','Dropout 0.2','Dropout 0.5','Weight decay 0.0001','Weight decay 0.0005','MixUp 0.2','MixUp 1.0']):
 colors=plt.cm.Oranges(norm(m));colors[np.eye(10,dtype=bool)]=[.78,.91,.92,1]
 ax.imshow(colors,aspect='auto')
 for (i,j),n in np.ndenumerate(m):
  ax.text(j,i,str(n),ha='center',va='center',fontsize=10,color='white' if i!=j and norm(n)>.61 else '#132c46' if n else '#999999')
 ax.set_xticks(range(10));ax.set_yticks(range(10));ax.tick_params(length=0,pad=4,labelsize=11)
 ax.set_title(k+'   '+title,fontsize=13,weight='bold')
ax=axes.flat[-1];ax.axis('off')
ax.text(.04,.9,'Rows: true class     Columns: predicted class',transform=ax.transAxes,fontsize=12,weight='bold')
for j,name in enumerate(names):
 ax.text(.05+.48*(j//5),.76-.105*(j%5),str(j)+'   '+name,transform=ax.transAxes,fontsize=12)
ax.text(.05,.2,'Blue diagonal: correct predictions',transform=ax.transAxes,fontsize=11)
cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='Oranges'),cax=ax.inset_axes([.05,.09,.86,.055]),orientation='horizontal')
cb.set_label('Incorrect predictions (count)',fontsize=11)
for ext in ['pdf','png']:fig.savefig(out/('confusion_matrices.'+ext),dpi=300,bbox_inches='tight')
print('Saved to',out.resolve())
