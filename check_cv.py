"""Post hoc paired diagnostic, run from project root with the study environment."""
import os, sys, importlib, csv
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='4'
sys.path.insert(0,'scripts')
s=importlib.import_module('06_task_diversity_ridge')
import numpy as np, pandas as pd
from physioml.ridge import grouped_folds, _predict_all, fit_predict
for p in Path('data/checksums').glob('*sha256.tsv'):
    rows=list(csv.DictReader(p.open(encoding='utf-8-sig'),delimiter='\t'))
    print(p,len(rows),sum((Path('data/raw/hbn_l100')/r['file']).stat().st_size==int(r['bytes']) for r in rows))
cfg=s.load_config()
cfg['task_diversity'].update(n_grid=[100,200,400],k_grid=[1,5],n_resamples=10,alignments=['indicator'])
s.load_config=lambda:cfg
def nested(x,y,g,z,a,f,rng):
    err=np.zeros(len(a))
    for t,v in grouped_folds(g,f,rng):
        mu=x[t].mean(0)
        sd=x[t].std(0)
        sd[sd==0]=1
        u=(x[t]-mu)/sd
        pred=_predict_all(u@u.T,((x[v]-mu)/sd)@u.T,y[t],a)
        err+=((pred-y[v,None])**2).sum(0)
    i=err.argmin()
    sd=x.std(0)
    sd[sd==0]=1
    u=(x-x.mean(0))/sd
    return _predict_all(u@u.T,((z-x.mean(0))/sd)@u.T,y,a[[i]])[:,0],a[i],err/len(y)
def run(name,fn):
    s.fit_predict=fn
    sys.argv=[s.__file__,'--out-root','sandbox/'+name]
    s.main()
    return pd.read_csv(next(Path('sandbox/'+name).glob('06*/results.tsv')),sep='\t')
keys=['n','k','resample','alignment']
orig=pd.read_csv(next(Path('outputs').glob('06*/results.tsv')),sep='\t')
base=run('cv_original',fit_predict)
d=base.merge(orig,on=keys,validate='1:1')
assert len(d)==60
print('max original error',abs(d.mae_x-d.mae_y).max())
b=run('cv_nested',nested)
d=base.merge(b,on=keys,validate='1:1')
d['delta']=d.mae_y-d.mae_x
d['changed']=d.alpha_x!=d.alpha_y
print(d.groupby(['n','k'])[['delta','changed']].mean(),d.changed.sum(),abs(d.delta).max())
d.to_csv('sandbox/cv_pairs.csv',index=False)
