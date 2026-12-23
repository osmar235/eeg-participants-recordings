"""Compare script 30 and fold-specific task fits after script 31 on both sets."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
base=root/'outputs'
new=root/'sandbox/foldscale'
out=new/'comparison'
out.mkdir(exist_ok=True)
fits=Path('30_ridge_predictions')
boot=Path('31_uncertainty')

def read(path):
    return pd.read_csv(path,sep='\t')

def save(frame,file):
    frame.to_csv(out/file,sep='\t',index=False,lineterminator='\n')

keys=['experiment','design','target','n','k']
a,b=[read(p/fits/'fits.tsv') for p in (base,new)]
assert len(a)==len(b)==6600
pd.testing.assert_frame_equal(a[keys+['row','resample','tasks']],b[keys+['row','resample','tasks']])
for tier in ('tier1','tier2'):
    fn=f'keys_{tier}.tsv'
    assert (base/fits/fn).read_bytes()==(new/fits/fn).read_bytes()
    equal=np.isclose(a.alpha,b.alpha,rtol=1e-10,atol=0)&(a.experiment==tier)
    rows=a.loc[equal,'row'].to_numpy()
    x,y=[np.load(p/fits/f'predictions_{tier}.npz')['P'] for p in (base,new)]
    assert np.isfinite(y).all()
    diff=np.abs(x[rows]-y[rows]).max()
    print(tier,len(rows),'same penalty, max prediction difference',diff)
    assert diff<1e-6

d=a[keys].copy()
d['changed']=~np.isclose(a.alpha,b.alpha,rtol=1e-10,atol=0)
d['original_collapse']=a.alpha>=1e6
d['fold_collapse']=b.alpha>=1e6
g=d.groupby(keys).agg(fits=('changed','size'),changed=('changed','sum'),original_collapse=('original_collapse','sum'),fold_collapse=('fold_collapse','sum')).reset_index()
assert len(g)==132 and g.fits.eq(50).all()
save(g,'penalties.tsv')
print(g.groupby(['experiment','target']).sum(numeric_only=True).to_string())

for f,kind,values in [('contrasts','contrast',['mean_gain','share_studies_better']),('people_equivalent','question',['metric_mean','people_equivalent_per_person','flag','censored_train_test_paired'])]:
    cols=keys+[kind]
    vals=values+['ci_low_train_test_paired','ci_high_train_test_paired']
    x,y=[read(p/boot/(f+'.tsv')).query("model=='ridge_spectra'")[cols+vals] for p in (base,new)]
    m=x.merge(y,on=cols,suffixes=('_orig','_fold'),validate='one_to_one')
    assert len(x)==len(y)==len(m)
    if kind=='contrast':
        for s in ('orig','fold'):
            lo,hi=[m[f'ci_{v}_train_test_paired_{s}'] for v in ('low','high')]
            assert np.isfinite(lo).all() and (hi>=lo).all()
            m['direction_'+s]=np.select([lo>0,hi<0],[1,-1],default=0)
        print(len(m),'contrasts')
        print(m.loc[m.direction_orig!=m.direction_fold,cols+['direction_orig','direction_fold']].to_string(index=False))
    save(m,f+'.tsv')

import sys
sys.path.insert(0,str(root/'src'))
from physioml.curves import x_for_y
from physioml.provenance import load_config
cfg=load_config()
rows=[]
for path,method in [(base,'original'),(new,'fold')]:
    data=read(path/fits/'metrics.tsv').merge(read(path/fits/'fits.tsv')[['experiment','row','train_minutes']],on=['experiment','row'],validate='one_to_one')
    data=data[data.experiment=='tier1']
    for target,levels in [('age',cfg['task_diversity']['mae_targets']),('sex',cfg['sex_target']['auc_targets'])]:
        for level in levels:
            for k,grp in data[data.target==target].groupby('k'):
                curve=grp.groupby('n')[['train_minutes','metric_a']].mean()
                mins,flag=x_for_y(level,curve.train_minutes,curve.metric_a,increasing=target=='sex')
                if flag!='interpolated': mins=np.nan
                if k==1: rest=mins
                rows.append([method,target,level,k,mins,flag,mins/rest])
time=pd.DataFrame(rows,columns=['scaling','target','level','k','minutes','flag','ratio'])
save(time,'minutes.tsv')
print(time[time.k>1].groupby(['scaling','target']).ratio.agg(['min','max','count']))

cost=read(base/'25_cost_model/break_even.tsv').query("model=='ridge_spectra' and question=='a' and alignment=='indicator' and k==5 and n in [100,200,400]")
pe=read(out/'people_equivalent.tsv').query("experiment=='tier1' and question=='a' and k==5 and n in [100,200,400]")
cost=cost.merge(pe,on=['target','n','k'],validate='one_to_one')
assert len(cost)==6
r=cost.people_equivalent_per_person_fold
cost['fold_cost']=np.where(r>1,np.maximum(0,(cost.minutes_per_person_k-r*cost.minutes_per_person_1)/(r-1)),np.inf)
cost=cost[['target','n','k','break_even_person_cost','fold_cost']]
print(cost)
save(cost,'cost.tsv')
