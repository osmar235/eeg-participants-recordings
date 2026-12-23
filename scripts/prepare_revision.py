import json,shutil
import pandas as pd
from pathlib import Path
out=Path('sandbox/r9')
orig=Path('outputs')
fold=Path('sandbox/foldscale')
for key in json.loads((orig/'26_manuscript_figures/run_manifest.json').read_text())['inputs']:
 f=key.removesuffix('_sha256')
 if f[:2] in ['25','32']:continue
 (out/f).parent.mkdir(parents=True,exist_ok=True)
 if f.startswith('31'):
  a,b=[pd.read_csv(x/f,sep='\t') for x in [orig,fold]]
  assert (b.model=='ridge_spectra').all()
  combined=pd.concat([b,a[a.model!='ridge_spectra']])
  assert len(combined)==len(a)
  combined.to_csv(out/f,sep='\t',index=False)
 elif 'minutes_to_target' in f and f[:2] in ['08','12']:
  a=pd.read_csv(fold/'comparison/minutes.tsv',sep='\t')
  t,col=('age','target_mae') if f.startswith('08') else ('sex','target_auc')
  a[(a.scaling=='fold')&(a.target==t)].assign(alignment='indicator').rename(columns={'level':col,'ratio':'ratio_to_rest_only'}).to_csv(out/f,sep='\t',index=False)
 else:shutil.copyfile(orig/f,out/f)
