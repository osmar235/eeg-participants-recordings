from pathlib import Path
import shutil,subprocess,sys
base=Path('sandbox/r9_supp_inputs')
for prefix,files in [('03',['participants_features.tsv']),('04',['test_set.tsv']),('05',['task_pool.tsv','recordings.tsv','exclusions.tsv']),('27',['recordings.tsv','exclusions.tsv']),('30',['fits.tsv','keys_tier1.tsv','keys_tier2.tsv','predictions_tier1.npz','predictions_tier2.npz'])]:
 source=next(Path('sandbox/foldscale' if prefix=='30' else 'outputs').glob(prefix+'_*'))
 dest=base/source.name
 dest.mkdir(exist_ok=True,parents=True)
 for f in files:shutil.copyfile(source/f,dest/f)
subprocess.run([sys.executable,'scripts/33_complete_case.py','--in-root',str(base),'--out-root','sandbox/r9'],check=True)
import pandas as pd
a=pd.read_csv('sandbox/r9/33_complete_case/accuracy.tsv',sep='\t')
print(a.groupby(['tier','target']).mean_diff.agg(['min','max']))
print(a[a.n==400].to_string(index=False))
