"""Reprice fold-scaled ridge with the paired PE intervals of script 31.

Hold observed mean acquisition times fixed, as in scripts 25 and 32.
A monotone transformation of the paired PE confidence set preserves its
coverage and the unbounded upper tail when the lower limit is at or below N.
Use raw thresholds to distinguish negative break-even from equality at zero.
"""
from pathlib import Path
import argparse
import importlib
import shutil
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from physioml.provenance import load_config, sha256_file, write_manifest


def read(path):
    return pd.read_csv(path, sep='\t', float_precision='round_trip')


def save(frame, path):
    frame.to_csv(path, sep='\t', index=False, lineterminator='\n')


def threshold(n, pe, mk, m1):
    if pe <= n:
        return np.inf
    r = pe/n
    c = (mk-r*m1)/(r-1)
    assert np.isclose(n*(c+mk), pe*(c+m1))
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold-root',default='sandbox/foldscale')
    parser.add_argument('--out-root',default='sandbox/r9')
    parser.add_argument('--original',default='outputs')
    args = parser.parse_args()
    original, fold, out = (ROOT / x for x in (args.original,args.fold_root,args.out_root))
    assert out.resolve() != original.resolve()
    out.mkdir(exist_ok=True,parents=True)
    cfg = load_config()
    cfg['cost_model']['person_cost_minutes'] = sorted(set(cfg['cost_model']['person_cost_minutes']) | {80})
    pefile = Path('31_uncertainty/people_equivalent.tsv')
    fitfile = Path('30_ridge_predictions/fits.tsv')
    models = read(original / pefile)
    ridge = read(fold / pefile)
    ridge = ridge[ridge.model=='ridge_spectra']
    key = ['experiment','target','design','question','n','k']
    assert set(map(tuple,ridge[key].values)) == set(map(tuple,models.loc[models.model=='ridge_spectra',key].values))
    assert not ridge.duplicated(key).any()
    pe = pd.concat([ridge,models[models.model!='ridge_spectra']],ignore_index=True)
    fits = read(fold / fitfile)
    mins = fits.assign(m=fits.train_minutes/fits.n).groupby(['experiment','target','design','n','k'])[['m','test_b_minutes_per_person']].mean()
    files = [original/pefile,fold/pefile]
    with tempfile.TemporaryDirectory(dir=out) as tmpdir:
        tmp = Path(tmpdir)
        for source,filename in [(original,'05_features_tasks_logpsd/recordings.tsv'),(original,'06_task_diversity_ridge/results.tsv'),
                                (original,'23_deep_task_diversity/results.tsv'),(fold,fitfile),(fold,'30_ridge_predictions/keys_tier1.tsv')]:
            (tmp/filename).parent.mkdir(exist_ok=True)
            shutil.copyfile(source/filename,tmp/filename)
            files.append(source/filename)
        (tmp/pefile).parent.mkdir()
        save(pe,tmp/pefile)
        for name in ['25_cost_model','32_deployment_cost']:
            mod = importlib.import_module(name)
            mod.load_config = lambda: cfg
            files.append(Path(mod.__file__))
            sys.argv = [mod.__file__,'--in-root',str(tmp),'--out-root',args.out_root]
            mod.main()
            if name=='25_cost_model':
                (tmp/name).mkdir()
                shutil.copyfile(out/name/'break_even.tsv',tmp/name/'break_even.tsv')
    be = read(out/'25_cost_model/break_even.tsv')
    dep = read(out/'32_deployment_cost/deployment.tsv')
    cr = read(out/'25_cost_model/cost_ratio.tsv')
    for row in dep[dep.model=='ridge_spectra'].drop_duplicates(['experiment','target','design','n','k']).itertuples():
        kpair = mins.loc[(row.experiment,row.target,row.design,row.n,row.k)]
        ref = mins.loc[(row.experiment,row.target,'random',row.n,1)]
        np.testing.assert_allclose(kpair,[row.minutes_per_training_person_k,row.minutes_per_assessed_person_k],rtol=1e-12)
        np.testing.assert_allclose(ref,[row.minutes_per_training_person_1,row.minutes_per_assessed_person_1],rtol=1e-12)
    # Script 25 labels the rerun with predictions "shallownet". Match that
    # rerun explicitly, not the earlier network fits of the same architecture.
    check = []
    for label,model in [('ridge_spectra','ridge_spectra'),('shallownet','shallownet_predictions')]:
        left = be[(be.question=='b') & (be.model==label)]
        right = dep[(dep.model==model)&(dep.experiment=='tier1')&(dep.design=='random')&(dep.person_cost_minutes==80)]
        j = left.merge(right,on=['target','n','k'],validate='one_to_one')
        assert len(j)==len(left)==len(right)
        x,y = j.break_even_person_cost,j.break_even_person_cost_at_t0
        np.testing.assert_allclose(x,y,equal_nan=True)
        ok = np.isfinite(x)
        check.append(dict(check=model+' at T=0 compared with script 25',n_compared=len(j),
                          n_finite=ok.sum(),max_abs_diff=(x[ok]-y[ok]).abs().max(),infinite_agree=True))
    save(pd.DataFrame(check),out/'32_deployment_cost/record_check.tsv')
    raw = []
    for r in be.itertuples():
        mk,m1 = r.minutes_per_person_k,r.minutes_per_person_1
        assert mk > m1
        if r.pe_flag!='interpolated':
            raw.append([np.nan]*3)
            continue
        if r.model=='ridge_spectra':
            assert np.isclose(mk, mins.loc[('tier1',r.target,'random',r.n,r.k),'m'])
            assert np.isclose(m1, mins.loc[('tier1',r.target,'random',r.n,1),'m'])
        vals = [threshold(r.n,x,mk,m1) for x in [r.people_equivalent,r.pe_ci_high,r.pe_ci_low]]
        np.testing.assert_allclose(np.maximum(vals,0),[r.break_even_person_cost,r.break_even_ci_low,r.break_even_ci_high])
        raw.append(vals)
    be[['raw_threshold','raw_ci_low','raw_ci_high']] = raw
    be['pe_per_person'] = be.people_equivalent/be.n
    be['ratio_low'] = be.pe_ci_low/be.n
    be['ratio_high'] = be.pe_ci_high/be.n
    save(be,out/'25_cost_model/break_even.tsv')
    cr = cr.merge(be[['model','target','question','n','k','pe_ci_censored']],on=['model','target','question','n','k'],validate='many_to_one')
    save(cr,out/'25_cost_model/cost_ratio.tsv')
    price = cr[(cr.model=='ridge_spectra')&(cr.k==5)&(cr.question=='a')&(cr.person_cost_minutes==80)]
    history = read(original/'25_cost_model/break_even.tsv')
    for label,frame in [('original',history),('fold',be)]:
        d = frame[(frame.model=='ridge_spectra')&(frame.k==5)&(frame.question=='a')].copy()
        for tag,col in [('ratio80','people_equivalent'),('low80','pe_ci_high'),('high80','pe_ci_low')]:
            d[tag] = d.n*(80+d.minutes_per_person_k)/(d[col]*(80+d.minutes_per_person_1))
        if label=='fold':
            assert np.allclose(d.ratio80,price.cost_ratio)
        save(d,out/'25_cost_model'/f'c80_{label}.tsv')
        print(label,d[d.n.isin([100,200,400])][['target','n','break_even_person_cost','break_even_ci_low','break_even_ci_high','ratio80','low80','high80']].to_string(index=False))
    files.append(original/'25_cost_model/break_even.tsv')
    for name in ['25_cost_model','32_deployment_cost']:
        write_manifest(out/name,__file__,args.out_root,inputs={str(p.relative_to(ROOT)):sha256_file(p) for p in files},
                       extra={'person_cost_minutes':cfg['cost_model']['person_cost_minutes'],'minutes':'fixed sample means','pe_interval':'paired training and test for ridge and shallownet_predictions'})

if __name__=='__main__':
    main()

