from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402
from physioml.ridge import fit_predict  # noqa: E402


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def load_npz(manifest_dir: Path, name: str):
    m = json.loads((manifest_dir / "run_manifest.json").read_text(encoding="utf-8"))
    f = REPO_ROOT / m["feature_file_repo"] if "feature_file_repo" in m else data_root() / m["feature_file"]
    if sha256_file(f) != m["feature_file_sha256"]:
        raise RuntimeError(f"Feature file does not match the hash recorded by script {name}; rerun it.")
    with np.load(f) as z:
        return z["X"], m


def build_matrix(blocks, tasks):
    """Spectral features of every recording plus a task indicator (D034), float64 as in the scripts
    of record, filled in place to keep memory low. blocks: list of (float32 X, recordings table)."""
    n_rows, n_feat = sum(len(b[0]) for b in blocks), blocks[0][0].shape[1]
    X = np.zeros((n_rows, n_feat + len(tasks)))
    recs, off = [], 0
    for Xb, rb in blocks:
        X[off:off + len(Xb), :n_feat] = Xb
        recs.append(rb.assign(row=rb["row"] + off))
        off += len(Xb)
    rec = pd.concat(recs, ignore_index=True)
    rec = rec[rec["task"].isin(tasks)]
    for t_i, t in enumerate(tasks):
        X[rec.loc[rec["task"] == t, "row"].to_numpy(), n_feat + t_i] = 1.0
    return X, rec


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


"""Fold-specific scaling for all script 30 fits. Use the DL environment from project root."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='3'
import torch,time, concurrent.futures as cf
from physioml.ridge import grouped_folds
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'

def fit_pair(item):
    s,idx,grp,Y,seeds,cache=item
    if cache.exists():
        with np.load(cache) as z:
            return z['pred'],z['alpha']
    x=features[idx]
    a=torch.as_tensor(alphas)
    y=torch.as_tensor(Y)
    best=[]
    for cols in ([[0,1]] if len(seeds)==1 else [[0],[1]]):
        err=torch.zeros((len(cols),len(a)),dtype=torch.float64)
        for t,v in grouped_folds(grp,folds,seeds[cols[0]]):
            xt=x[t]
            sd,mu=torch.std_mean(xt,dim=0,correction=0)
            sd[sd==0]=1
            u=(xt-mu)/sd
            w=(x[v]-mu)/sd
            G=(u@u.T).cpu()
            C=(w@u.T).cpu()
            lam,Q=torch.linalg.eigh(G)
            yt=y[t][:,cols]
            mean=yt.mean(0)
            coef=(Q.T@(yt-mean))[:,:,None]/(lam.clamp_min(0)[:,None,None]+a)
            pred=((C@Q)@coef.flatten(1)).reshape(len(v),len(cols),-1)+mean[:,None]
            err+=((pred-y[v][:,cols,None])**2).sum(0)
        best.extend(a[err.argmin(1)].tolist())
    sd,mu=torch.std_mean(x,dim=0,correction=0)
    sd[sd==0]=1
    u=(x-mu)/sd
    G=(u@u.T).cpu()
    co=[]
    for j,b in enumerate(best):
        g=G.clone()
        g.diagonal().add_(b)
        co.append(torch.cholesky_solve((y[:,j]-y[:,j].mean())[:,None],torch.linalg.cholesky(g)))
    pred=(((test-mu)/sd)@(u.T@torch.cat(co,1).to(device))).cpu().numpy()+Y.mean(0)
    tmp=cache.with_suffix('.tmp.npz')
    np.savez(tmp,pred=pred,alpha=best)
    tmp.replace(cache)
    return pred,best


def main() -> None:
    global features,test,alphas,folds
    start=time.time()

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="sandbox/foldscale")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--experiments", nargs="+", default=["tier1", "tier2"], choices=["tier1", "tier2"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-max-n", type=int, default=50, help="sandbox only, with --smoke")
    ap.add_argument("--smoke-resamples", type=int, default=2, help="sandbox only, with --smoke")
    args = ap.parse_args()
    if Path(args.out_root).parts[0] == "outputs":
        raise RuntimeError("--smoke writes to sandbox only.")

    cfg = load_config()
    td, t2, p1, st = cfg["task_diversity"], cfg["tier2"], cfg["paper1"], cfg["sex_target"]
    seed = int(cfg["seed"])
    out = REPO_ROOT / "sandbox" / "foldscale" / "30_ridge_predictions"
    assert args.out_root=="sandbox/foldscale" and out.resolve().is_relative_to((REPO_ROOT/"sandbox").resolve())
    out.mkdir(parents=True,exist_ok=True)
    db=out/'cache'
    db.mkdir(exist_ok=True)
    print(device)
    root = REPO_ROOT / args.in_root
    in05, in27 = root / "05_features_tasks_logpsd", root / "27_features_active_tasks"
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    folds = int(td["inner_folds"])
    if cfg["figures"]["alignment"] != "indicator" or t2["alignment"] != "indicator":
        raise RuntimeError("Script 30 implements the indicator alignment only (D066).")

    X05, m05 = load_npz(in05, "05")
    r05 = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    is_test = tab["in_test_set"].astype(str) == "True"
    y_all = {"age": tab["age"].astype(float),
             "sex": (tab["sex"].astype(str) == st["positive_class"]).astype(float)}
    inputs = {"feature_file05_sha256": m05["feature_file_sha256"],
              "recordings05_sha256": sha256_file(in05 / "recordings.tsv"),
              "task_pool05_sha256": sha256_file(in05 / "task_pool.tsv")}

    fits, metrics, checks = [], [], []
    for exp in args.experiments:
        if exp == "tier1":
            tasks = list(td["tiers"]["tier1"])
            X, rec = build_matrix([(X05, r05)], tasks)
            subsets = pd.read_csv(root / "06_task_diversity_ridge" / "subsets.tsv", sep="\t",
                                  dtype={"participant_ids": str}).assign(design="random")
            fold_key = {"age": lambda s: rng_for(seed, 6, s.n, s.resample, s.k, 1),
                        "sex": lambda s: rng_for(seed, 11, s.n, s.resample, s.k, 1)}
            inputs["subsets06_sha256"] = sha256_file(root / "06_task_diversity_ridge" / "subsets.tsv")
        else:
            tasks = list(t2["tasks"])
            X27, m27 = load_npz(in27, "27")
            r27 = pd.read_csv(in27 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
            X, rec = build_matrix([(X05, r05), (X27, r27)], tasks)
            del X27
            subsets = pd.read_csv(root / "28_task_diversity_tier2" / "subsets.tsv", sep="\t",
                                  dtype={"participant_ids": str})
            fold_key = {"age": lambda s: rng_for(seed, 28, s.n, s.resample, 1),
                        "sex": lambda s: rng_for(seed, 28, s.n, s.resample, 1)}
            inputs.update({"feature_file27_sha256": m27["feature_file_sha256"],
                           "recordings27_sha256": sha256_file(in27 / "recordings.tsv"),
                           "subsets28_sha256": sha256_file(root / "28_task_diversity_tier2" / "subsets.tsv")})
        if args.smoke:
            subsets = subsets[(subsets["n"] <= args.smoke_max_n) & (subsets["resample"] < args.smoke_resamples)]
        row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
        min_of = {(r.participant_id, r.task): r.seconds / 60 for r in rec.itertuples()}
        has_all = pd.Series({i: all((i, t) in row_of for t in tasks) for i in tab.index})
        test_a = sorted(i for i in tab.index[is_test] if (i, "RestingState") in row_of)
        test_b = sorted(tab.index[is_test & has_all])
        te_keys = [("a", i, "RestingState") for i in test_a] + [("b", i, t) for i in test_b for t in tasks]
        keys = pd.DataFrame(te_keys, columns=["set", "participant_id", "task"])
        keys["age"] = y_all["age"].loc[keys["participant_id"]].to_numpy()
        keys["sex01"] = y_all["sex"].loc[keys["participant_id"]].to_numpy()
        keys["release"] = tab["release"].loc[keys["participant_id"]].to_numpy()
        keys.insert(0, "col", np.arange(len(keys)))
        keys.to_csv(out / f"keys_{exp}.tsv", sep="\t", index=False, lineterminator="\n")
        Xte = X[[row_of[(i, t)] for _, i, t in te_keys]]
        col_a = np.arange(len(test_a))
        col_b = {t: len(test_a) + np.arange(len(test_b)) * len(tasks) + j for j, t in enumerate(tasks)}
        print(f"{exp}: {len(subsets)} training sets, test (a) {len(test_a)}, test (b) {len(test_b)}, "
              f"matrix {X.shape}")

        features=torch.as_tensor(X,device=device)
        test=torch.as_tensor(Xte,device=device)
        def items():
            for s in subsets.itertuples():
                people,use=s.participant_ids.split(";"),s.tasks.split(";")
                grp=np.repeat(people,len(use))
                idx=[row_of[i,t] for i in people for t in use]
                Y=np.stack([y_all[j].loc[grp].to_numpy() for j in ("age","sex")],axis=1)
                seeds=[fold_key["age"](s)]
                if exp=="tier1": seeds.append(fold_key["sex"](s))
                yield s,idx,grp,Y,seeds,db/f"{exp}_{s.design}_{s.n}_{s.resample}_{s.k}.npz"
        pool=cf.ThreadPoolExecutor(max_workers=3)
        results=pool.map(fit_pair,items())
        P = np.full((2 * len(subsets), len(te_keys)), np.nan)
        row = 0
        for s_i, s in enumerate(subsets.itertuples()):
            people, use = s.participant_ids.split(";"), s.tasks.split(";")
            tr = [(i, t) for i in people for t in use]
            idx = [row_of[kk] for kk in tr]
            grp = np.array([i for i, _ in tr])
            minutes = float(sum(min_of[kk] for kk in tr))
            test_min = float(np.mean([sum(min_of[(i, t)] for t in use) for i in test_b]))
            pair,aa=next(results)
            for j,target in enumerate(("age", "sex")):
                yt = y_all[target]
                pred,alpha=pair[:,j],aa[j]
                P[row] = pred
                ya, yb = yt.loc[test_a].to_numpy(), yt.loc[test_b].to_numpy()
                pa = pred[col_a]
                Pb = np.stack([pred[col_b[t]] for t in use], axis=1)
                rest_b, avg_b = pred[col_b["RestingState"]], Pb.mean(axis=1)
                fits.append({"experiment": exp, "row": row, "design": s.design, "target": target, "n": s.n,
                             "resample": s.resample, "k": s.k, "tasks": s.tasks, "n_rows": len(idx),
                             "train_minutes": minutes, "test_b_minutes_per_person": test_min, "alpha": alpha,
                             "alpha_at_lower_edge": bool(alpha <= alphas[0]),
                             "alpha_at_upper_edge": bool(alpha >= alphas[-1])})
                mrow = {"experiment": exp, "row": row, "design": s.design, "target": target, "n": s.n,
                        "resample": s.resample, "k": s.k, "alpha": alpha}
                if target == "age":
                    mrow.update(metric_a=mae(ya, pa), r2_a=r2(ya, pa), metric_b_rest_only=mae(yb, rest_b),
                                metric_b_averaged=mae(yb, avg_b))
                else:
                    mrow.update(metric_a=auc(ya, pa), metric_b_rest_only=auc(yb, rest_b), metric_b_averaged=auc(yb, avg_b))
                metrics.append(mrow)
                row += 1
            if s_i % 20 == 0:
                print(f"  {s_i + 1} of {len(subsets)} training sets {time.time()-start:.1f}s",flush=True)
        np.savez_compressed(out / f"predictions_{exp}.npz", P=P)
        pool.shutdown()
        del X, Xte, P, features, test

    fits, metrics = pd.DataFrame(fits), pd.DataFrame(metrics)
    fits.to_csv(out / "fits.tsv", sep="\t", index=False, lineterminator="\n")
    metrics.to_csv(out / "metrics.tsv", sep="\t", index=False, lineterminator="\n")

    write_manifest(out,__file__,args.out_root,inputs=inputs,extra={"device":device,"folds":folds})
if __name__=="__main__":
    main()
