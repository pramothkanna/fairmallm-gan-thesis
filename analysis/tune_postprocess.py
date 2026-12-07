# -*- coding: utf-8 -*-
"""
tune_postprocess.py -- chooses the settings of the post-generation stage WITHOUT validation or test students.
For every setting of the grid the released set (n students) is built from the pool, a GRU is trained on it
(3 seeds, with and without module input) and scored on the REAL TRAINING students. Rule:
   among settings whose AUC (mean of seq and +mod) is at most 0.005 below the calibration-only set,
   take the one with the smallest mean |SPD within| + |EOD within| (seq and +mod).
Writes tune.csv and tune.json (chosen setting). CPU, about 10-20 min.
--n_real k tunes (and scores the GRUs) on the stratified pool of k real training students only (v7).
python tune_postprocess.py --data_dir <oulad_processed> --pool run1=<dir> run2=<dir> ... --n 2000 --out <dir>
"""
import argparse, itertools, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import eval_core as E
import postprocess as P
from common import load_real, get_split, module_index, module_onehot, save_json
from real_pool import scarce_pool, POOL_SEED


def gru_on_train(d, tr, sc, Xa, Ma, ya, Ga, seeds=(0, 1, 2)):
    mod = d["static"]["code_module"].values
    out = {}
    Ztr = sc(d["X"][tr], d["mask"][tr])
    for um in (False, True):
        rs = []
        for sd in seeds:
            a, b = E.split_val(len(ya), ya, sd)
            mdl = E.train_gru(sc(Xa[a], Ma[a]), Ma[a], ya[a], sc(Xa[b], Ma[b]), Ma[b], ya[b], sd,
                              Str=module_onehot(Ga[a]) if um else None, Sva=module_onehot(Ga[b]) if um else None)
            p = E.predict_proba(mdl, Ztr, d["mask"][tr], module_onehot(d["G"][tr]) if um else None)
            rs.append(E.metrics(d["y"][tr], p, d["S"][tr], mod[tr], mdl.threshold))
        k = "mod" if um else "seq"
        for m in ("auc", "SPD_within", "EOD_within", "SPD"):
            out[f"{m}_{k}"] = float(np.mean([r[m] for r in rs]))
    out["auc"] = (out["auc_seq"] + out["auc_mod"]) / 2
    out["gap"] = np.mean([abs(out["SPD_within_seq"]), abs(out["EOD_within_seq"]),
                          abs(out["SPD_within_mod"]), abs(out["EOD_within_mod"])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--out", required=True)
    ap.add_argument("--n_real", type=int, default=0, help="v7: tune on this stratified real pool only (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load_real(a.data_dir); tr, _, _ = get_split(d, "active", 42)
    if a.n_real:
        tr = scarce_pool(d, tr, a.n_real, POOL_SEED)
        print(f"[tune] v7 data-scarce: {len(tr)} real training students")
    d["G"] = module_index(d["static"]["code_module"].values)
    sc = E.Scaler().fit(d["X"][tr], d["mask"][tr])
    X, M, S, y, G, src, names = P.load_pool(dict(s.split("=", 1) for s in a.pool))
    grid = [dict(calib=True, realism=False, fair=False, fair_keep=1.0, spd_weight=0.0, lam=1e-2)]
    grid += [dict(calib=True, realism=True, fair=False, beta=1.0, fair_keep=1.0, spd_weight=0.0, lam=1e-2)]
    for fk, sw, lam in itertools.product((0.7, 0.55, 0.4), (1.0, 3.0), (1e-2, 1e-1)):
        if a.n / fk <= len(y):
            grid.append(dict(calib=True, realism=False, fair=True, fair_keep=fk, spd_weight=sw, lam=lam))
    rows = []
    t0 = time.time()
    for i, g in enumerate(grid):
        idx, Xc, info = P.postprocess(d, tr, X, M, S, y, G, a.n, log=lambda *x: None, **g)
        r = gru_on_train(d, tr, sc, Xc[idx], M[idx], y[idx], G[idx])
        rows.append(dict(**g, n_sel=len(idx), **r))
        print(f"[{i + 1}/{len(grid)}] {g} -> AUC {r['auc']:.3f} gap {r['gap']:.3f} "
              f"(SPDw {r['SPD_within_seq']:+.3f}/{r['SPD_within_mod']:+.3f} EODw {r['EOD_within_seq']:+.3f}/{r['EOD_within_mod']:+.3f}) "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "tune_postprocess.csv"), index=False)
    base = df.iloc[0]["auc"]
    ok = df[df["auc"] >= base - 0.005]
    best = ok.sort_values("gap").iloc[0].to_dict()
    save_json(dict(n_real=int(len(tr)), rule="min mean |SPD within|,|EOD within| (seq, +mod) s.t. AUC >= calib-only AUC - 0.005 "
                        "(GRU trained on the candidate set, scored on real training students)",
                   calib_only_auc=float(base), chosen=best), os.path.join(a.out, "tune_postprocess.json"))
    print("chosen:", best)


if __name__ == "__main__":
    main()
