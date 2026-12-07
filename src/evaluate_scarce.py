# -*- coding: utf-8 -*-
"""
evaluate_scarce.py -- evaluation of the data-scarce setting (v7)
================================================================
Question: from a SMALL pool of real students (500 or 1,000), does the method (LLM generator + calibration +
fairness-guided selection) produce data that train a better and fairer early-warning model than the pool itself,
than CTGAN trained on the same pool, and than the raw LLM output?
Same protocol as evaluate.py (GRU, 5 seeds, the same 3,847 real test students, +/- module, paired bootstrap).
Conditions per pool size k:
  * REAL pool n=k         : the k real students themselves
  * TSTR <set>            : synthetic sets made from the pool
  * AUG pool n=k + <set>  : the pool plus the synthetic set
  * references            : all real training students (18,166) and 2,000 random real students
Privacy against the pool: DCR of synthetic students to the pool vs DCR of new real students to the pool.
Usage (the exact call: analysis/run_final_eval.py):
  python evaluate_scarce.py --data_dir <oulad_processed> --out_dir <dir> --pools 500 1000 --synth name=<dir>:<k> ...
"""
import argparse, os, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import eval_core as E
import evaluate as V6
from common import load_real, get_split, module_index, module_onehot, spd, save_json, flat_log
from real_pool import scarce_pool, pool_summary, POOL_SEED


def pool_privacy(d, pool, va, Xs, Ms):
    nn = NearestNeighbors(n_neighbors=1).fit(flat_log(d["X"][pool], d["mask"][pool]))
    Fs = flat_log(Xs, Ms)
    ds, js = nn.kneighbors(Fs)
    ds, js = ds[:, 0], js[:, 0]
    Fv = flat_log(d["X"][va], d["mask"][va])
    dv = nn.kneighbors(Fv)[0][:, 0]
    rich_v = (Fv > 0).sum(1) >= 5
    thr = float(np.quantile(dv[rich_v], 0.01))
    nz = Fs.sum(1) > 0
    share_top = np.bincount(js, minlength=len(pool)).max() / len(js)
    return dict(DCR_pool_synth_median=float(np.median(ds)), DCR_pool_heldout_median=float(np.median(dv)),
                DCR_pool_ratio=float(np.median(ds) / np.median(dv)),
                share_closer_than_1pct_heldout=float((ds[nz] < thr).mean()),
                exact_copies_of_pool=int(((ds < 1e-6) & nz).sum()),
                max_share_one_pool_student=float(share_top),
                pool_students_used_as_nearest=int(len(np.unique(js))))


def run(data_dir, out_dir, synth, pools=(500, 1000), seeds=(0, 1, 2, 3, 4), augment=(), boot_pairs=(),
        quality=True, B=1000, references=True, dev=False):
    """synth: {name: (dir, pool size)}. dev=True: score on the VALIDATION students instead of the test
    students (for code checks and development; the test set is used once, for the final v7 evaluation)."""
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "eval_log.txt"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    t0 = time.time()
    d = load_real(data_dir); tr, va, te = get_split(d, "active", 42)
    va_trtr = va
    if dev:                                 # validation students play the role of the test students
        te = va
        va_trtr = train_test_split(tr, test_size=0.15, random_state=0, stratify=d["y"][tr] * 2 + d["S"][tr])[1]
    X, M, y, S = d["X"], d["mask"], d["y"], d["S"]
    mod = d["static"]["code_module"].values
    d["G"] = G = module_index(mod)
    sc = E.Scaler().fit(X[tr], M[tr])       # fixed input scaling (same as v6.1, applies to every condition)
    test = (sc(X[te], M[te]), M[te], y[te], S[te], mod[te], G[te])
    P = {k: scarce_pool(d, tr, k, POOL_SEED) for k in pools}
    log(f"[eval scarce] train={len(tr)} val={len(va)} scored on={'VALIDATION (dev)' if dev else 'TEST'} ({len(te)}) device={E.DEV}")
    for k, p in P.items():
        log(f"[eval scarce] real pool n={k}: {pool_summary(d, p, tr)}")
    synths = {k: (V6.load_synth(p), n) for k, (p, n) in synth.items()}
    for k, (v, n) in synths.items():
        log(f"[eval scarce] {k}: {len(v[0])} students from the pool n={n} (module: {'yes' if v[4] is not None else 'no'})")
    res, rows, preds = {}, [], {}
    variants = [("", False), (" +mod", True)]

    def add(cond, n, s, Pp, T):
        res[cond] = s; preds[cond] = (Pp, T)
        rows.append(dict(condition=cond, n_train=n, **{k: v for k, v in s.items() if k != "SPD_by_module"}))

    if references:
        for suf, um in variants:
            Ote = module_onehot(G[te]) if um else None
            runs, Pp, T = [], [], []
            for sd in seeds:
                trr = np.setdiff1d(tr, va_trtr) if dev else tr
                mdl = E.train_gru(sc(X[trr], M[trr]), M[trr], y[trr], sc(X[va_trtr], M[va_trtr]), M[va_trtr], y[va_trtr], sd,
                                  Str=module_onehot(G[trr]) if um else None, Sva=module_onehot(G[va_trtr]) if um else None)
                p = E.predict_proba(mdl, test[0], test[1], Ote)
                runs.append(V6.metrics6(y[te], p, S[te], mod[te], G[te], mdl.threshold)); Pp.append(p); T.append(mdl.threshold)
            s = E.summarise(runs); add("TRTR (all real)" + suf, len(tr), s, np.array(Pp), np.array(T))
            log(f"  {'TRTR (all real)' + suf:38s} auc={s['auc']:.3f} SPD within {s['SPD_within']:+.3f} "
                f"EOD within {s['EOD_within']:+.3f} ABROCA {s['ABROCA_within']:.3f}")

        def real_n(sd, n=2000):
            ix = train_test_split(tr, train_size=n, random_state=1000 + sd, stratify=y[tr] * 2 + S[tr])[0]
            return X[ix], M[ix], y[ix], G[ix]
        for suf, um in variants:
            nm = "TRTR-n (real n=2000)" + suf
            add(nm, 2000, *V6.run_condition6(nm, None, None, None, sc, test, seeds, log, real_n, use_mod=um))

    for k, p in P.items():                         # the real pool itself (seeds change the GRU only)
        for suf, um in variants:
            nm = f"REAL pool n={k}" + suf
            add(nm, k, *V6.run_condition6(nm, X[p], M[p], y[p], sc, test, seeds, log, G=G[p], use_mod=um))

    for name, ((Xs, Ms, Ss, ys, Gs), k) in synths.items():
        for suf, um in variants:
            if um and Gs is None:
                continue
            nm = f"TSTR {name}" + suf
            add(nm, len(Xs), *V6.run_condition6(nm, Xs, Ms, ys, sc, test, seeds, log, G=Gs, use_mod=um))
            if name in augment:
                p = P[k]
                Xa, Ma, ya = np.concatenate([X[p], Xs]), np.concatenate([M[p], Ms]), np.concatenate([y[p], ys])
                Ga = np.concatenate([G[p], Gs])
                nm = f"AUG pool n={k} + {name}" + suf
                add(nm, len(ya), *V6.run_condition6(nm, Xa, Ma, ya, sc, test, seeds, log, G=Ga, use_mod=um))

    uf = pd.DataFrame(rows); uf.to_csv(os.path.join(out_dir, "utility_fairness.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "test_predictions.npz"),
                        **{k.replace(" ", "_"): v[0] for k, v in preds.items()},
                        **{"thr__" + k.replace(" ", "_"): v[1] for k, v in preds.items()})
    boot = {}
    for a, b in boot_pairs:
        for suf, um in variants:
            ka, kb = a + suf, b + suf
            if ka in preds and kb in preds:
                r = boot[f"{ka} vs {kb}"] = V6.bootstrap_diff(*preds[ka], *preds[kb], y[te], S[te], mod[te], G[te], B=B)
                log(f"  [bootstrap] {ka} - {kb}: AUC {r['auc']['diff']:+.3f} [{r['auc']['lo']:+.3f},{r['auc']['hi']:+.3f}]"
                    f"  |SPD within| {r['absSPD_within']['diff']:+.3f} [{r['absSPD_within']['lo']:+.3f},{r['absSPD_within']['hi']:+.3f}]"
                    f"  |EOD within| {r['absEOD_within']['diff']:+.3f} [{r['absEOD_within']['lo']:+.3f},{r['absEOD_within']['hi']:+.3f}]")
    res["bootstrap"] = boot
    if quality:
        log("[eval scarce] data quality (core metrics vs all training students, temporal realism vs test students, "
            "privacy vs the pool)")
        q = {}
        for name, (v, k) in synths.items():
            qq = E.data_quality(name, d, tr, te, *v, sc, np.random.default_rng(42), log)
            if v[4] is not None:
                qq.update(V6.temporal_realism(d, te, v[0], v[1], v[3], v[4], sc, np.random.default_rng(7)))
            qq.update(pool_privacy(d, P[k], va, v[0], v[1]))
            qq["pool_n"] = k
            q[name] = qq
            log(f"      [{name}] vs test: D1 {qq.get('D1_vs_test', np.nan):.3f} GRU disc {qq.get('GRU_disc_vs_test', np.nan):.3f} "
                f"lag-1 {qq.get('synth_lag1_clicks', np.nan):.3f} | pool privacy: DCR ratio {qq['DCR_pool_ratio']:.2f} "
                f"closer than 1% held-out {qq['share_closer_than_1pct_heldout']:.3f} copies {qq['exact_copies_of_pool']} "
                f"max share one student {qq['max_share_one_pool_student']:.3f}")
        for k, p in P.items():                     # reference: how unusual the pool itself is vs test
            q[f"_real_pool_{k}_profile"] = V6.temporal_profile(X[p], M[p], y[p])
        q["_real_test_profile"] = V6.temporal_profile(X[te], M[te], y[te])
        res["data_quality"] = q
        pd.DataFrame([dict(dataset=k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
                      for k, v in q.items() if not k.startswith("_")]).to_csv(
            os.path.join(out_dir, "data_quality.csv"), index=False)
    res["pools"] = {str(k): dict(idx=p.tolist(), **pool_summary(d, p, tr)) for k, p in P.items()}
    res["scored_on"] = "validation (dev)" if dev else "test"
    res["real_reference"] = dict(label_SPD_train=spd(y[tr], S[tr]), split=dict(train=len(tr), val=len(va), test=len(te)))
    save_json(res, os.path.join(out_dir, "results_scarce.json"))
    log(f"[eval scarce] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pools", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--synth", nargs="*", default=[], help="name=dir:pool_size")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--augment", nargs="*", default=[])
    ap.add_argument("--boot", nargs="*", default=[], help='"condition a|condition b" (without +mod)')
    ap.add_argument("--no_references", action="store_true")
    ap.add_argument("--dev", action="store_true", help="score on validation students (code checks only)")
    a = ap.parse_args()
    sy = {}
    for s in a.synth:
        nm, rest = s.split("=", 1); p, k = rest.rsplit(":", 1); sy[nm] = (p, int(k))
    run(a.data_dir, a.out_dir, sy, tuple(a.pools), tuple(range(a.seeds)), tuple(a.augment),
        [tuple(p.split("|")) for p in a.boot], references=not a.no_references, dev=a.dev)
