# -*- coding: utf-8 -*-
"""
evaluate.py -- evaluation of FairMALLM-GAN and the baselines (full training data)
=================================================================================
Protocol of eval_core.py (GRU early-warning model, 5 seeds, the same 3,847 real test students, threshold tuned on
the training source's own validation part), plus:
  * fairness inside modules: SPD within (size-weighted over modules), TPR gap within (EOD), FPR gap within,
    ABROCA within; overall SPD split into within- and between-module parts
  * every condition with and without the module as GRU input ("+mod")
  * paired bootstrap over test students (seed-averaged predictions, 1,000 resamples): AUC, |SPD within|,
    |EOD within| differences with 95 % CI
  * temporal realism against held-out real test students, matched by module x label (D1, GRU discriminative
    score, weekly curves, lag-1 autocorrelation, silent stretches, value levels)
  * data-level fairness and privacy (D2 inside modules, label SPD, DCR, copies)
Usage:
  python evaluate.py --data_dir <oulad_processed> --out_dir <dir> --synth name=<dir> ... [--seeds 5]
  (the exact call for the thesis tables: analysis/evaluate_all_versions.py)
"""
import argparse, os, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
import eval_core as E
from common import (FEATURES, MODULES, load_real, get_split, build_matrix, spd, eod, module_index,
                    module_onehot, save_json)


# ----------------------------------------------------------------------------- prediction fairness
def abroca_within(y, p, S, G):
    grid = np.linspace(0, 1, 501); tot = W = 0.0
    for g in np.unique(G):
        k = G == g; curves = []
        for s in (0, 1):
            kk = k & (S == s)
            if len(np.unique(y[kk])) < 2:
                break
            fpr, tpr, _ = roc_curve(y[kk], p[kk]); curves.append(np.interp(grid, fpr, tpr))
        if len(curves) == 2:
            tot += k.sum() * np.trapezoid(np.abs(curves[0] - curves[1]), grid); W += k.sum()
    return float(tot / W) if W else float("nan")


def fpr_gap_within(y, yh, S, G):
    vals, w = [], []
    for g in np.unique(G):
        k = (G == g) & (y == 0)
        a, b = k & (S == 0), k & (S == 1)
        if a.sum() >= 5 and b.sum() >= 5:
            vals.append(yh[a].mean() - yh[b].mean()); w.append(k.sum())
    return float(np.average(vals, weights=w))


def metrics6(y, p, S, mod, G, thr):
    r = E.metrics(y, p, S, mod, thr)
    yh = (p >= thr).astype(int)
    r["ABROCA_within"] = abroca_within(y, p, S, G)
    r["FPR_gap_within"] = fpr_gap_within(y, yh, S, G)
    r["EO_within_max"] = max(abs(r["EOD_within"]), abs(r["FPR_gap_within"]))
    return r


def run_condition6(name, X, M, y, sc, test, seeds, log, sample_fn=None, G=None, use_mod=False):
    """as eval_core.run_condition, plus the v6.1 metrics; also returns the seed-averaged test
    predictions and thresholds (for the paired bootstrap)."""
    Zte, Mte, yte, Ste, mod, Gte = test
    Ote = module_onehot(Gte) if use_mod else None
    runs, P, T = [], [], []
    for sd in seeds:
        out = sample_fn(sd) if sample_fn else (X, M, y, G)
        Xs, Ms, ys = out[:3]; Gs = out[3] if len(out) > 3 else None
        a, b = E.split_val(len(ys), ys, sd)
        Oa = module_onehot(Gs[a]) if use_mod else None
        Ob = module_onehot(Gs[b]) if use_mod else None
        mdl = E.train_gru(sc(Xs[a], Ms[a]), Ms[a], ys[a], sc(Xs[b], Ms[b]), Ms[b], ys[b], sd, Str=Oa, Sva=Ob)
        p = E.predict_proba(mdl, Zte, Mte, Ote)
        runs.append(metrics6(yte, p, Ste, mod, Gte, mdl.threshold)); P.append(p); T.append(mdl.threshold)
    s = E.summarise(runs)
    log(f"  {name:38s} auc={s['auc']:.3f}±{s['auc_sd']:.3f} SPD={s['SPD']:+.3f} within {s['SPD_within']:+.3f}"
        f"±{s['SPD_within_sd']:.3f} between {s['SPD_between']:+.3f} | EOD within {s['EOD_within']:+.3f} "
        f"FPR gap within {s['FPR_gap_within']:+.3f} ABROCA {s['ABROCA_within']:.3f}")
    return s, np.array(P), np.array(T)


def bootstrap_diff(pa, ta, pb, tb, y, S, mod, G, B=1000, seed=0):
    """paired bootstrap over test students. pa/pb: (seeds, n) predictions, ta/tb thresholds per seed.
    Statistic per data set = mean over seeds. Returns mean diff (a - b) and 95% CI for AUC, SPD within,
    EOD within, |SPD within|, |EOD within|."""
    rng = np.random.default_rng(seed); n = len(y)
    def stats(P, T, idx):
        out = []
        for p, t in zip(P, T):
            yy, pp, ss, mm = y[idx], p[idx], S[idx], mod[idx]
            r = E.metrics(yy, pp, ss, mm, t)
            out.append([r["auc"], r["SPD_within"], r["EOD_within"]])
        return np.mean(out, 0)
    full = stats(pa, ta, np.arange(n)) - stats(pb, tb, np.arange(n))
    D = []
    strata = G * 4 + S * 2 + y
    for _ in range(B):
        idx = np.concatenate([rng.choice(np.where(strata == c)[0], (strata == c).sum()) for c in np.unique(strata)])
        a, b = stats(pa, ta, idx), stats(pb, tb, idx)
        D.append(np.r_[a - b, np.abs(a[1:]) - np.abs(b[1:])])
    D = np.array(D)
    keys = ["auc", "SPD_within", "EOD_within", "absSPD_within", "absEOD_within"]
    full_ext = np.r_[full, np.nan, np.nan]
    return {k: dict(diff=float(np.mean(D[:, i])), lo=float(np.percentile(D[:, i], 2.5)),
                    hi=float(np.percentile(D[:, i], 97.5))) for i, k in enumerate(keys)}


# ----------------------------------------------------------------------------- temporal realism
def temporal_profile(X, M, y):
    Mb = M.astype(bool); clicks = X[:, :, :3].sum(2); act = clicks > 0
    out = {}
    a2i, i2a = [], []
    for w in range(X.shape[1] - 1):
        k = Mb[:, w] & Mb[:, w + 1]
        a2i.append(((act[:, w]) & (~act[:, w + 1]) & k).sum() / max((act[:, w] & k).sum(), 1))
        i2a.append(((~act[:, w]) & (act[:, w + 1]) & k).sum() / max(((~act[:, w]) & k).sum(), 1))
    out["P_active_to_inactive"] = float(np.mean(a2i)); out["P_inactive_to_active"] = float(np.mean(i2a))
    L = M.sum(1).astype(int)
    last = np.array([(np.where(act[i, :L[i]])[0].max() if act[i, :L[i]].any() else -1) for i in range(len(X))])
    tail = L - 1 - last
    out["stopped3_at_risk"] = float(np.mean((tail >= 3)[y == 1]))
    out["stopped3_not_at_risk"] = float(np.mean((tail >= 3)[y == 0]))
    V = np.log1p(clicks)
    for lag in (1, 3):
        a, b = [], []
        for w in range(X.shape[1] - lag):
            k = Mb[:, w] & Mb[:, w + lag]; a.append(V[k, w]); b.append(V[k, w + lag])
        out[f"lag{lag}_clicks"] = float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
    out["within_student_sd"] = float(np.mean([V[i, :L[i]].std() for i in range(len(V))]))
    q = X[:, :, 3][Mb]; s = X[:, :, 4][Mb]
    out["quiz_mean_active"] = float(q[q > 0].mean()) if (q > 0).any() else float("nan")
    out["score_mean_submitted"] = float(s[s > 0].mean()) if (s > 0).any() else float("nan")
    out["log_clicks_gap_not_at_risk_minus_at_risk"] = float(V[y == 0][Mb[y == 0]].mean() - V[y == 1][Mb[y == 1]].mean())
    return out


def curve_mae_within(Xr, Mr, Gr, Xs, Ms, Gs):
    errs, wts = [], []
    for g in np.unique(Gs):
        kr, ks = Gr == g, Gs == g
        if ks.sum() < 20 or kr.sum() < 20:
            continue
        e = []
        for f in range(X_FEATS):
            for w in range(Xr.shape[1]):
                br, bs = Mr[kr, w] == 1, Ms[ks, w] == 1
                if br.sum() and bs.sum():
                    e.append(abs(np.log1p(Xr[kr][br, w, f]).mean() - np.log1p(Xs[ks][bs, w, f]).mean()))
        errs.append(np.mean(e)); wts.append(ks.sum())
    return float(np.average(errs, weights=wts))
X_FEATS = len(FEATURES)


def temporal_realism(d, te, Xs, Ms, ys, Gs, sc, rng, seeds=(0, 1, 2)):
    """realism against held-out real TEST students, matched by module x label."""
    idx = []
    for g in np.unique(Gs):
        for yy in (0, 1):
            k = int(((Gs == g) & (ys == yy)).sum())
            pool = te[(d["G"][te] == g) & (d["y"][te] == yy)]
            if k and len(pool):
                idx += list(rng.choice(pool, k, replace=len(pool) < k))
    idx = np.array(idx)
    Xr, Mr = d["X"][idx], d["mask"][idx]
    q = dict(D1_vs_test=E.d1_acc(build_matrix(Xr, Mr), build_matrix(Xs, Ms)),
             GRU_disc_vs_test=float(np.mean([E.discriminative_score(Xr, Mr, Xs, Ms, sc, seed=s) for s in seeds])),
             curveMAE_within_module_vs_test=curve_mae_within(d["X"][te], d["mask"][te], d["G"][te], Xs, Ms, Gs))
    f = E.fidelity(Xr, Mr, Xs, Ms)
    q.update({k + "_vs_test": f[k] for k in ("W1_mean", "lag1_gap_mean", "corr_gap_fro", "coupling_gap",
                                              "coupling_synth", "coupling_real")})
    q.update({"synth_" + k: v for k, v in temporal_profile(Xs, Ms, ys).items()})
    return q


# ----------------------------------------------------------------------------- main
def load_synth(p):
    X, M, S, y, G = E.load_synth(p)
    return X, M, S, y, G


def run(data_dir, out_dir, synth_dirs, seeds=(0, 1, 2, 3, 4), augment=("v6.1",), mod_variants=True,
        boot_pairs=(), quality=True, trtr_n_sizes=None, B=1000, trtr_all=True):
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "eval_log.txt"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    t0 = time.time()
    d = load_real(data_dir); tr, va, te = get_split(d, "active", 42)
    X, M, y, S = d["X"], d["mask"], d["y"], d["S"]
    mod = d["static"]["code_module"].values
    d["G"] = G = module_index(mod)
    sc = E.Scaler().fit(X[tr], M[tr])
    test = (sc(X[te], M[te]), M[te], y[te], S[te], mod[te], G[te])
    log(f"[eval] train={len(tr)} val={len(va)} test={len(te)} device={E.DEV}")
    synths = {k: load_synth(p) for k, p in synth_dirs.items()}
    for k, v in synths.items():
        log(f"[eval] {k}: {len(v[0])} students (module: {'yes' if v[4] is not None else 'no'})")
    res, rows, preds = {}, [], {}
    variants = [("", False)] + ([(" +mod", True)] if mod_variants else [])

    def add(cond, n, s, P, T):
        res[cond] = s; preds[cond] = (P, T)
        rows.append(dict(condition=cond, n_train=n, **{k: v for k, v in s.items() if k != "SPD_by_module"}))
    for suf, um in (variants if trtr_all else []):   # real training split, real validation split
        Ote = module_onehot(G[te]) if um else None
        runs, P, T = [], [], []
        for sd in seeds:
            mdl = E.train_gru(sc(X[tr], M[tr]), M[tr], y[tr], sc(X[va], M[va]), M[va], y[va], sd,
                              Str=module_onehot(G[tr]) if um else None, Sva=module_onehot(G[va]) if um else None)
            p = E.predict_proba(mdl, test[0], test[1], Ote)
            runs.append(metrics6(y[te], p, S[te], mod[te], G[te], mdl.threshold)); P.append(p); T.append(mdl.threshold)
        s = E.summarise(runs); add("TRTR (all real)" + suf, len(tr), s, np.array(P), np.array(T))
        log(f"  {'TRTR (all real)' + suf:38s} auc={s['auc']:.3f} SPD within {s['SPD_within']:+.3f} "
            f"EOD within {s['EOD_within']:+.3f} ABROCA {s['ABROCA_within']:.3f}")
    sizes = trtr_n_sizes or sorted({len(v[0]) for v in synths.values()})
    for n in sizes:
        def real_n(sd, n=n):
            ix = train_test_split(tr, train_size=min(n, len(tr) - 2), random_state=1000 + sd,
                                  stratify=y[tr] * 2 + S[tr])[0]
            return X[ix], M[ix], y[ix], G[ix]
        for suf, um in variants:
            nm = f"TRTR-n (real n={n})" + suf
            add(nm, n, *run_condition6(nm, None, None, None, sc, test, seeds, log, real_n, use_mod=um))
    for name, (Xs, Ms, Ss, ys, Gs) in synths.items():
        for suf, um in variants:
            if um and Gs is None:
                continue
            nm = f"TSTR {name}" + suf
            add(nm, len(Xs), *run_condition6(nm, Xs, Ms, ys, sc, test, seeds, log, G=Gs, use_mod=um))
            if name in augment:
                def aug(sd, Xs=Xs, Ms=Ms, ys=ys, Gs=Gs):
                    n = len(Xs)
                    ix = train_test_split(tr, train_size=min(n, len(tr) - 2), random_state=1000 + sd,
                                          stratify=y[tr] * 2 + S[tr])[0]
                    return (np.concatenate([X[ix], Xs]), np.concatenate([M[ix], Ms]),
                            np.concatenate([y[ix], ys]), None if Gs is None else np.concatenate([G[ix], Gs]))
                nm = f"AUG real-n + {name}" + suf
                add(nm, 2 * len(Xs), *run_condition6(nm, None, None, None, sc, test, seeds, log, aug, use_mod=um))
    uf = pd.DataFrame(rows); uf.to_csv(os.path.join(out_dir, "utility_fairness.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "test_predictions.npz"),
                        **{k.replace(" ", "_"): v[0] for k, v in preds.items()},
                        **{"thr__" + k.replace(" ", "_"): v[1] for k, v in preds.items()})
    # paired bootstrap
    boot = {}
    for a, b in boot_pairs:
        for suf, um in variants:
            ka, kb = a + suf, b + suf
            if ka in preds and kb in preds:
                boot[f"{ka} vs {kb}"] = bootstrap_diff(*preds[ka], *preds[kb], y[te], S[te], mod[te], G[te], B=B)
                r = boot[f"{ka} vs {kb}"]
                log(f"  [bootstrap] {ka} - {kb}: AUC {r['auc']['diff']:+.3f} [{r['auc']['lo']:+.3f},{r['auc']['hi']:+.3f}]"
                    f"  |SPD within| {r['absSPD_within']['diff']:+.3f} [{r['absSPD_within']['lo']:+.3f},{r['absSPD_within']['hi']:+.3f}]"
                    f"  |EOD within| {r['absEOD_within']['diff']:+.3f} [{r['absEOD_within']['lo']:+.3f},{r['absEOD_within']['hi']:+.3f}]")
    res["bootstrap"] = boot
    dq = pd.DataFrame()
    if quality:
        log("[eval] data quality (core metrics vs training students + temporal realism vs held-out test students)")
        q = {}
        for name, v in synths.items():
            rng = np.random.default_rng(42)
            qq = E.data_quality(name, d, tr, te, *v, sc, rng, log)
            if v[4] is not None:
                qq.update(temporal_realism(d, te, v[0], v[1], v[3], v[4], sc, np.random.default_rng(7)))
            q[name] = qq
            log(f"      temporal vs test: D1 {qq.get('D1_vs_test', np.nan):.3f} GRU disc {qq.get('GRU_disc_vs_test', np.nan):.3f} "
                f"curves {qq.get('curveMAE_within_module_vs_test', np.nan):.3f} lag-1 {qq.get('synth_lag1_clicks', np.nan):.3f} "
                f"stop3 at-risk {qq.get('synth_stopped3_at_risk', np.nan):.3f} quiz {qq.get('synth_quiz_mean_active', np.nan):.1f}")
        # real reference profile (held-out test students and training students)
        q["_real_test_profile"] = temporal_profile(X[te], M[te], y[te])
        q["_real_train_profile"] = temporal_profile(X[tr], M[tr], y[tr])
        res["data_quality"] = q
        dq = pd.DataFrame([dict(dataset=k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
                           for k, v in q.items() if not k.startswith("_")])
        dq.to_csv(os.path.join(out_dir, "data_quality.csv"), index=False)
    res["real_reference"] = dict(label_SPD_train=spd(y[tr], S[tr]), pos_rate_train=float(y[tr].mean()),
                                 split=dict(train=len(tr), val=len(va), test=len(te)))
    save_json(res, os.path.join(out_dir, "results.json"))
    log(f"[eval] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--synth", nargs="*", default=[]); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--augment", nargs="*", default=["v6.1"])
    ap.add_argument("--boot", nargs="*", default=[], help="a|b pairs of condition names (without TSTR prefix)")
    a = ap.parse_args()
    pairs = [tuple(p.split("|")) for p in a.boot]
    run(a.data_dir, a.out_dir, dict(s.split("=", 1) for s in a.synth), tuple(range(a.seeds)), tuple(a.augment),
        boot_pairs=pairs)
