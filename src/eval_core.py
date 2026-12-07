# -*- coding: utf-8 -*-
"""
eval_core.py -- core of the evaluation protocol (RQ1, RQ2, RQ3)
===============================================================
On the SAME real test students for every data set:
  utility  : GRU early-warning model trained on the data set (TSTR) or on real data (TRTR), scored on the real
             test students: accuracy, balanced accuracy, F1, ROC-AUC (threshold tuned on the training source's
             own 15 % validation part); optional module input (one-hot joined to the last hidden state)
  fairness : SPD and EOD of the predictions (S = 1 female), overall and inside modules
  data     : D1 accuracy (real vs synthetic), D2 AUC (gender leakage), label SPD, GRU discriminative score,
             Wasserstein distance of weekly values, weekly curve error, lag-1 autocorrelation gap,
             correlation gap, privacy: distance to the closest real training record (DCR) vs real test students
Used by evaluate.py (full-data evaluation) and evaluate_scarce.py (data-scarce evaluation).
"""
import argparse, os, json, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
from scipy.stats import wasserstein_distance

from common import (FEATURES, MODULES, load_real, get_split, build_matrix, spd, eod, flat_log,
                    save_json, vec_name, module_index, module_onehot)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# GRU early-warning model
# =============================================================================
class GRUClassifier(nn.Module):
    """GRU over the weekly features; optional static vector (module one-hot) is joined to
    the last hidden state before the head (n_static=0 -> identical to the v3 model)."""
    def __init__(self, n_feat, hidden=64, n_static=0):
        super().__init__()
        self.n_static = n_static
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(32, 1))

    def forward(self, x, lengths, s=None):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, h = self.gru(packed)
        h = h[-1]
        if self.n_static:
            h = torch.cat([h, s], 1)
        return self.head(h).squeeze(-1)


class Scaler:
    """log1p, then standardise with REAL training weeks only; padded weeks -> 0."""
    def fit(self, X, M):
        v = np.log1p(np.clip(X, 0, None))[M.astype(bool)]
        self.mu, self.sd = v.mean(0), v.std(0) + 1e-6
        return self

    def __call__(self, X, M):
        Z = (np.log1p(np.clip(X, 0, None)) - self.mu) / self.sd
        Z[M == 0] = 0
        return Z.astype(np.float32)


def _tensors(Z, M):
    L = np.clip(M.sum(1), 1, Z.shape[1]).astype(np.int64)
    return torch.tensor(Z), torch.tensor(L)


def _st(St, n):
    return torch.zeros((n, 0)) if St is None else torch.tensor(np.asarray(St, np.float32))


@torch.no_grad()
def predict_proba(model, Z, M, St=None, bs=4096):
    model.eval(); out = []
    x, l = _tensors(Z, M); s = _st(St, len(x))
    for i in range(0, len(x), bs):
        out.append(torch.sigmoid(model(x[i:i + bs].to(DEV), l[i:i + bs],
                                       s[i:i + bs].to(DEV))).cpu().numpy())
    return np.concatenate(out)


def train_gru(Ztr, Mtr, ytr, Zva, Mva, yva, seed, epochs=40, patience=5, lr=1e-3, bs=128,
              Str=None, Sva=None):
    """Adam + BCE, early stopping on validation ROC-AUC of the TRAINING SOURCE
    (real val for TRTR, held-out synthetic for TSTR -> no real-data leakage)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = GRUClassifier(Ztr.shape[2], n_static=0 if Str is None else Str.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    x, l = _tensors(Ztr, Mtr); yt = torch.tensor(ytr.astype(np.float32)); s = _st(Str, len(x))
    best, best_state, bad = -1, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(x[b].to(DEV), l[b], s[b].to(DEV)), yt[b].to(DEV))
            loss.backward(); opt.step()
        p = predict_proba(model, Zva, Mva, Sva)
        auc = roc_auc_score(yva, p) if len(np.unique(yva)) > 1 else 0.5
        if auc > best + 1e-4:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    # decision threshold chosen on the SAME validation data (max. balanced accuracy);
    # a fixed 0.5 collapses to "all negative" for weak small-data models
    p = predict_proba(model, Zva, Mva, Sva)
    grid = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49)))
    model.threshold = float(max(grid, key=lambda t: balanced_accuracy_score(yva, p >= t))) \
        if len(np.unique(yva)) > 1 else 0.5
    return model


def metrics(y, p, S, modules=None, thr=0.5):
    yh = (p >= thr).astype(int)
    r = dict(acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh),
             f1=f1_score(y, yh, zero_division=0), auc=roc_auc_score(y, p),
             SPD=spd(yh, S), EOD=eod(y, yh, S), pos_pred_rate=float(yh.mean()))
    if modules is not None:
        mods = [m for m in np.unique(modules) if len(np.unique(S[modules == m])) == 2]
        r["SPD_by_module"] = {m: spd(yh[modules == m], S[modules == m]) for m in mods}
        w = np.array([(modules == m).sum() for m in mods], float)
        r["SPD_within"] = float(np.average([r["SPD_by_module"][m] for m in mods], weights=w))
        r["SPD_between"] = r["SPD"] - r["SPD_within"]
        e = {}
        for m in mods:
            k = modules == m
            if min(((y[k] == 1) & (S[k] == s)).sum() for s in (0, 1)) >= 5:
                e[m] = eod(y[k], yh[k], S[k])
        w = np.array([((modules == m) & (y == 1)).sum() for m in e], float)
        r["EOD_within"] = float(np.average(list(e.values()), weights=w))
    return r


def summarise(runs):
    keys = [k for k in runs[0] if k != "SPD_by_module"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out.update({k + "_sd": float(np.std([r[k] for r in runs])) for k in keys})
    if "SPD_by_module" in runs[0]:
        mods = runs[0]["SPD_by_module"].keys()
        out["SPD_by_module"] = {m: float(np.mean([r["SPD_by_module"][m] for r in runs])) for m in mods}
    out["n_runs"] = len(runs)
    return out


def split_val(n, y, seed, frac=0.15):
    idx = np.arange(n)
    tr, va = train_test_split(idx, test_size=frac, random_state=seed, stratify=y)
    return tr, va


def run_condition(name, X, M, y, sc, test, seeds, log, sample_fn=None, G=None, use_mod=False):
    """sample_fn(seed) -> (X, M, y[, G]) lets TRTR-n draw a new real subsample per seed.
    G = module index per training student; use_mod -> GRU gets the module one-hot."""
    Zte, Mte, yte, Ste, mod = test
    Ote = module_onehot(module_index(mod)) if use_mod else None
    runs = []
    for sd in seeds:
        out = sample_fn(sd) if sample_fn else (X, M, y, G)
        Xs, Ms, ys = out[:3]; Gs = out[3] if len(out) > 3 else None
        a, b = split_val(len(ys), ys, sd)
        Oa = module_onehot(Gs[a]) if use_mod else None
        Ob = module_onehot(Gs[b]) if use_mod else None
        mdl = train_gru(sc(Xs[a], Ms[a]), Ms[a], ys[a], sc(Xs[b], Ms[b]), Ms[b], ys[b], sd,
                        Str=Oa, Sva=Ob)
        runs.append(metrics(yte, predict_proba(mdl, Zte, Mte, Ote), Ste, mod, mdl.threshold))
    s = summarise(runs)
    log(f"  {name:34s} auc={s['auc']:.3f}±{s['auc_sd']:.3f} bal={s['bal_acc']:.3f} "
        f"SPD={s['SPD']:+.3f}±{s['SPD_sd']:.3f} (within {s['SPD_within']:+.3f}, between "
        f"{s['SPD_between']:+.3f}) EOD={s['EOD']:+.3f} (within {s['EOD_within']:+.3f})")
    return s


# =============================================================================
# Data-level quality: fidelity, fairness, privacy
# =============================================================================
def _clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def d1_acc(rv, sv, seed=0):
    X = np.vstack([rv, sv]); lab = np.r_[np.ones(len(rv)), np.zeros(len(sv))]
    p = cross_val_predict(_clf(), X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return float(accuracy_score(lab, p))


def d2_auc(v, S, y, seed=0):
    X = np.column_stack([v, y])
    p = cross_val_predict(_clf(), X, S, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(S, p))


def d2_within(v, S, y, G, seed=0):
    """Gender from features + Y + module one-hot (pooled logistic regression, out-of-fold);
    AUC over all (woman, man) pairs from the SAME module (pair-weighted mean of the
    per-module AUCs) - the same definition as the v6.1 generator's D2. Within a module the
    module columns are constant, so only behaviour + Y can separate the genders. Target 0.5."""
    X = np.column_stack([v, y, module_onehot(G)])
    strata = np.asarray(G).astype(int) * 2 + np.asarray(S).astype(int)    # folds keep each module's gender mix
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata))
        p = cross_val_predict(_clf(), X, S, cv=cv, method="predict_proba")[:, 1]
    num = den = 0.0
    for g in np.unique(G):
        k = G == g
        n1, n0 = int((S[k] == 1).sum()), int((S[k] == 0).sum())
        if n1 and n0:
            num += roc_auc_score(S[k], p[k]) * n1 * n0; den += n1 * n0
    return float(num / den) if den else float("nan")


def module_only_auc(S, G, seed=0):
    p = cross_val_predict(_clf(), module_onehot(G), S, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(S, p))


def matched_real(d, tr, S, y, rng, G=None):
    """Real sample with the same S x Y (and, if G is given, module x S x Y) composition."""
    idx = []
    gs = [None] if G is None else list(np.unique(G))
    for g in gs:
        in_g = np.ones(len(S), bool) if g is None else (G == g)
        pool_g = tr if g is None else tr[d["G"][tr] == g]
        for s in (0, 1):
            for yy in (0, 1):
                k = int(((S == s) & (y == yy) & in_g).sum())
                pool = pool_g[(d["S"][pool_g] == s) & (d["y"][pool_g] == yy)]
                if k and len(pool):
                    idx += list(rng.choice(pool, k, replace=len(pool) < k))
    return np.array(idx)


def discriminative_score(Xr, Mr, Xs, Ms, sc, seed=0):
    """Post-hoc GRU discriminator (TimeGAN-style). Returns |acc - 0.5| on held-out data."""
    n = min(len(Xr), len(Xs))
    X = np.concatenate([Xr[:n], Xs[:n]]); M = np.concatenate([Mr[:n], Ms[:n]])
    lab = np.r_[np.ones(n), np.zeros(n)]
    a, b = train_test_split(np.arange(2 * n), test_size=0.3, random_state=seed, stratify=lab)
    a2, v = train_test_split(a, test_size=0.2, random_state=seed, stratify=lab[a])
    mdl = train_gru(sc(X[a2], M[a2]), M[a2], lab[a2], sc(X[v], M[v]), M[v], lab[v], seed, epochs=20)
    p = predict_proba(mdl, sc(X[b], M[b]), M[b])
    return float(abs(accuracy_score(lab[b], p >= mdl.threshold) - 0.5))


def coupling(X, M):
    """Mean log1p(hp+sp+oc) in weeks WITH quiz or assessment activity minus weeks without
    (real weeks only). Real OULAD: clearly higher in activity weeks."""
    Mb = M.astype(bool)
    clicks = np.log1p(X[:, :, :3].sum(2))[Mb]
    act = ((X[:, :, 3] > 0) | (X[:, :, 4] > 0))[Mb]
    if act.all() or (~act).all():
        return float("nan")
    return float(clicks[act].mean() - clicks[~act].mean())


def fidelity(Xr, Mr, Xs, Ms):
    out = {}
    br, bs = Mr.astype(bool), Ms.astype(bool)
    for f, nm in enumerate(FEATURES):
        vr, vs = np.log1p(Xr[:, :, f][br]), np.log1p(Xs[:, :, f][bs])
        out[f"W1_{nm}"] = float(wasserstein_distance(vr, vs))
        cr = [np.log1p(Xr[:, w, f][br[:, w]]).mean() for w in range(Xr.shape[1]) if br[:, w].any() and bs[:, w].any()]
        cs = [np.log1p(Xs[:, w, f][bs[:, w]]).mean() for w in range(Xs.shape[1]) if br[:, w].any() and bs[:, w].any()]
        out[f"curveMAE_{nm}"] = float(np.mean(np.abs(np.array(cr) - np.array(cs))))
        out[f"lag1_gap_{nm}"] = float(abs(_lag1(Xr[:, :, f], Mr) - _lag1(Xs[:, :, f], Ms)))
    out["W1_mean"] = float(np.mean([out[f"W1_{n}"] for n in FEATURES]))
    out["curveMAE_mean"] = float(np.mean([out[f"curveMAE_{n}"] for n in FEATURES]))
    out["curveMAE_clicks"] = float(np.mean([out[f"curveMAE_{n}"] for n in FEATURES[:3]]))
    out["lag1_gap_mean"] = float(np.mean([out[f"lag1_gap_{n}"] for n in FEATURES]))
    with np.errstate(invalid="ignore", divide="ignore"):
        cr = np.corrcoef(np.log1p(Xr[br]).T); cs = np.corrcoef(np.log1p(Xs[bs]).T)
    # a feature that is constant (e.g. no quizzes in module DDD) has no correlation: its
    # entries count as 0 instead of making the whole norm NaN
    out["corr_gap_fro"] = float(np.linalg.norm(np.nan_to_num(cr - cs)))
    out["coupling_real"] = coupling(Xr, Mr); out["coupling_synth"] = coupling(Xs, Ms)
    out["coupling_gap"] = float(abs(out["coupling_real"] - out["coupling_synth"]))
    return out


def fidelity_within(d, m, Xs, Ms, Gs):
    """Fidelity inside each module (real matched sample of that module), size-weighted."""
    keys = ["W1_mean", "curveMAE_mean", "curveMAE_clicks", "corr_gap_fro", "coupling_gap"]
    acc = {k: [] for k in keys}; w = []
    Gr = d["G"][m]
    for g in np.unique(Gs):
        ks, kr = Gs == g, Gr == g
        if ks.sum() < 30 or kr.sum() < 30:
            continue
        f = fidelity(d["X"][m][kr], d["mask"][m][kr], Xs[ks], Ms[ks])
        for k in keys:
            acc[k].append(f[k])
        w.append(ks.sum())
    return {k + "_within_module": float(np.average(v, weights=w)) for k, v in acc.items() if v}


def _lag1(V, M):
    V = np.log1p(V); a, b = [], []
    for w in range(V.shape[1] - 1):
        k = (M[:, w] == 1) & (M[:, w + 1] == 1)
        a.append(V[k, w]); b.append(V[k, w + 1])
    a, b = np.concatenate(a), np.concatenate(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def privacy(d, tr, te, Xs, Ms):
    rf = flat_log(d["X"][tr], d["mask"][tr])
    nn_ = NearestNeighbors(n_neighbors=1).fit(rf)
    sf = flat_log(Xs, Ms); tf = flat_log(d["X"][te], d["mask"][te])
    rich_s, rich_t = (sf > 0).sum(1) >= 5, (tf > 0).sum(1) >= 5
    ds = nn_.kneighbors(sf[rich_s])[0][:, 0] if rich_s.any() else np.array([np.nan])
    dt = nn_.kneighbors(tf[rich_t])[0][:, 0]
    return dict(DCR_synth_median=float(np.nanmedian(ds)), DCR_synth_p05=float(np.nanpercentile(ds, 5)),
                DCR_realtest_median=float(np.median(dt)), DCR_realtest_p05=float(np.percentile(dt, 5)),
                exact_copies=int((ds == 0).sum()),
                share_closer_than_real_p05=float((ds < np.percentile(dt, 5)).mean()))


def data_quality(name, d, tr, te, Xs, Ms, Ss, ys, Gs, sc, rng, log):
    q = dict(n=len(Xs), female_rate=float(Ss.mean()), pos_rate=float(ys.mean()),
             label_SPD=spd(ys, Ss), all_zero_share=float((Xs.sum((1, 2)) == 0).mean()),
             has_module=Gs is not None)
    m = matched_real(d, tr, Ss, ys, rng)                       # S x Y matched (as in v3/v4.3)
    rv, sv = build_matrix(d["X"][m], d["mask"][m]), build_matrix(Xs, Ms)
    q["D1_acc"] = d1_acc(rv, sv)
    q["D2_auc"] = d2_auc(sv, Ss, ys) if len(np.unique(Ss)) == 2 else float("nan")
    q["D2_auc_real_same_size"] = d2_auc(rv, d["S"][m], d["y"][m])
    q["disc_score_GRU"] = discriminative_score(d["X"][m], d["mask"][m], Xs, Ms, sc)
    q.update(fidelity(d["X"][m], d["mask"][m], Xs, Ms))
    q.update(privacy(d, tr, te, Xs, Ms))
    if Gs is not None:
        mm = matched_real(d, tr, Ss, ys, rng, Gs)              # module x S x Y matched
        rvm = build_matrix(d["X"][mm], d["mask"][mm])
        q["D1_acc_module_matched"] = d1_acc(rvm, sv)
        q["D1_acc_with_module"] = d1_acc(np.column_stack([rvm, module_onehot(d["G"][mm])]),
                                         np.column_stack([sv, module_onehot(Gs)]))
        q["D2_within_module"] = d2_within(sv, Ss, ys, Gs)
        q["D2_within_module_real_same_size"] = d2_within(rvm, d["S"][mm], d["y"][mm], d["G"][mm])
        q["D2_with_module"] = d2_auc(np.column_stack([sv, module_onehot(Gs)]), Ss, ys)
        q["module_only_auc"] = module_only_auc(Ss, Gs)
        q["module_only_auc_real"] = module_only_auc(d["S"][mm], d["G"][mm])
        q["label_SPD_within_module"] = float(np.average(
            [spd(ys[Gs == g], Ss[Gs == g]) for g in np.unique(Gs) if len(np.unique(Ss[Gs == g])) == 2],
            weights=[(Gs == g).sum() for g in np.unique(Gs) if len(np.unique(Ss[Gs == g])) == 2]))
        q["module_share"] = {MODULES[g]: float((Gs == g).mean()) for g in range(len(MODULES))}
        q.update(fidelity_within(d, mm, Xs, Ms, Gs))
    log(f"  [{name}] n={q['n']} D1={q['D1_acc']:.3f} D2={q['D2_auc']:.3f} (real {q['D2_auc_real_same_size']:.3f}) "
        f"labelSPD={q['label_SPD']:+.3f} disc={q['disc_score_GRU']:.3f} W1={q['W1_mean']:.3f} "
        f"corr={q['corr_gap_fro']:.2f} coupling {q['coupling_synth']:.2f} (real {q['coupling_real']:.2f}) "
        f"DCR med={q['DCR_synth_median']:.2f} (real {q['DCR_realtest_median']:.2f})")
    if Gs is not None:
        log(f"      module-aware: D1 matched={q['D1_acc_module_matched']:.3f} D1+mod={q['D1_acc_with_module']:.3f} "
            f"D2 within={q['D2_within_module']:.3f} (real {q['D2_within_module_real_same_size']:.3f}) "
            f"module-only AUC {q['module_only_auc']:.3f} (real {q['module_only_auc_real']:.3f}) "
            f"W1 within={q.get('W1_mean_within_module', float('nan')):.3f} "
            f"corr within={q.get('corr_gap_fro_within_module', float('nan')):.2f}")
    return q


# =============================================================================
# Figures + report
# =============================================================================
def figures(out_dir, d, tr, synths, uf):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    fig, ax = plt.subplots(1, 5, figsize=(22, 4))
    Xr, Mr = d["X"][tr], d["mask"][tr].astype(bool)
    for f, nm in enumerate(FEATURES):
        ax[f].plot([np.log1p(Xr[:, w, f][Mr[:, w]]).mean() for w in range(12)], "k-o", lw=2, label="real")
        for name, (Xs, Ms, _, _, _) in synths.items():
            Mb = Ms.astype(bool)
            ax[f].plot([np.log1p(Xs[:, w, f][Mb[:, w]]).mean() if Mb[:, w].any() else np.nan
                        for w in range(12)], "-o", ms=3, label=name)
        ax[f].set_title(nm); ax[f].set_xlabel("week"); ax[f].set_ylabel("mean log1p(value)")
    ax[0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figures", "weekly_curves.png"), dpi=130); plt.close(fig)
    # per-module weekly curves (content clicks and quiz) for sets with a module
    msets = {k: v for k, v in synths.items() if v[4] is not None}
    if msets:
        fig, ax = plt.subplots(2, len(MODULES), figsize=(3.2 * len(MODULES), 6), sharex=True)
        Gr = d["G"][tr]
        for row, f in enumerate([2, 3]):
            for g, mname in enumerate(MODULES):
                a = ax[row, g]; k = Gr == g
                a.plot([np.log1p(Xr[k][:, w, f][Mr[k][:, w]]).mean() if Mr[k][:, w].any() else np.nan
                        for w in range(12)], "k-o", lw=2, ms=3, label="real")
                for name, (Xs, Ms, _, _, Gs) in msets.items():
                    ks = Gs == g; Mb = Ms[ks].astype(bool)
                    if ks.sum() < 10:
                        continue
                    a.plot([np.log1p(Xs[ks][:, w, f][Mb[:, w]]).mean() if Mb[:, w].any() else np.nan
                            for w in range(12)], "-o", ms=2, label=name)
                a.set_title(f"{mname}: {FEATURES[f]}", fontsize=8)
        ax[0, 0].legend(fontsize=6); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "figures", "weekly_curves_by_module.png"), dpi=120); plt.close(fig)
    # fairness-utility trade-off (RQ3)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for _, r in uf.iterrows():
        ax.errorbar(abs(r["SPD"]), r["auc"], yerr=r["auc_sd"], fmt="o")
        ax.annotate(r["condition"], (abs(r["SPD"]), r["auc"]), fontsize=6, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xlabel("|SPD| of predictions on real test set (lower = fairer)")
    ax.set_ylabel("ROC-AUC on real test set (higher = more useful)")
    ax.set_title("Fairness-utility trade-off"); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figures", "fairness_utility.png"), dpi=130); plt.close(fig)


def write_report(out_dir, uf, dq, cohort, notes):
    L = [f"# Evaluation report (cohort = {cohort})", "", *notes, "",
         "## Utility and fairness of the GRU on the REAL test set (mean over seeds)", "",
         "| condition | n train | AUC | bal. acc | SPD | SPD within | SPD between | EOD | EOD within |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in uf.iterrows():
        L.append(f"| {r['condition']} | {int(r['n_train'])} | {r['auc']:.3f}±{r['auc_sd']:.3f} | "
                 f"{r['bal_acc']:.3f} | {r['SPD']:+.3f}±{r['SPD_sd']:.3f} | {r['SPD_within']:+.3f} | "
                 f"{r['SPD_between']:+.3f} | {r['EOD']:+.3f} | {r['EOD_within']:+.3f} |")
    if len(dq):
        L += ["", "## Synthetic data quality", "",
              "| data set | n | label SPD | D1 (→0.5) | D2 (→0.5) | D2 real same n | GRU disc. (→0) "
              "| W1 mean | lag-1 gap | corr gap | coupling (real) | DCR median (real test) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in dq.iterrows():
            L.append(f"| {r['dataset']} | {int(r['n'])} | {r['label_SPD']:+.3f} | {r['D1_acc']:.3f} | "
                     f"{r['D2_auc']:.3f} | {r['D2_auc_real_same_size']:.3f} | {r['disc_score_GRU']:.3f} | "
                     f"{r['W1_mean']:.3f} | {r['lag1_gap_mean']:.3f} | {r['corr_gap_fro']:.2f} | "
                     f"{r['coupling_synth']:.2f} ({r['coupling_real']:.2f}) | {r['DCR_synth_median']:.2f} "
                     f"({r['DCR_realtest_median']:.2f}) |")
        dm = dq[dq["has_module"]]
        if len(dm):
            L += ["", "## Module-aware data quality (sets with a module)", "",
                  "| data set | D1 module-matched | D1 + module | D2 within module (real) | D2 + module | "
                  "module-only AUC (real) | label SPD within | W1 within | corr gap within |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for _, r in dm.iterrows():
                L.append(f"| {r['dataset']} | {r['D1_acc_module_matched']:.3f} | {r['D1_acc_with_module']:.3f} | "
                         f"{r['D2_within_module']:.3f} ({r['D2_within_module_real_same_size']:.3f}) | "
                         f"{r['D2_with_module']:.3f} | {r['module_only_auc']:.3f} ({r['module_only_auc_real']:.3f}) | "
                         f"{r['label_SPD_within_module']:+.3f} | {r.get('W1_mean_within_module', float('nan')):.3f} | "
                         f"{r.get('corr_gap_fro_within_module', float('nan')):.2f} |")
    L += ["", "Figures: `figures/weekly_curves.png`, `figures/weekly_curves_by_module.png`, "
          "`figures/fairness_utility.png`."]
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(L))


# =============================================================================
# MAIN
# =============================================================================
def load_synth(p):
    X = np.load(f"{p}/synth_X_seq.npy").astype(np.float32)
    M = np.load(f"{p}/synth_mask.npy").astype(np.int8)
    S = np.load(f"{p}/synth_S_gender.npy").astype(np.int8)
    y = np.load(f"{p}/synth_y.npy").astype(np.int8)
    G = np.load(f"{p}/synth_module.npy").astype(np.int8) if os.path.exists(f"{p}/synth_module.npy") else None
    return X, M, S, y, G


def run(data_dir, out_dir, synth_dirs, cohort="active", seeds=(0, 1, 2, 3, 4), augment=True,
        quality=True, seed=42, mod_variants=True, trtr_n_sizes=None):
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "eval_log.txt"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    t0 = time.time()
    d = load_real(data_dir)
    tr, va, te = get_split(d, cohort, seed)
    X, M, y, S = d["X"], d["mask"], d["y"], d["S"]
    mod = d["static"]["code_module"].values
    d["G"] = G = module_index(mod)
    sc = Scaler().fit(X[tr], M[tr])
    test = (sc(X[te], M[te]), M[te], y[te], S[te], mod[te])
    log(f"[eval] cohort={cohort} train={len(tr)} val={len(va)} test={len(te)} device={DEV}")
    synths = {}
    for name, p in synth_dirs.items():
        try:
            synths[name] = load_synth(p)
            log(f"[eval] loaded {name}: {len(synths[name][0])} students from {p} "
                f"(module: {'yes' if synths[name][4] is not None else 'no'})")
        except FileNotFoundError:
            log(f"[eval] WARNING: no synthetic files in {p} -> skipped")
    res, rows = {}, []
    variants = [("", False)] + ([(" +mod", True)] if mod_variants else [])

    def add(cond, n, s):
        res[cond] = s; rows.append(dict(condition=cond, n_train=n, **{k: v for k, v in s.items()
                                                                       if k != "SPD_by_module"}))
    log("[eval] utility + fairness (GRU, real test set)")
    for suf, um in variants:
        Otr = module_onehot(G[tr]) if um else None
        Ova = module_onehot(G[va]) if um else None
        Ote = module_onehot(G[te]) if um else None
        runs = []
        for sd in seeds:
            mdl = train_gru(sc(X[tr], M[tr]), M[tr], y[tr], sc(X[va], M[va]), M[va], y[va], sd,
                            Str=Otr, Sva=Ova)
            runs.append(metrics(y[te], predict_proba(mdl, *test[:2], Ote), S[te], mod[te], mdl.threshold))
        s = summarise(runs); add("TRTR (all real)" + suf, len(tr), s)
        log(f"  {'TRTR (all real)' + suf:34s} auc={s['auc']:.3f} SPD={s['SPD']:+.3f} (within "
            f"{s['SPD_within']:+.3f}, between {s['SPD_between']:+.3f}) EOD={s['EOD']:+.3f}")
    sizes = trtr_n_sizes or sorted({len(v[0]) for v in synths.values()})
    for n in sizes:
        def real_n(sd, n=n):
            ix = train_test_split(tr, train_size=min(n, len(tr) - 2), random_state=1000 + sd,
                                  stratify=y[tr] * 2 + S[tr])[0]
            return X[ix], M[ix], y[ix], G[ix]
        for suf, um in variants:
            nm = f"TRTR-n (real n={n})" + suf
            add(nm, n, run_condition(nm, None, None, None, sc, test, seeds, log, real_n, use_mod=um))
    for name, (Xs, Ms, Ss, ys, Gs) in synths.items():
        for suf, um in variants:
            if um and Gs is None:
                continue
            nm = f"TSTR {name}" + suf
            add(nm, len(Xs), run_condition(nm, Xs, Ms, ys, sc, test, seeds, log, G=Gs, use_mod=um))
            if augment:
                def aug(sd, Xs=Xs, Ms=Ms, ys=ys, Gs=Gs):
                    n = len(Xs)
                    ix = train_test_split(tr, train_size=min(n, len(tr) - 2), random_state=1000 + sd,
                                          stratify=y[tr] * 2 + S[tr])[0]
                    return (np.concatenate([X[ix], Xs]), np.concatenate([M[ix], Ms]),
                            np.concatenate([y[ix], ys]),
                            None if Gs is None else np.concatenate([G[ix], Gs]))
                nm = f"AUG real-n + {name}" + suf
                add(nm, 2 * len(Xs), run_condition(nm, None, None, None, sc, test, seeds, log, aug, use_mod=um))
    uf = pd.DataFrame(rows)
    uf.to_csv(os.path.join(out_dir, "utility_fairness.csv"), index=False)

    dq = pd.DataFrame()
    if quality and synths:
        log("[eval] synthetic data quality (fidelity / fairness / privacy)")
        rng = np.random.default_rng(seed)
        q = {name: data_quality(name, d, tr, te, *v, sc, rng, log) for name, v in synths.items()}
        res["data_quality"] = q
        dq = pd.DataFrame([dict(dataset=k, **{kk: vv for kk, vv in v.items() if kk != "module_share"})
                           for k, v in q.items()])
        dq.to_csv(os.path.join(out_dir, "data_quality.csv"), index=False)
    res["real_reference"] = dict(label_SPD_train=spd(y[tr], S[tr]), pos_rate_train=float(y[tr].mean()),
                                 female_rate_train=float(S[tr].mean()),
                                 coupling_train=coupling(X[tr], M[tr]),
                                 module_only_auc_train=module_only_auc(S[tr], G[tr]),
                                 module_share_train={MODULES[g]: float((G[tr] == g).mean()) for g in range(len(MODULES))},
                                 split=dict(train=len(tr), val=len(va), test=len(te)))
    save_json(res, os.path.join(out_dir, "results_core.json"))
    figures(out_dir, d, tr, synths, uf)
    notes = [f"Real training data: n={len(tr)}, positive rate {y[tr].mean():.3f}, "
             f"label SPD {spd(y[tr], S[tr]):+.3f} (S=1 female).",
             "SPD = P(ŷ=1|S=0) − P(ŷ=1|S=1); EOD = TPR(S=0) − TPR(S=1). Target for both: 0.",
             "SPD within = test-size-weighted mean of the per-module SPD; SPD between = SPD − SPD within.",
             "'+mod' = the GRU also gets the module (one-hot) as a static input.",
             "TRTR-n uses the same number of real students as the synthetic set (fair size reference)."]
    write_report(out_dir, uf, dq, cohort, notes)
    log(f"[eval] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--synth", nargs="*", default=[], help="name=dir pairs")
    ap.add_argument("--cohort", default="active", choices=["active", "all"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--no_quality", action="store_true")
    ap.add_argument("--no_mod_variants", action="store_true")
    a = ap.parse_args()
    run(a.data_dir, a.out_dir, dict(s.split("=", 1) for s in a.synth), a.cohort,
        tuple(range(a.seeds)), not a.no_augment, not a.no_quality, mod_variants=not a.no_mod_variants)
