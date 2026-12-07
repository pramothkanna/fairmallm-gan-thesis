# -*- coding: utf-8 -*-
"""
postprocess.py -- post-generation stage of FairMALLM-GAN (CPU)
===============================================================
Turns a pool of generated students into the released data set (steps 1 and 3; step 2 is optional).
Every step uses REAL TRAINING students only (never validation or test students).

 1. Temporal calibration (quantile mapping, Maraun 2013; Cannon et al. 2015)
    The LLM is good at the ORDER of things (which student is more active, in which weeks, together with
    which activity) but its values are off (quiz counts too large, scores too low, BBB/GGG click too little).
    Per module x week x feature the synthetic values are replaced by the real value of the same rank:
      * clicks (hp, sp, oc): full mapping including the share of zero weeks; ties inside the zero block are
        broken by the student's engagement in that week and overall (the most engaged inactive students
        become active first)
      * quiz (qz) and score (sc): the activity calendar (which weeks are non-zero) is kept exactly as generated
        (it follows the plan of a real student); only the non-zero values are mapped.
    The rank structure (temporal order, persistence, cross-feature coupling) still comes from the LLM.

 2. (optional, off in the released sets) Realism-weighted draw (discriminator rejection sampling,
    Azadi et al. 2019). A logistic discriminator (temporal summaries + weekly values + activity pattern +
    weeks since the last click + module + label) separates real training students from the calibrated pool;
    out-of-fold density ratios r = p/(1-p) are used to draw students inside each module x gender x label cell
    with probability proportional to r**beta. After step 1 the ratios are narrow (5-95 % range about 0.6-1.7)
    and the gain was small in the development test (D1 0.52 -> 0.49), so the pool is kept for step 3.

 3. Fairness-guided selection (data reweighing with influence functions, Koh & Liang 2017; Li & Liu 2022)
    A logistic surrogate of the early-warning model (temporal summaries + weekly values) is trained on the
    candidate students. For every candidate, the influence function estimates how removing it would change
      F = within-module gap of the surrogate's scores on REAL training students:
          size-weighted mean over modules of [ mean score(men) - mean score(women) ] among at-risk students
          (equal opportunity) + the same over all students (statistical parity)
      L = log-loss of the surrogate on REAL training students (utility).
    Students whose removal moves F towards 0 WITHOUT raising L are removed, in several rounds, proportionally
    in every module x gender x label cell (cell composition, label parity and gender mix stay unchanged).
    The surrogate never sees gender; gender is only used to measure the gap on real training students.

Usage:
  python postprocess.py --data_dir <oulad_processed> --pool name=<run dir> [name=<run dir> ...] \
      --out_dir <dir> --n 2000 [--fair_keep 0.7] [--spd_weight 1] [--lam 0.01] [--no_calib] [--no_fair]
      [--realism --beta 1.0] [--n_real 0]
Settings are chosen by analysis/tune_postprocess.py (real training students only).
--n_real k uses only the stratified pool of k real training students (src/real_pool.py), the same pool
the generator saw (data-scarce setting, v7).
Writes synth_X_seq.npy, synth_mask.npy, synth_S_gender.npy, synth_y.npy, synth_module.npy,
synth_source.npy (pool index), postprocess_log.json.
"""
import argparse, json, os, time
import numpy as np
from scipy.special import expit
from common import (MODULES, load_real, get_split, build_matrix, module_index, module_onehot, save_json)
from real_pool import scarce_pool, POOL_SEED


# =============================================================================
# 1. temporal calibration
# =============================================================================
def _engagement(X, M):
    L = np.log1p(np.clip(X, 0, None)) * M[:, :, None]
    z = (L - L.mean((0, 1))) / (L.std((0, 1)) + 1e-9)
    week = z.sum(2)
    stud = (week * M).sum(1) / np.maximum(M.sum(1), 1)
    return week + 0.5 * stud[:, None]


def calibrate(Xs, Ms, Gs, Xr, Mr, Gr, click_feats=(0, 1, 2), value_feats=(3, 4), min_n=10, seed=0):
    rng = np.random.default_rng(seed)
    Xo = Xs.astype(np.float64).copy()
    eng = _engagement(Xs, Ms) + 1e-6 * rng.random(Ms.shape)
    for g in np.unique(Gs):
        ks, kr = np.where(Gs == g)[0], np.where(Gr == g)[0]
        for w in range(Xs.shape[1]):
            s_idx = ks[Ms[ks, w] == 1]; r_idx = kr[Mr[kr, w] == 1]
            if len(s_idx) < min_n or len(r_idx) < min_n:
                continue
            for f in click_feats:
                v = Xs[s_idx, w, f]
                order = np.lexsort((eng[s_idx, w], v))
                u = np.empty(len(v)); u[order] = (np.arange(len(v)) + 0.5) / len(v)
                Xo[s_idx, w, f] = np.quantile(Xr[r_idx, w, f], u, method="inverted_cdf")
            for f in value_feats:
                v = Xs[s_idx, w, f]; nz = v > 0
                rv = Xr[r_idx, w, f]; rv = rv[rv > 0]
                if nz.sum() < 3 or len(rv) < min_n:
                    continue
                order = np.lexsort((eng[s_idx[nz], w], v[nz]))
                u = np.empty(nz.sum()); u[order] = (np.arange(nz.sum()) + 0.5) / nz.sum()
                Xo[s_idx[nz], w, f] = np.quantile(rv, u, method="inverted_cdf")
    return Xo.astype(np.float32)


# =============================================================================
# shared features
# =============================================================================
def seq_features(X, M):
    """31 temporal summaries + 60 weekly log values (padded week = 0)."""
    W = (np.log1p(np.clip(X, 0, None)) * M[:, :, None]).reshape(len(X), -1)
    return np.column_stack([build_matrix(X, M), W]).astype(np.float64)


def dyn_features(X, M):
    """seq_features + weekly activity indicators (60) + weeks since the last click at the cutoff:
    used by the realism discriminator so that it also looks at the activity pattern and drop-out timing."""
    A = ((X > 0) * M[:, :, None]).reshape(len(X), -1)
    act = X[:, :, :3].sum(2) > 0
    L = M.sum(1).astype(int)
    last = np.array([(np.where(act[i, :L[i]])[0].max() if act[i, :L[i]].any() else -1) for i in range(len(X))])
    return np.column_stack([seq_features(X, M), A, L - 1 - last]).astype(np.float64)


class _Std:
    def fit(self, A):
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9; return self
    def __call__(self, A):
        return np.column_stack([(A - self.mu) / self.sd, np.ones(len(A))])


def _fit_lr(Z, y, w, lam=1e-2, iters=60):
    """weighted L2 logistic regression by Newton steps (Z has a bias column)."""
    th = np.zeros(Z.shape[1]); n = w.sum()
    for _ in range(iters):
        p = expit(Z @ th)
        g = Z.T @ (w * (p - y)) / n + lam * th
        H = (Z * (w * p * (1 - p))[:, None]).T @ Z / n + lam * np.eye(len(th))
        step = np.linalg.solve(H, g); th -= step
        if np.abs(step).max() < 1e-8:
            break
    return th, H


# =============================================================================
# 2. realism-weighted selection
# =============================================================================
def matched_real_sample(Gr, yr, Gs, ys, rng, factor=1.0):
    idx = []
    for g in np.unique(Gs):
        for yy in (0, 1):
            k = int(round(factor * ((Gs == g) & (ys == yy)).sum()))
            pool = np.where((Gr == g) & (yr == yy))[0]
            if k and len(pool):
                idx += list(rng.choice(pool, k, replace=len(pool) < k))
    return np.array(idx)


def realism_ratio(Fs, Gs, ys, Fr, Gr, yr, folds=5, seed=0, lam=1e-2):
    """out-of-fold density ratio p/(1-p) of a logistic discriminator real vs synthetic
    (features + module one-hot + label, so the ratio compares students of the same module and label)."""
    rng = np.random.default_rng(seed)
    ri = matched_real_sample(Gr, yr, Gs, ys, rng)
    A_s = np.column_stack([Fs, module_onehot(Gs), ys]); A_r = np.column_stack([Fr[ri], module_onehot(Gr[ri]), yr[ri]])
    std = _Std().fit(np.vstack([A_s, A_r]))
    Zs, Zr = std(A_s), std(A_r)
    fs = rng.integers(0, folds, len(Zs)); fr = rng.integers(0, folds, len(Zr))
    logit = np.zeros(len(Zs))
    for k in range(folds):
        Z = np.vstack([Zr[fr != k], Zs[fs != k]]); lab = np.r_[np.ones((fr != k).sum()), np.zeros((fs != k).sum())]
        th, _ = _fit_lr(Z, lab, np.ones(len(lab)), lam)
        logit[fs == k] = Zs[fs == k] @ th
    # prior correction: classes are balanced by construction (same size), so p/(1-p) = exp(logit)
    return np.exp(np.clip(logit, -8, 8))


def weighted_draw(cand, w, k, rng):
    """k items from cand without replacement, probability proportional to w (Efraimidis-Spirakis)."""
    if k >= len(cand):
        return cand
    keys = np.log(rng.random(len(cand))) / np.maximum(w, 1e-12)
    return cand[np.argsort(-keys)[:k]]


def cell_targets(cells, n):
    """targets per cell proportional to the cell shares of the pool (largest remainder)."""
    cs, cnt = np.unique(cells, return_counts=True)
    raw = cnt / cnt.sum() * n; base = np.floor(raw).astype(int)
    rest = n - base.sum()
    base[np.argsort(-(raw - base))[:rest]] += 1
    return dict(zip(cs.tolist(), base.tolist()))


# =============================================================================
# 3. fairness-guided selection
# =============================================================================
def _gap(th, Zr, yr, Sr, Gr, at_risk_only):
    p = expit(Zr @ th); dp = p * (1 - p)
    F, gF, W = 0.0, np.zeros_like(th), 0.0
    for g in np.unique(Gr):
        base = (Gr == g) & ((yr == 1) if at_risk_only else True)
        a, b = base & (Sr == 0), base & (Sr == 1)
        if a.sum() < 5 or b.sum() < 5:
            continue
        wg = base.sum()
        F += wg * (p[a].mean() - p[b].mean())
        gF += wg * ((Zr[a] * dp[a][:, None]).mean(0) - (Zr[b] * dp[b][:, None]).mean(0))
        W += wg
    return F / W, gF / W


def fair_select(Fs, ys, cells, Fr, yr, Sr, Gr, n_keep, rounds=8, lam=1e-2, spd_weight=1.0, util_tol=0.0,
                verbose=None):
    """Influence-guided removal down to n_keep rows (see module docstring). Returns keep mask + history.
    Each round removes about (rows left - n_keep) / (rounds left) students, proportionally in every cell:
      a) fairness part: students with the most helpful influence on the gap F (and no harm to the real
         log-loss), but only until the predicted change reaches 90 % of |F| -- no overshoot past zero;
      b) the rest of the round's quota: students whose removal is predicted to lower the real log-loss
         most while hardly moving F (|dF| below the median of the cell) -- i.e. low-quality students."""
    std = _Std().fit(Fr)
    Zs, Zr = std(Fs), std(Fr)
    n = len(ys); keep = np.ones(n, bool); hist = []
    yf, yrf = ys.astype(float), yr.astype(float)

    def state():
        th, H = _fit_lr(Zs, yf, keep.astype(float), lam)
        F1, g1 = _gap(th, Zr, yr, Sr, Gr, True)
        F2, g2 = _gap(th, Zr, yr, Sr, Gr, False)
        p = expit(Zr @ th)
        L = float(-np.mean(yrf * np.log(p + 1e-12) + (1 - yrf) * np.log(1 - p + 1e-12)))
        return th, H, F1, F2, g1, g2, p, L

    for r in range(rounds):
        th, H, F1, F2, g1, g2, p, L = state()
        F, gF = F1 + spd_weight * F2, g1 + spd_weight * g2
        gL = Zr.T @ (p - yrf) / len(yrf)
        ps = expit(Zs @ th); gl = Zs * (ps - yf)[:, None]
        Hinv = np.linalg.inv(H); m = keep.sum()
        dF = gl @ (Hinv @ gF) / m                      # predicted change of F if the row is removed
        dL = gl @ (Hinv @ gL) / m                      # predicted change of the real log-loss
        hist.append(dict(round=r, kept=int(m), gap_EO=F1, gap_SP=F2, gap_obj=F, real_logloss=L))
        if verbose: verbose(f"  [fair] round {r}: kept {m}  gap EO {F1:+.4f}  gap SP {F2:+.4f}  real log-loss {L:.4f}")
        n_rm = int(round((m - n_keep) / (rounds - r)))
        if n_rm <= 0:
            continue
        rm = []
        budget = 0.9 * abs(F)                          # how far F may move towards 0 in this round
        for c in np.unique(cells):
            q = int(round(n_rm * ((cells == c) & keep).sum() / m))
            if q <= 0:
                continue
            cand = np.where((cells == c) & keep & (dL <= util_tol))[0]
            share = ((cells == c) & keep).sum() / m
            # a) fairness part (moves F towards 0, cumulative change capped by this cell's share of the budget)
            helpful = cand[np.sign(F) * dF[cand] < 0]
            helpful = helpful[np.argsort(np.sign(F) * dF[helpful])]
            cum = np.cumsum(np.abs(dF[helpful]))
            fair_part = helpful[cum <= budget * share][:q]
            # b) utility part: lowest predicted log-loss after removal, small effect on F
            rest = np.setdiff1d(cand, fair_part)
            if len(rest) and q > len(fair_part):
                small = rest[np.abs(dF[rest]) <= np.median(np.abs(dF[rest]))]
                util_part = small[np.argsort(dL[small])][: q - len(fair_part)]
            else:
                util_part = np.array([], int)
            rm += list(fair_part) + list(util_part)
        keep[np.array(rm, int)] = False
    th, H, F1, F2, g1, g2, p, L = state()
    hist.append(dict(round=rounds, kept=int(keep.sum()), gap_EO=F1, gap_SP=F2, gap_obj=F1 + spd_weight * F2,
                     real_logloss=L))
    if verbose: verbose(f"  [fair] final: kept {keep.sum()}  gap EO {F1:+.4f}  gap SP {F2:+.4f}  real log-loss {L:.4f}")
    return keep, hist


# =============================================================================
# driver
# =============================================================================
def load_pool(dirs):
    parts = []
    for name, p in dirs.items():
        X = np.load(f"{p}/synth_X_seq.npy").astype(np.float32); M = np.load(f"{p}/synth_mask.npy").astype(np.int8)
        S = np.load(f"{p}/synth_S_gender.npy").astype(np.int8); y = np.load(f"{p}/synth_y.npy").astype(np.int8)
        G = np.load(f"{p}/synth_module.npy").astype(np.int8)
        parts.append((name, X, M, S, y, G))
    cat = lambda i: np.concatenate([q[i] for q in parts])
    src = np.concatenate([np.full(len(q[1]), j) for j, q in enumerate(parts)])
    return cat(1), cat(2), cat(3), cat(4), cat(5), src, [q[0] for q in parts]


def postprocess(d, tr, X, M, S, y, G, n, calib=True, realism=False, fair=True, beta=1.0, fair_keep=0.5,
                spd_weight=1.0, lam=1e-2, seed=0, log=print):
    """returns index into the pool (selected rows) and the (calibrated) X of the pool + diagnostics."""
    rng = np.random.default_rng(seed)
    Xr, Mr, yr, Sr, Gr = d["X"][tr], d["mask"][tr], d["y"][tr], d["S"][tr], d["G"][tr]
    info = dict(pool=int(len(y)), n=int(n), calib=calib, realism=realism, fair=fair, beta=beta,
                fair_keep=fair_keep, spd_weight=spd_weight, lam=lam, seed=seed)
    Xc = calibrate(X, M, G, Xr, Mr, Gr, seed=seed) if calib else X.copy()
    cells = G.astype(int) * 4 + S.astype(int) * 2 + y.astype(int)
    Fs, Fr = seq_features(Xc, M), seq_features(Xr, Mr)
    Ds, Dr = (dyn_features(Xc, M), dyn_features(Xr, Mr)) if realism else (None, None)
    # stage sizes: realism draw -> n / fair_keep candidates -> fairness removal -> n
    n_cand = min(len(y), int(round(n / fair_keep))) if fair else n
    idx = np.arange(len(y))
    if realism:
        r = realism_ratio(Ds, G, y, Dr, Gr, yr, seed=seed)
        info["ratio_quantiles"] = np.quantile(r, [.05, .25, .5, .75, .95]).round(3).tolist()
        sel = []
        for c, k in cell_targets(cells, n_cand).items():
            cand = np.where(cells == c)[0]
            sel += list(weighted_draw(cand, r[cand] ** beta, k, rng))
        idx = np.sort(np.array(sel))
    elif n_cand < len(y):
        sel = []
        for c, k in cell_targets(cells, n_cand).items():
            cand = np.where(cells == c)[0]; sel += list(rng.choice(cand, min(k, len(cand)), replace=False))
        idx = np.sort(np.array(sel))
    if fair:
        keep, hist = fair_select(Fs[idx], y[idx], cells[idx], Fr, yr, Sr, Gr, n, spd_weight=spd_weight,
                                 lam=lam, verbose=log)
        info["fair_history"] = hist
        removed = idx[~keep]
        idx = idx[keep]
        # exact size (per-cell rounding): trim at random / put back the last-removed rows at random
        if len(idx) > n:
            tg = cell_targets(cells[idx], n); out = []
            for c, k in tg.items():
                cand = idx[cells[idx] == c]; out += list(rng.choice(cand, k, replace=False))
            idx = np.sort(np.array(out))
        elif len(idx) < n:
            back = rng.choice(removed, n - len(idx), replace=False)
            idx = np.sort(np.r_[idx, back])
    info["selected"] = int(len(idx))
    return idx, Xc, info


def write_long_csv(out_dir):
    """synthetic_weekly_long.csv: one row per student and week (student, module, gender, at_risk, week, features)."""
    import pandas as pd
    from common import FEATURES
    X = np.load(os.path.join(out_dir, "synth_X_seq.npy")); M = np.load(os.path.join(out_dir, "synth_mask.npy"))
    S = np.load(os.path.join(out_dir, "synth_S_gender.npy")); y = np.load(os.path.join(out_dir, "synth_y.npy"))
    G = np.load(os.path.join(out_dir, "synth_module.npy"))
    rows = []
    for i in range(len(X)):
        for w in range(int(M[i].sum())):
            rows.append([f"syn_{i:05d}", MODULES[int(G[i])], "F" if S[i] == 1 else "M", int(y[i]), w + 1,
                         *[int(round(float(v))) for v in X[i, w]]])
    pd.DataFrame(rows, columns=["student", "module", "gender", "at_risk", "week", *FEATURES]).to_csv(
        os.path.join(out_dir, "synthetic_weekly_long.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pool", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--fair_keep", type=float, default=0.5); ap.add_argument("--spd_weight", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1e-2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_calib", action="store_true"); ap.add_argument("--realism", action="store_true",
                    help="optional realism-weighted draw before the fairness step (off in the released sets)")
    ap.add_argument("--no_fair", action="store_true")
    ap.add_argument("--n_real", type=int, default=0, help="v7: use only this stratified pool of real training "
                    "students (src/real_pool.py) for calibration and selection; 0 = all")
    a = ap.parse_args()
    t0 = time.time()
    d = load_real(a.data_dir); tr, _, _ = get_split(d, "active", 42)
    if a.n_real:
        tr = scarce_pool(d, tr, a.n_real, POOL_SEED)
    d["G"] = module_index(d["static"]["code_module"].values)
    X, M, S, y, G, src, names = load_pool(dict(s.split("=", 1) for s in a.pool))
    os.makedirs(a.out_dir, exist_ok=True)
    idx, Xc, info = postprocess(d, tr, X, M, S, y, G, a.n, not a.no_calib, a.realism, not a.no_fair,
                                a.beta, a.fair_keep, a.spd_weight, a.lam, a.seed)
    for nm, arr in (("synth_X_seq", Xc[idx]), ("synth_mask", M[idx]), ("synth_S_gender", S[idx]),
                    ("synth_y", y[idx]), ("synth_module", G[idx]), ("synth_source", src[idx])):
        np.save(os.path.join(a.out_dir, nm + ".npy"), arr)
    info.update(n_real=int(len(tr)), pool_sources=names, minutes=(time.time() - t0) / 60,
                source_share={nm: float((src[idx] == j).mean()) for j, nm in enumerate(names)})
    save_json(info, os.path.join(a.out_dir, "postprocess_log.json"))
    write_long_csv(a.out_dir)
    print(json.dumps({k: v for k, v in info.items() if k != "fair_history"}, indent=1))


if __name__ == "__main__":
    main()
