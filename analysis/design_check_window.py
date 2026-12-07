# -*- coding: utf-8 -*-
"""
design_check_window.py -- how much of the module must be observed? (design check, real students only)
Step 1 (build): rebuild the weekly panel for the first p = 10..60 % of every module presentation from the raw OULAD
files with the logic of src/preprocess_oulad.py (5 features, withdrawn_or_fail). Check: p = 30 % must reproduce
data/oulad_processed/X_seq.npy exactly.
Step 2 (evaluate): for each window, cohort = students still registered at that window's cutoff; frozen split ->
train / validation; eval_core.train_gru, 5 seeds; scored on VALIDATION students only (test set not used).

python analysis/design_check_window.py --raw <raw OULAD folder> --studentvle <studentVle.csv> \
       --processed <oulad_processed> --out <dir>
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

WINDOWS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
ACTIVITY_MAP = {"homepage_clicks": ["homepage"], "subpage_clicks": ["subpage"],
                "oucontent_clicks": ["oucontent"], "quiz_interactions": ["quiz"]}
CLICK_FEATURES = list(ACTIVITY_MAP)
FEATURES = CLICK_FEATURES + ["weekly_assessment_score"]


def key(df):
    return df["code_module"].astype(str) + "|" + df["code_presentation"].astype(str) + "|" + df["id_student"].astype(str)


def load_weekly(raw, studentvle_path):
    """all weeks (day >= 0) per student x week x feature, before any window cut."""
    rd = lambda n: pd.read_csv(os.path.join(raw, n), na_values="?")
    courses = rd("courses.csv").rename(columns={"module_presentation_length": "length"})
    info = rd("studentInfo.csv"); reg = rd("studentRegistration.csv")
    assessments = rd("assessments.csv"); sa = rd("studentAssessment.csv")
    for c in ("score", "date_submitted"): sa[c] = pd.to_numeric(sa[c], errors="coerce")
    sv = pd.read_csv(studentvle_path, usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                     dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32",
                            "id_site": "int32", "date": "int32", "sum_click": "int32"})
    vle = pd.read_csv(os.path.join(raw, "vle.csv"), usecols=["id_site", "code_module", "code_presentation", "activity_type"],
                      dtype={"id_site": "int32", "code_module": "category", "code_presentation": "category", "activity_type": "category"})
    sv = sv.merge(vle, on=["code_module", "code_presentation", "id_site"], how="left")
    t2f = {t: f for f, l in ACTIVITY_MAP.items() for t in l}
    sv = sv[sv["activity_type"].isin(list(t2f))].copy()
    sv["feature"] = sv["activity_type"].astype(str).map(t2f)
    sv["student_key"] = key(sv)
    sv = sv[sv["date"] >= 0]                                          # DROP_NEGATIVE_DAYS
    sv["week"] = (sv["date"] // 7).astype(int)
    clicks = sv.groupby(["student_key", "week", "feature"], observed=True)["sum_click"].sum().reset_index()
    clicks = clicks.pivot_table(index=["student_key", "week"], columns="feature", values="sum_click", fill_value=0).reset_index()
    ass = sa.merge(assessments[["id_assessment", "code_module", "code_presentation"]], on="id_assessment", how="left")
    ass = ass[ass["is_banked"] != 1]                                  # EXCLUDE_BANKED_ASSESS
    ass["student_key"] = key(ass)
    ass = ass[ass["date_submitted"].notna() & (ass["date_submitted"] >= 0) & ass["score"].notna()].copy()
    ass["week"] = (ass["date_submitted"] // 7).astype(int)
    aw = ass.groupby(["student_key", "week"], observed=True)["score"].mean().reset_index().rename(
        columns={"score": "weekly_assessment_score"})
    panel = clicks.merge(aw, on=["student_key", "week"], how="outer")
    for f in FEATURES:
        if f not in panel: panel[f] = 0.0
        panel[f] = panel[f].fillna(0.0)
    info["student_key"] = key(info); reg["student_key"] = key(reg)
    info = info.merge(courses[["code_module", "code_presentation", "length"]], on=["code_module", "code_presentation"], how="left")
    info = info.merge(reg[["student_key", "date_unregistration"]], on="student_key", how="left").drop_duplicates("student_key")
    return panel, info.set_index("student_key")


def build_window(panel, info, keys, p):
    length = info.loc[keys, "length"].values
    n_keep = np.ceil(p * length / 7).astype(int)
    cutoff = np.round(p * length).astype(int)
    T = int(n_keep.max())
    idx = pd.Series(np.arange(len(keys)), index=keys)
    pp = panel[panel["student_key"].isin(idx.index)]
    si = idx.loc[pp["student_key"]].values
    wk = pp["week"].values
    ok = wk < n_keep[si]
    X = np.zeros((len(keys), T, len(FEATURES)), np.float32)
    for j, f in enumerate(FEATURES):
        X[si[ok], wk[ok], j] = pp[f].values[ok].astype(np.float32)
    M = (np.arange(T)[None, :] < n_keep[:, None]).astype(np.int8)
    unreg = pd.to_numeric(info.loc[keys, "date_unregistration"], errors="coerce").values
    active = ~(~np.isnan(unreg) & (unreg < cutoff))
    return X, M, active, cutoff, n_keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--studentvle", required=True)
    ap.add_argument("--processed", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import eval_core as E, evaluate as V6
    from common import load_real, module_index, module_onehot, _fixed_split
    from sklearn.metrics import roc_auc_score
    log = open(os.path.join(a.out, "log.txt"), "w")
    def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()
    t0 = time.time()
    d = load_real(a.processed)
    keys = np.load(os.path.join(a.processed, "student_keys.npy"), allow_pickle=True).astype(str)
    panel, info = load_weekly(a.raw, a.studentvle)
    say(f"[build] raw panel ready in {time.time() - t0:.0f}s; students {len(keys)}")
    codes = _fixed_split(len(keys))["all"]                   # 1 train, 2 val, 3 test (frozen, grouped by person)
    y, S = d["y"], d["S"]
    G = module_index(d["static"]["code_module"].values); mod = d["static"]["code_module"].values
    rows, preds = [], {}
    act60 = build_window(panel, info, keys, 0.60)[2]
    for p in WINDOWS:
        X, M, active, cutoff, n_keep = build_window(panel, info, keys, p)
        if abs(p - 0.30) < 1e-9:
            X0 = np.load(os.path.join(a.processed, "X_seq.npy")); M0 = np.load(os.path.join(a.processed, "mask.npy"))
            same = X.shape == X0.shape and np.array_equal(X, X0) and np.array_equal(M, M0)
            say(f"[check] 30 % rebuild identical to oulad_processed/X_seq.npy and mask.npy: {same}")
            if not same:
                raise SystemExit("rebuild differs from the thesis data -> stop (plan: must reproduce exactly)")
        tr = np.where((codes == 1) & active)[0]; va = np.where((codes == 2) & active)[0]
        vb = np.where((codes == 2) & act60)[0]               # view B: fixed cohort (registered at 60 %)
        gone = ((codes == 2) & (y == 1) & ~active).sum() / ((codes == 2) & (y == 1)).sum()
        sc = E.Scaler().fit(X[tr], M[tr])
        for suf, um in (("", False), (" +mod", True)):
            P, runs, T_ = [], [], []
            for sd in range(a.seeds):
                inner = np.random.default_rng(sd).permutation(tr)
                ntv = int(0.15 * len(inner)); itv, itr = inner[:ntv], inner[ntv:]
                mdl = E.train_gru(sc(X[itr], M[itr]), M[itr], y[itr], sc(X[itv], M[itv]), M[itv], y[itv], sd,
                                  Str=module_onehot(G[itr]) if um else None, Sva=module_onehot(G[itv]) if um else None)
                pr = E.predict_proba(mdl, sc(X, M), M, module_onehot(G) if um else None)
                P.append(pr); T_.append(mdl.threshold)
                runs.append(V6.metrics6(y[va], pr[va], S[va], mod[va], G[va], mdl.threshold))
            s = E.summarise(runs)
            P = np.array(P); preds[f"p{int(p * 100)}{suf}"] = (P, np.array(T_))
            aucB = [roc_auc_score(y[vb], pr[vb]) for pr in P]
            row = dict(window=f"{int(p * 100)} %", mod=bool(um), weeks_min=int(n_keep.min()), weeks_max=int(n_keep.max()),
                       n_train=len(tr), n_val=len(va), at_risk_val=float(y[va].mean()), at_risk_already_gone=float(gone),
                       auc=s["auc"], auc_sd=s.get("auc_sd", np.nan), SPD_within=s["SPD_within"], EOD_within=s["EOD_within"],
                       FPR_gap_within=s.get("FPR_gap_within", np.nan), ABROCA_within=s.get("ABROCA_within", np.nan),
                       auc_fixed_cohort=float(np.mean(aucB)), n_fixed_cohort=len(vb))
            rows.append(row)
            say(f"[{int(p*100):2d} %{suf:5s}] weeks {row['weeks_min']}-{row['weeks_max']} train {len(tr)} val {len(va)} "
                f"at-risk already gone {gone:.2f} | AUC {row['auc']:.3f} | fixed cohort AUC {row['auc_fixed_cohort']:.3f} "
                f"| SPD within {row['SPD_within']:+.3f} TPR gap {row['EOD_within']:+.3f}  ({(time.time()-t0)/60:.0f} min)")
            np.save(os.path.join(a.out, f"val_idx_p{int(p*100)}.npy"), va)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "window_results.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "predictions.npz"), **{k: v[0] for k, v in preds.items()},
                        val_fixed_cohort=vb, y=y)
    # bootstrap 95 % CI of the AUC per window (view A) and paired differences on the fixed cohort (view B)
    rng = np.random.default_rng(0); B = 1000; ci = {}
    for suf in ("", " +mod"):
        for p in WINDOWS:
            k = f"p{int(p*100)}{suf}"; va = np.load(os.path.join(a.out, f"val_idx_p{int(p*100)}.npy"))
            pm = preds[k][0].mean(0)
            bs = [roc_auc_score(y[i], pm[i]) for i in (rng.choice(va, len(va)) for _ in range(B))]
            ci[k] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        base = preds[f"p30{suf}"][0].mean(0)
        for p in WINDOWS:
            k = f"p{int(p*100)}{suf}"; pm = preds[k][0].mean(0)
            diffs = []
            for _ in range(B):
                i = rng.choice(vb, len(vb))
                diffs.append(roc_auc_score(y[i], pm[i]) - roc_auc_score(y[i], base[i]))
            ci[k + " minus p30 (fixed cohort)"] = (float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    json.dump(ci, open(os.path.join(a.out, "bootstrap.json"), "w"), indent=1)
    # decision rules (fixed in the plan)
    main_ = df[~df["mod"]].reset_index(drop=True)
    best = main_["auc"].max()
    c1 = main_.loc[main_["auc"] >= best - 0.01, "window"].iloc[0]
    gains = main_["auc"].diff().shift(-1)
    c2_rows = main_.loc[gains < 0.01, "window"]
    c2 = c2_rows.iloc[0] if len(c2_rows) else "none"
    dec = dict(best_auc=float(best), best_window=main_.loc[main_["auc"].idxmax(), "window"], C1_earliest_near_best=c1,
               C2_diminishing_returns=c2, supported_30=bool(c1 == "30 %"))
    json.dump(dec, open(os.path.join(a.out, "decision.json"), "w"), indent=1)
    say(f"[decision] {dec}")
    say(f"[done] {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
