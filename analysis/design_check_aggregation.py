# -*- coding: utf-8 -*-
"""
design_check_aggregation.py -- daily vs weekly vs two-weekly vs monthly vs one total (design check)
Same information in every variant (the 30 % window: days 0 .. 7*n_weeks_keep-1, same 5 features, label,
students); only the bin length changes. Clicks are summed per bin, the assessment score is the mean of the scores
submitted in the bin. Check: the weekly variant must reproduce data/oulad_processed/X_seq.npy.
Model: eval_core.train_gru, 5 seeds, scored on the VALIDATION students (active cohort, frozen split).

python analysis/design_check_aggregation.py --raw <raw OULAD folder> --studentvle <studentVle.csv> \
       --processed <oulad_processed> --out <dir>
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

VARIANTS = (("daily", 1), ("weekly", 7), ("two-weekly", 14), ("monthly (4 weeks)", 28), ("whole window", 84))
ACTIVITY = {"homepage": 0, "subpage": 1, "oucontent": 2, "quiz": 3}     # feature order of the thesis


def key(df):
    return df["code_module"].astype(str) + "|" + df["code_presentation"].astype(str) + "|" + df["id_student"].astype(str)


def load_daily(raw, studentvle, keys):
    """day-level clicks (student index, day, feature, clicks) and assessment rows (student index, day, score)."""
    rd = lambda n: pd.read_csv(os.path.join(raw, n), na_values="?")
    idx = pd.Series(np.arange(len(keys)), index=keys)
    sv = pd.read_csv(studentvle, usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                     dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32",
                            "id_site": "int32", "date": "int32", "sum_click": "int32"})
    vle = pd.read_csv(os.path.join(raw, "vle.csv"), usecols=["id_site", "code_module", "code_presentation", "activity_type"],
                      dtype={"id_site": "int32", "code_module": "category", "code_presentation": "category", "activity_type": "category"})
    sv = sv.merge(vle, on=["code_module", "code_presentation", "id_site"], how="left")
    sv = sv[sv["activity_type"].isin(list(ACTIVITY)) & (sv["date"] >= 0)].copy()
    sv["k"] = key(sv)
    sv = sv[sv["k"].isin(idx.index)]
    clicks = (sv.groupby(["k", "date", "activity_type"], observed=True)["sum_click"].sum().reset_index())
    C = dict(si=idx.loc[clicks["k"]].values, day=clicks["date"].values.astype(int),
             f=clicks["activity_type"].astype(str).map(ACTIVITY).values.astype(int), v=clicks["sum_click"].values.astype(np.float64))
    assessments = rd("assessments.csv"); sa = rd("studentAssessment.csv")
    for c in ("score", "date_submitted"): sa[c] = pd.to_numeric(sa[c], errors="coerce")
    a = sa.merge(assessments[["id_assessment", "code_module", "code_presentation"]], on="id_assessment", how="left")
    a = a[(a["is_banked"] != 1) & a["date_submitted"].notna() & (a["date_submitted"] >= 0) & a["score"].notna()].copy()
    a["k"] = key(a); a = a[a["k"].isin(idx.index)]
    A = dict(si=idx.loc[a["k"]].values, day=a["date_submitted"].values.astype(int), v=a["score"].values.astype(np.float64))
    return C, A


def build(C, A, n_keep, b, T_days=84):
    """bins of b days over each student's window of 7*n_keep days."""
    N = len(n_keep); D = 7 * n_keep; T = int(np.ceil(T_days / b))
    X = np.zeros((N, T, 5), np.float64)
    ok = C["day"] < D[C["si"]]
    np.add.at(X, (C["si"][ok], C["day"][ok] // b, C["f"][ok]), C["v"][ok])
    ok = A["day"] < D[A["si"]]
    s = np.zeros((N, T)); n = np.zeros((N, T))
    np.add.at(s, (A["si"][ok], A["day"][ok] // b), A["v"][ok]); np.add.at(n, (A["si"][ok], A["day"][ok] // b), 1)
    X[..., 4] = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    M = (np.arange(T)[None, :] * b < D[:, None]).astype(np.int8)
    return X.astype(np.float32), M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--studentvle", required=True)
    ap.add_argument("--processed", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import eval_core as E, evaluate as V6
    from common import load_real, get_split, module_index, module_onehot
    log = open(os.path.join(a.out, "log.txt"), "w")
    def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()
    t0 = time.time()
    d = load_real(a.processed); tr, va, te = get_split(d, "active", 42)
    keys = np.load(os.path.join(a.processed, "student_keys.npy"), allow_pickle=True).astype(str)
    n_keep = d["static"]["n_weeks_keep"].values.astype(int)
    y, S = d["y"], d["S"]; mod = d["static"]["code_module"].values; G = module_index(mod)
    C, A = load_daily(a.raw, a.studentvle, keys)
    say(f"[build] daily data ready in {time.time() - t0:.0f}s; train {len(tr)} val {len(va)} (test not used)")
    rows, preds = [], {}
    for name, b in VARIANTS:
        X, M = build(C, A, n_keep, b)
        if b == 7:
            X0, M0 = d["X"], d["mask"]
            exact = X.shape == X0.shape and np.array_equal(M, M0) and np.array_equal(X, X0)
            close = X.shape == X0.shape and np.allclose(X, X0, atol=1e-4)
            say(f"[check] weekly rebuild vs oulad_processed/X_seq.npy: identical={exact}, equal to 1e-4={close}")
            if not close:
                raise SystemExit("weekly rebuild differs from the thesis data -> stop (plan)")
        sc = E.Scaler().fit(X[tr], M[tr])
        for suf, um in (("", False), (" +mod", True)):
            P, T_, runs = [], [], []
            for sd in range(a.seeds):
                inner = np.random.default_rng(sd).permutation(tr)
                ntv = int(0.15 * len(inner)); itv, itr = inner[:ntv], inner[ntv:]
                mdl = E.train_gru(sc(X[itr], M[itr]), M[itr], y[itr], sc(X[itv], M[itv]), M[itv], y[itv], sd,
                                  Str=module_onehot(G[itr]) if um else None, Sva=module_onehot(G[itv]) if um else None)
                pr = E.predict_proba(mdl, sc(X[va], M[va]), M[va], module_onehot(G[va]) if um else None)
                P.append(pr); T_.append(mdl.threshold)
                runs.append(V6.metrics6(y[va], pr, S[va], mod[va], G[va], mdl.threshold))
            s = E.summarise(runs)
            preds[name + suf] = (np.array(P), np.array(T_))
            row = dict(variant=name, bin_days=b, steps=int(X.shape[1]), mod=bool(um), auc=s["auc"], auc_sd=s["auc_sd"],
                       SPD_within=s["SPD_within"], EOD_within=s["EOD_within"], FPR_gap_within=s.get("FPR_gap_within", np.nan),
                       ABROCA_within=s.get("ABROCA_within", np.nan))
            rows.append(row)
            say(f"[{name}{suf}] bins of {b} d, {row['steps']} steps | AUC {row['auc']:.3f} +/- {row['auc_sd']:.3f} | "
                f"SPD within {row['SPD_within']:+.3f} TPR gap {row['EOD_within']:+.3f} FPR gap {row['FPR_gap_within']:+.3f} "
                f"({(time.time() - t0) / 60:.0f} min)")
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "aggregation_results.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "predictions.npz"), val_idx=va,
                        **{k.replace(" ", "_").replace("(", "").replace(")", ""): v[0] for k, v in preds.items()})
    boot = {}
    for suf in ("", " +mod"):
        for name, _ in VARIANTS:
            if name == "weekly":
                continue
            r = V6.bootstrap_diff(*preds["weekly" + suf], *preds[name + suf], y[va], S[va], mod[va], G[va], B=1000)
            boot[f"weekly{suf} minus {name}{suf}"] = r
            say(f"  [bootstrap] weekly{suf} - {name}{suf}: AUC {r['auc']['diff']:+.3f} [{r['auc']['lo']:+.3f},{r['auc']['hi']:+.3f}] "
                f"|SPD within| {r['absSPD_within']['diff']:+.3f} [{r['absSPD_within']['lo']:+.3f},{r['absSPD_within']['hi']:+.3f}] "
                f"|TPR gap| {r['absEOD_within']['diff']:+.3f} [{r['absEOD_within']['lo']:+.3f},{r['absEOD_within']['hi']:+.3f}]")
    json.dump(boot, open(os.path.join(a.out, "bootstrap.json"), "w"), indent=1, default=float)
    # decision rules (fixed in the plan)
    def verdict(r, smaller_better=False):
        lo, hi = r["lo"], r["hi"]
        if smaller_better:            # weekly - other of an absolute gap: below 0 = weekly fairer
            return "weekly fairer" if hi < 0 else ("other fairer" if lo > 0 else "as fair")
        return "weekly better" if lo > 0 else ("other better" if hi < 0 else "as good")
    m = boot["weekly minus monthly (4 weeks)"]
    main_ = df[~df["mod"]]
    best = main_.loc[main_["auc"].idxmax(), "variant"]
    dec = dict(R1_accuracy_weekly_vs_monthly=verdict(m["auc"]),
               R2_SPD_within_weekly_vs_monthly=verdict(m["absSPD_within"], True),
               R2_TPR_gap_weekly_vs_monthly=verdict(m["absEOD_within"], True),
               R3_highest_auc=best,
               R3_vs_weekly={k: verdict(v["auc"]) for k, v in boot.items() if "+mod" not in k})
    json.dump(dec, open(os.path.join(a.out, "decision.json"), "w"), indent=1)
    say(f"[decision] {dec}")
    say(f"[done] {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
