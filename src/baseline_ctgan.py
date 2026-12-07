# -*- coding: utf-8 -*-
"""
baseline_ctgan.py -- CTGAN baseline for RQ3 (non-LLM, non-sequential)
=====================================================================
As in the proposal (Section 3.3): the weekly data are FLATTENED to one static row per student
(5 features x 12 weeks = 60 columns) plus gender, label and number of real weeks. CTGAN (Xu et al., 2019)
is trained on the training cohort; the sampled rows are reshaped back to (N, 12, 5) so they are evaluated
with exactly the same GRU protocol as the LLM generators. Counts are log1p-transformed before CTGAN.
  --with_module : the module as a further discrete column (CTGAN + module, compared from v6.1 on)
  --n_real k    : train on the stratified real pool of src/real_pool.py (data-scarce setting, v7)

Usage:
  python baseline_ctgan.py --data_dir <oulad_processed> --out_dir <folder> \
         [--n_synthetic 2000] [--epochs 300] [--with_module] [--n_real 0]
Writes synth_X_seq.npy, synth_mask.npy, synth_S_gender.npy, synth_y.npy, (synth_module.npy),
       synthetic_weekly_long.csv, final_check.json
"""
import argparse, os, time
import numpy as np
import pandas as pd
from common import (FEATURES, TAGS, SCORE_IDX, T_WEEKS, MODULES, load_real, get_split, spd,
                    save_json, module_index)
from real_pool import scarce_pool, POOL_SEED


def to_wide(X, M, S, y, G=None):
    cols = {f"{TAGS[f]}_w{w}": np.log1p(X[:, w, f]) for f in range(len(TAGS)) for w in range(T_WEEKS)}
    df = pd.DataFrame(cols)
    df["S"] = S.astype(str); df["Y"] = y.astype(str); df["W"] = M.sum(1).astype(int).astype(str)
    if G is not None:
        df["G"] = [MODULES[g] for g in G]
    return df


def from_wide(df, clip_max):
    n = len(df)
    W = df["W"].astype(int).clip(1, T_WEEKS).values
    M = (np.arange(T_WEEKS)[None, :] < W[:, None]).astype(np.int8)
    X = np.zeros((n, T_WEEKS, len(TAGS)), np.float32)
    for f in range(len(TAGS)):
        for w in range(T_WEEKS):
            X[:, w, f] = np.round(np.expm1(np.clip(df[f"{TAGS[f]}_w{w}"].values, 0, None)))
    X = np.minimum(X, clip_max[None, None, :])
    X[:, :, SCORE_IDX] = np.minimum(X[:, :, SCORE_IDX], 100)
    X *= M[:, :, None]
    return X, M, df["S"].astype(int).values.astype(np.int8), df["Y"].astype(int).values.astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cohort", default="active")
    ap.add_argument("--n_synthetic", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--n_train", type=int, default=0, help="0 = all training students; "
                    "e.g. 1000 for a data-scarce variant")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with_module", action="store_true", help="v6.1: module as a discrete column")
    ap.add_argument("--n_real", type=int, default=0, help="v7: train on the stratified real pool of "
                    "src/real_pool.py (the same students as the v7 LLM run); 0 = all")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    from ctgan import CTGAN
    import torch
    np.random.seed(a.seed); torch.manual_seed(a.seed)

    d = load_real(a.data_dir)
    tr, _, _ = get_split(d, a.cohort, 42)          # frozen split (v7: independent of --seed)
    if a.n_real:
        tr = scarce_pool(d, tr, a.n_real, POOL_SEED)
    elif a.n_train and a.n_train < len(tr):
        tr = np.random.default_rng(a.seed).choice(tr, a.n_train, replace=False)
    G = module_index(d["static"]["code_module"].values) if a.with_module else None
    df = to_wide(d["X"][tr], d["mask"][tr], d["S"][tr], d["y"][tr], None if G is None else G[tr])
    t0 = time.time()
    bs = int(min(500, (len(df) // 10) * 10))       # CTGAN needs batch_size <= rows and a multiple of pac=10
    model = CTGAN(epochs=a.epochs, batch_size=bs, verbose=False, cuda=torch.cuda.is_available())
    model.fit(df, discrete_columns=["S", "Y", "W"] + (["G"] if a.with_module else []))
    print(f"[ctgan] trained on {len(df)} rows in {(time.time()-t0)/60:.1f} min")
    syn = model.sample(a.n_synthetic)
    clip_max = d["X"][tr].reshape(-1, len(TAGS)).max(0)
    X, M, S, y = from_wide(syn, clip_max)
    arrs = [("synth_X_seq", X), ("synth_mask", M), ("synth_S_gender", S), ("synth_y", y)]
    if a.with_module:
        arrs.append(("synth_module", module_index(syn["G"].values)))
    for n, arr in arrs:
        np.save(os.path.join(a.out_dir, f"{n}.npy"), arr)
    rows = [dict(synth_id=i, week=w, S_gender=int(S[i]), label=int(y[i]),
                 **{f: float(X[i, w, j]) for j, f in enumerate(FEATURES)})
            for i in range(len(X)) for w in range(int(M[i].sum()))]
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "synthetic_weekly_long.csv"), index=False)
    save_json(dict(mode="ctgan_module" if a.with_module else "ctgan", cohort=a.cohort, n=len(X), n_train=len(tr),
                   n_real_pool=a.n_real, batch_size=bs, epochs=a.epochs,
                   label_SPD_synth=spd(y, S), female_rate=float(S.mean()), pos_rate=float(y.mean()),
                   minutes=(time.time() - t0) / 60),
              os.path.join(a.out_dir, "final_check.json"))
    print(f"[ctgan] saved {len(X)} synthetic students -> {a.out_dir}")


if __name__ == "__main__":
    main()
