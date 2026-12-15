# -*- coding: utf-8 -*-
"""
Checks of the data-scarce pool and of the frozen split (needs the processed OULAD data).
python tests/test_real_pool.py <oulad_processed>
  1. the pool has exactly n students, all from the frozen TRAINING split (none from validation or test)
  2. every module x gender x outcome cell of the training data is in the pool, shares stay close
  3. the pool is deterministic (same n -> same students in every script)
  4. the 500 and 1,000 pools are both fixed
  5. the generator uses the frozen split for ANY generation seed
  6. CTGAN batch size rule fits small pools
"""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from common import load_real, get_split
from real_pool import scarce_pool, cells_of


def main(data_dir):
    d = load_real(data_dir)
    tr, va, te = get_split(d, "active", 42)
    ok = 0
    for n in (500, 1000):
        p = scarce_pool(d, tr, n)
        assert len(p) == n and len(np.unique(p)) == n, "1: size"
        assert np.isin(p, tr).all() and not np.isin(p, va).any() and not np.isin(p, te).any(), "1: split"
        ct, cp = cells_of(d, tr), cells_of(d, p)
        assert set(np.unique(ct)) == set(np.unique(cp)), "2: cells"
        share_t = np.bincount(ct, minlength=28) / len(ct); share_p = np.bincount(cp, minlength=28) / len(cp)
        assert np.abs(share_t - share_p).max() < 0.01, ("2: shares", np.abs(share_t - share_p).max())
        assert abs(d["S"][p].mean() - d["S"][tr].mean()) < 0.01 and abs(d["y"][p].mean() - d["y"][tr].mean()) < 0.01
        assert (scarce_pool(d, tr, n) == p).all(), "3: deterministic"
        ok += 3
    assert scarce_pool(d, tr, 0).size == len(tr), "0 = all"; ok += 1
    # 5. split fix
    import fair_mallm_gan as G
    for seed in (42, 43):
        cfg = G.Config(DATA_DIR=data_dir, OUT_DIR=tempfile.mkdtemp(), backend="mock", seed=seed).resolve()
        G.set_week_order(cfg.activity_first)
        ctx = G.build_context(cfg)
        assert len(ctx["tr"]) == len(tr) and (np.sort(ctx["tr"]) == np.sort(tr)).all(), f"5: seed {seed}"
    ok += 1
    cfg = G.Config(DATA_DIR=data_dir, OUT_DIR=tempfile.mkdtemp(), backend="mock", seed=43, n_real=500).resolve()
    ctx = G.build_context(cfg)
    assert (np.sort(ctx["tr"]) == scarce_pool(d, tr, 500)).all(), "5: pool in generator"; ok += 1
    # 6. CTGAN batch size rule (batch <= rows, multiple of pac=10)
    for rows in (500, 1000, 18166, 253):
        bs = int(min(500, (rows // 10) * 10)); assert bs <= rows and bs % 10 == 0
    ok += 1
    print(f"all {ok} checks passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", "Dataset", "oulad_processed"))
