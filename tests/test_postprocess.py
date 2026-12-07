"""
CPU tests of the post-generation stage on random data (no OULAD needed):
calibration keeps the quiz/score calendar and each student's rank, reproduces the real marginal,
and the selection keeps the module x gender x label composition.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from postprocess import calibrate, cell_targets, weighted_draw, fair_select, seq_features

rng = np.random.default_rng(0)
N, T, F = 600, 12, 5
def fake(n, scale):
    X = rng.poisson(scale, (n, T, F)).astype(np.float32) * (rng.random((n, T, F)) < 0.6)
    X[:, :, 4] = np.where(rng.random((n, T)) < 0.2, rng.integers(1, 101, (n, T)), 0)
    M = np.ones((n, T), np.int8); M[: n // 3, -1] = 0; X[M == 0] = 0
    G = rng.integers(0, 3, n).astype(np.int8)
    return X, M, G
Xr, Mr, Gr = fake(3000, 8.0)
Xs, Ms, Gs = fake(N, 3.0)
Xc = calibrate(Xs, Ms, Gs, Xr, Mr, Gr)
ok = 0
# 1. quiz / score calendar unchanged
assert ((Xc[:, :, 3:] > 0) == (Xs[:, :, 3:] > 0)).all(); ok += 1
# 2. ranks inside a module x week x feature cell are preserved (non-decreasing mapping)
for g in range(3):
    for w in range(T):
        k = (Gs == g) & (Ms[:, w] == 1)
        for f in range(F):
            a, b = Xs[k, w, f], Xc[k, w, f]
            # a larger raw value never gets a smaller calibrated value
            for i in range(len(a)):
                assert not np.any((a > a[i]) & (b < b[i]))
ok += 1
# 3. calibrated click marginal close to the real one (mean of log1p, per module)
for g in range(3):
    r = np.log1p(Xr[Gr == g][:, :, 0][Mr[Gr == g] == 1]).mean(); c = np.log1p(Xc[Gs == g][:, :, 0][Ms[Gs == g] == 1]).mean()
    assert abs(r - c) < 0.1, (r, c)
ok += 1
# 4. padded weeks stay zero
assert (Xc[Ms == 0] == 0).all(); ok += 1
# 5. cell targets sum to n and keep shares
cells = rng.integers(0, 10, 1000)
tg = cell_targets(cells, 400); assert sum(tg.values()) == 400; ok += 1
# 6. weighted draw without replacement
cand = np.arange(100); pick = weighted_draw(cand, np.linspace(0.1, 1, 100), 30, rng)
assert len(set(pick.tolist())) == 30; ok += 1
# 7. fair selection keeps cell composition (proportional removal)
ys = rng.integers(0, 2, N); Ss = rng.integers(0, 2, N); cells = Gs * 4 + Ss * 2 + ys
yr = rng.integers(0, 2, 3000); Sr = rng.integers(0, 2, 3000)
keep, hist = fair_select(seq_features(Xc, Ms), ys, cells, seq_features(Xr, Mr), yr, Sr, Gr, 450, rounds=4)
share_before = np.bincount(cells, minlength=12) / N
share_after = np.bincount(cells[keep], minlength=12) / keep.sum()
assert np.abs(share_before - share_after).max() < 0.03, np.abs(share_before - share_after).max(); ok += 1
print(f"{ok}/7 checks passed")
