# -*- coding: utf-8 -*-
"""
run_final_eval.py -- final experiment: data-scarce setting (v7), fixed protocol.
Everything except the last step is CPU and uses only the real pool of each run (never validation or test students).

For each pool size k in (500, 1000):
  1. tuning       analysis/tune_postprocess.py --n_real k (GRUs scored on the k pool students)
  2. released     src/postprocess.py --n_real k with the chosen setting, selection seeds 0, 1, 2
                  (seed 0 = released set "v7_n<k>")
  3. ablations    calibration only (--no_fair) and raw LLM (--no_calib --no_fair, plain random draw of 2,000)
  4. baselines    CTGAN and CTGAN + module trained on the same pool
Then ONE evaluation on the test students (src/evaluate_scarce.py, 5 GRU seeds, +/- module, paired bootstrap):
    method vs the real pool itself            -> does the method turn k real students into more useful data?
    method vs CTGAN (+ module) on the pool    -> is the LLM generator more data-efficient than CTGAN?
    method vs raw LLM                         -> does the post-generation stage still help with k students?
    pool + method vs the real pool            -> is augmentation useful when data are scarce?
  plus the references all real (18,166) and real 2,000, and privacy against the pool.
Usage: python analysis/run_final_eval.py --data_dir <oulad_processed> --v7_dir <folder with kaggle/ and sets/>
"""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
POOLS = (500, 1000)
SEEDS = (0, 1, 2)


def sh(cmd, log):
    print(">>", " ".join(cmd), flush=True); log.write(" ".join(cmd) + "\n"); log.flush()
    r = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True)
    log.write(r.stdout[-4000:] + r.stderr[-2000:] + "\n"); log.flush()
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f"failed: {' '.join(cmd)}")
    return r.stdout


def find_run(v7_dir, k):
    for root, _, files in os.walk(os.path.join(v7_dir, "kaggle")):
        if "synth_X_seq.npy" in files and os.path.basename(root) == f"run_n{k}":
            return root
    raise SystemExit(f"run_n{k} with synth_X_seq.npy not found under {v7_dir}/kaggle (download the Kaggle output)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--v7_dir", required=True)
    ap.add_argument("--only_prepare", action="store_true")
    ap.add_argument("--dev", action="store_true", help="score on validation students (code check only)")
    a = ap.parse_args()
    py = sys.executable
    sets = os.path.join(a.v7_dir, "sets"); os.makedirs(sets, exist_ok=True)
    os.makedirs(os.path.join(a.v7_dir, "logs"), exist_ok=True)
    log = open(os.path.join(a.v7_dir, "logs", "run_final_eval.log"), "a")
    log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M')} ====\n")
    synth = {}
    for k in POOLS:
        run = find_run(a.v7_dir, k)
        chk = json.load(open(os.path.join(run, "final_check.json")))
        assert chk.get("version") == "v7" and chk.get("n_real") == k, chk.get("n_real")
        pool = [f"gen_n{k}={run}"]
        tune_dir = os.path.join(a.v7_dir, "tune", f"n{k}")
        if not os.path.exists(os.path.join(tune_dir, "tune_postprocess.json")):
            sh([py, os.path.join(HERE, "tune_postprocess.py"), "--data_dir", a.data_dir, "--pool", *pool, "--n", "2000",
                "--out", tune_dir, "--n_real", str(k)], log)
        ch = json.load(open(os.path.join(tune_dir, "tune_postprocess.json")))["chosen"]
        base = [py, "postprocess.py", "--data_dir", a.data_dir, "--pool", *pool, "--n", "2000", "--n_real", str(k)]
        if ch.get("fair"):
            st = ["--fair_keep", str(ch["fair_keep"]), "--spd_weight", str(ch["spd_weight"]), "--lam", str(ch["lam"])]
        else:
            st = ["--no_fair"]
        for s in SEEDS:
            nm = f"v7_n{k}" + ("" if s == 0 else f"_s{s}")
            out = os.path.join(sets, nm)
            if not os.path.exists(os.path.join(out, "synth_X_seq.npy")):
                sh(base + st + ["--seed", str(s), "--out_dir", out], log)
            synth[nm] = (out, k)
        for nm, extra in ((f"v7_n{k}_calib", ["--no_fair"]), (f"v7_n{k}_raw", ["--no_calib", "--no_fair"])):
            out = os.path.join(sets, nm)
            if not os.path.exists(os.path.join(out, "synth_X_seq.npy")):
                sh(base + extra + ["--seed", "0", "--out_dir", out], log)
            synth[nm] = (out, k)
        for nm in (f"ctgan_n{k}", f"ctgan_module_n{k}"):
            synth[nm] = (os.path.join(sets, nm), k)
    json.dump({k: list(v) for k, v in synth.items()}, open(os.path.join(a.v7_dir, "sets", "v7_sets.json"), "w"), indent=1)
    if a.only_prepare:
        print("prepared:", ", ".join(synth)); return
    boot = []
    for k in POOLS:
        m = f"TSTR v7_n{k}"
        boot += [(m, f"REAL pool n={k}"), (m, f"TSTR ctgan_n{k}"), (m, f"TSTR ctgan_module_n{k}"),
                 (m, f"TSTR v7_n{k}_raw"), (m, f"TSTR v7_n{k}_calib"), (m, "TRTR-n (real n=2000)"),
                 (f"AUG pool n={k} + v7_n{k}", f"REAL pool n={k}")]
    sys.path.insert(0, SRC)
    import evaluate_scarce
    evaluate_scarce.run(a.data_dir, os.path.join(a.v7_dir, "eval_v7_dev" if a.dev else "eval_v7"), synth, POOLS, (0, 1, 2, 3, 4),
                    augment=tuple(f"v7_n{k}" for k in POOLS) + tuple(f"ctgan_module_n{k}" for k in POOLS),
                    boot_pairs=boot, dev=a.dev)


if __name__ == "__main__":
    main()
