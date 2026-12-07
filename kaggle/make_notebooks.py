# -*- coding: utf-8 -*-
"""Builds self-contained Kaggle notebooks for the FairMALLM-GAN generator (GPU part).

  generate_full.ipynb   : full training data (v6.1 setting), 2,600 students per run; the released v6.1 set is
                          selected from four such runs (generation seeds 42-45) by src/postprocess.py
  generate_n500.ipynb   : data-scarce setting (v7), the generator sees only 500 real training students, 4,000 students
  generate_n1000.ipynb  : data-scarce setting (v7), 1,000 real training students, 4,000 students

Each notebook embeds src/common.py, src/fixed_split.py, src/real_pool.py and src/fair_mallm_gan.py.
Kaggle settings: Accelerator GPU T4 x2, Internet on, input dataset with data/oulad_processed (X_seq.npy etc.).
A run takes 4-8 hours and stops itself before Kaggle's 12-hour limit (checkpoint and resume).

python kaggle/make_notebooks.py   -> writes the notebooks next to this file
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
GEN_FILES = ["common.py", "fixed_split.py", "real_pool.py", "fair_mallm_gan.py"]


def md(t):   return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}
def nb(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


FIND = r'''import glob, os, sys
os.chdir("/kaggle/working"); sys.path.insert(0, "/kaggle/working")
hits = [h for h in glob.glob("/kaggle/input/**/X_seq.npy", recursive=True) if "run_" not in h]
assert hits, "Attach the processed OULAD dataset (data/oulad_processed) as input first."
DATA_DIR = os.path.dirname(hits[0]); print("DATA_DIR =", DATA_DIR)
import torch
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "No GPU: Settings -> Accelerator -> GPU T4 x2"
'''


def notebook(title, n_real, n_synth, seed, out):
    intro = (f"# FairMALLM-GAN generator: {title}\n\n"
             "Frozen Qwen2.5-7B-Instruct, module-aware prompts, constrained decoding of the activity calendar, "
             "D1/D2 feedback loop, final generation balanced over module x gender x label. "
             + (f"The generator sees only a stratified pool of **{n_real:,} real training students** (`real_pool.py`). "
                if n_real else "The generator sees all 18,166 real training students. ")
             + "The frozen split is always used (`split_seed=42`).\n\n"
             "**Settings:** Accelerator GPU T4 x2, Internet on, processed OULAD data as input.")
    run = f'''from fair_mallm_gan import Config, run
cfg = Config(DATA_DIR=DATA_DIR, OUT_DIR="/kaggle/working/{out}", mode="full", cohort="active",
             n_real={n_real}, split_seed=42, seed={seed}, n_synthetic={n_synth}, max_rounds=10,
             prompts_per_batch=8, students_per_prompt=8, time_budget_h=10.5, label_policy="parity")
synth, state = run(cfg)
print(open(f"{{cfg.OUT_DIR}}/final_check.json").read())
'''
    cells = [md(intro), code("!pip install -q transformers accelerate\n")]
    cells += [code(f"%%writefile {f}\n" + open(os.path.join(SRC, f), encoding="utf-8").read()) for f in GEN_FILES]
    return nb(cells + [code(FIND), code(run)])


NB = {"generate_full": notebook("full training data", 0, 2600, 42, "run_full"),
      "generate_n500": notebook("data-scarce setting, 500 real students", 500, 4000, 42, "run_n500"),
      "generate_n1000": notebook("data-scarce setting, 1,000 real students", 1000, 4000, 42, "run_n1000")}

if __name__ == "__main__":
    for k, v in NB.items():
        json.dump(v, open(os.path.join(HERE, k + ".ipynb"), "w"), indent=1)
        print("wrote", k + ".ipynb")
