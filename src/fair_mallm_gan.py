# -*- coding: utf-8 -*-
"""
fair_mallm_gan.py -- FairMALLM-GAN generator (GPU part)
=======================================================
One frozen generator LLM (Qwen2.5-7B-Instruct) and two logistic-regression discriminators:
  D1 = realism  (real vs synthetic weekly sequences)            -> target accuracy 0.5
  D2 = fairness (predict gender from features + label + module) -> target AUC 0.5
Their results are turned into short numeric feedback sentences and put into the next prompt
(prompt optimisation, no fine-tuning). The converged prompt generates the final students.

Components and the version that introduced them (all switchable in Config):
  v3   conditioned header slots <S=..;Y=..;W=..> with label parity, compact weekly serialisation,
       batched generation, few-shot examples per gender x label cell, data card, numeric D1/D2 feedback,
       rejection filters (near-copies of real students, duplicates, gender-swapped twins, wrong length,
       excess all-zero students), modes full | no_fair | mallm_flat, time budget with checkpoint/resume
  v4.3 activity plan: every requested student gets the quiz/assessment weeks (and digit counts) of a real
       training student with the same label (drawn regardless of gender); a logits processor
       (PlanConstraint) enforces the plan while decoding; the LLM still writes every value
       (activity_plan=True, plan_mode="constrained")
  v6.1 module awareness: one module per prompt, module data card, module-matched examples and plan donors,
       activity-first week order qz,sc,hp,sp,oc, D1 against a module-matched real sample, D2 between women and
       men of the same module, final generation balanced over module x gender x label
       (module_aware=True, activity_first=True); the post-generation stage is src/postprocess.py
  v7   split_seed: the frozen split is always used, whatever the generation seed;
       n_real: the generator sees only a stratified pool of n_real real training students
       (src/real_pool.py): examples, plan donors, data card, module cards, D1/D2 references, novelty filter

Modes (RQ3):
  full       = temporal serialisation + D1 + D2 + label parity       (proposed model)
  no_fair    = temporal serialisation + D1 only, real label mix       (ablation without D2)
  mallm_flat = flattened static rows + D1 only + optimizer LLM        (MALLM-GAN baseline)

Usage (Kaggle, GPU T4 x2; notebooks: kaggle/make_notebooks.py):
  from fair_mallm_gan import Config, run
  synth, state = run(Config(DATA_DIR=..., OUT_DIR=..., mode="full", n_real=0, n_synthetic=2600))
"""
import os, re, json, time, math, warnings
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.neighbors import NearestNeighbors

from common import (FEATURES, TAGS, SCORE_IDX, T_WEEKS, STATS, MODULES, load_real,
                    get_split, build_matrix, vec_name, raw_stat, spd,
                    flat_log, save_json, module_index, module_onehot)
from real_pool import scarce_pool, pool_summary, POOL_SEED

# v6.1: activity-first order of the five values inside a week (indices into FEATURES/TAGS)
ORDER = [3, 4, 0, 1, 2]                    # qz, sc, hp, sp, oc
WEEK_ORDER = list(ORDER)                   # set by set_week_order(cfg.activity_first)


def set_week_order(activity_first=True):
    WEEK_ORDER[:] = ORDER if activity_first else [0, 1, 2, 3, 4]


def week_fields():
    """Tags in the order they are written inside a week, e.g. 'qz,sc,hp,sp,oc'."""
    return ",".join(TAGS[i] for i in WEEK_ORDER)

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================
@dataclass
class Config:
    DATA_DIR: str = "/kaggle/input/oulad-processed/oulad_processed"
    OUT_DIR: str = "/kaggle/working/run_full"

    # full       = temporal serialisation + D1 + D2 + parity labels  (proposed model)
    # no_fair    = temporal serialisation + D1 only, real label mix   (ablation, RQ3)
    # mallm_flat = flattened (static) serialisation + D1 only + optimizer LLM
    #              that rewrites the guidelines = MALLM-GAN baseline (RQ3)
    mode: str = "full"
    cohort: str = "active"            # "active" (still enrolled at cutoff) | "all"

    backend: str = "hf"               # hf | vllm | openai | mock
    hf_model: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = False
    allow_cpu: bool = False           # only for testing with a tiny model
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # ---- generation ----
    prompts_per_batch: int = 8        # prompts per GPU pass (16 ran out of memory on T4 x2)
    students_per_prompt: int = 8
    shots_per_cell: int = 2           # few-shot examples per S x Y cell (4 cells)
    temperature: float = 0.9
    top_p: float = 0.95

    # ---- adversarial loop ----
    max_rounds: int = 10
    min_rounds: int = 3
    pool_rounds: int = 3              # max rounds pooled for scoring
    min_eval_rows: int = 100            # v6.1: 100 (v4.3: 60) - D2 inside modules needs more rows
    tol_d1: float = 0.10
    tol_d2: float = 0.10
    patience: int = 2
    fairness_weight: float = 1.0      # forced to 0 outside mode="full"
    label_policy: str = "auto"        # auto | parity | real
    use_data_card: bool = True
    use_optimizer_llm: str = "auto"   # auto -> True only for mallm_flat

    # ---- final data ----
    n_synthetic: int = 2000
    zero_cap_margin: float = 0.01     # all-zero share may exceed real share by this (v3: 0.03)
    copy_quantile: float = 0.01       # novelty threshold = this quantile of real-real NN distance
    time_budget_h: float = 10.5       # whole run (Kaggle kills at 12 h)
    train_budget_frac: float = 0.35   # share of the budget the adversarial loop may use
    seed: int = 42                    # generation seed (random draws of the generator only)
    split_seed: int = 42              # v7: frozen split, independent of the generation seed
    n_real: int = 0                   # v7: 0 = all training students; e.g. 500 = data-scarce pool
    pool_seed: int = POOL_SEED        # v7: seed of the stratified real pool (fixed for all methods)

    # ---- v4.3 realism additions ----
    activity_plan: bool = True        # qz/sc week plan per requested student (temporal modes only)
    plan_min_recall: float = 0.5      # reject students that fill < this share of planned qz/sc weeks
    active_shot_frac: float = 0.5     # share of few-shot examples with quiz/assessment activity
    plan_mode: str = "constrained"    # constrained (decoder enforces plan) | template | text

    # ---- v6.1 module awareness ----
    module_aware: bool = True         # one module per prompt, module card, module donors/shots
    activity_first: bool = True       # week order qz,sc,hp,sp,oc (False -> v4.3 order)
    module_feedback_lines: int = 2    # per-module realism lines in the guidance

    # derived (filled by resolve())
    fmt: str = ""
    optimizer: bool = False

    def resolve(self):
        assert self.mode in ("full", "no_fair", "mallm_flat"), self.mode
        self.fmt = "flat" if self.mode == "mallm_flat" else "temporal"
        if self.label_policy == "auto":
            self.label_policy = "parity" if self.mode == "full" else "real"
        if self.mode != "full":
            self.fairness_weight = 0.0
        self.optimizer = (self.mode == "mallm_flat") if self.use_optimizer_llm == "auto" \
            else bool(self.use_optimizer_llm)
        if self.fmt != "temporal":
            self.activity_plan = False
            self.activity_first = False
        return self


def _log(cfg, msg):
    print(msg, flush=True)
    try:
        with open(os.path.join(cfg.OUT_DIR, "run_log.txt"), "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    except OSError:
        pass


# =============================================================================
# 1. SERIALISATION + STRICT PARSER
# =============================================================================
def serialize(x, m, s, y, fmt):
    W = int(m.sum())
    head = f"<S={int(s)};Y={int(y)};W={W}>"
    if fmt == "temporal":
        body = " | ".join(f"w{w}:" + ",".join(str(int(round(x[w, i]))) for i in WEEK_ORDER)
                          for w in range(W))
    else:   # flat, feature-major "column=value" like GReaT / MALLM-GAN
        body = ", ".join(f"{TAGS[f]}_w{w}={int(round(x[w, f]))}"
                         for f in range(len(TAGS)) for w in range(W))
    return f"{head} {body} </end>"


_HEAD = re.compile(r"<\s*S\s*=\s*([01])\s*;\s*Y\s*=\s*([01])\s*;\s*W\s*=\s*(\d+)\s*>")
_WEEK = re.compile(r"w(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
_FLAT = re.compile(r"(hp|sp|oc|qz|sc)_w(\d+)\s*=\s*(\d+)")


def parse_generation(text, fmt, allowed_W, clip_max):
    """Returns (rows, reasons). A row is (x, m, s, y, k), k = header index. Students are segmented by
    their header, so missing newlines do not break parsing."""
    rows, reasons = [], []
    heads = list(_HEAD.finditer(text))
    for k, h in enumerate(heads):
        seg = text[h.end(): heads[k + 1].start() if k + 1 < len(heads) else len(text)]
        seg = seg.split("</end>")[0]
        s, y, W = int(h.group(1)), int(h.group(2)), int(h.group(3))
        if W not in allowed_W:
            reasons.append("bad_W"); continue
        x = np.zeros((T_WEEKS, len(TAGS)), np.float32)
        m = np.zeros(T_WEEKS, np.int8)
        if fmt == "temporal":
            wk = _WEEK.findall(seg)
            idx = [int(a[0]) for a in wk]
            if idx[:W] != list(range(W)):          # extra weeks beyond W are ignored
                reasons.append("week_count"); continue
            for a in wk[:W]:
                x[int(a[0]), WEEK_ORDER] = [float(v) for v in a[1:]]
        else:
            cells = _FLAT.findall(seg)
            seen = set()
            for tag, w, v in cells:
                w = int(w)
                if w < W:
                    x[w, TAGS.index(tag)] = float(v); seen.add((tag, w))
            if len(seen) < len(TAGS) * W or any(int(w) >= W for _, w, _ in cells):
                reasons.append("week_count"); continue
        m[:W] = 1
        x = np.minimum(x, clip_max[None, :])
        x[:, SCORE_IDX] = np.minimum(x[:, SCORE_IDX], 100.0)
        rows.append((x, m, s, y, k))
    if not heads:
        reasons.append("no_header")
    return rows, reasons


# =============================================================================
# 2. LLM BACKENDS  (batched)
# =============================================================================
_WSTART = re.compile(r"w(\d+)\s*:")


def plan_token_ids(tok):
    """Token ids of the single digits and of all tokens whose text starts with ','."""
    d = {}
    for c in "0123456789":
        ids = tok.encode(c, add_special_tokens=False)
        assert len(ids) == 1, f"digit {c} is not a single token: {ids}"
        d[c] = ids[0]
    comma = []
    for t, i in tok.get_vocab().items():
        s = tok.convert_tokens_to_string([t])
        if s.startswith(",") and not any(ch.isdigit() for ch in s):
            comma.append(i)
    return dict(d0=[d["0"]], d19=[d[c] for c in "123456789"], digits=[d[c] for c in "0123456789"],
                comma=sorted(comma))


class PlanConstraint:
    """Logits processor for plan-constrained decoding (introduced in v4.3, generalised in v6.1). Tracks the
    text each sequence has generated; inside week w of the k-th student (k = number of
    headers written so far) it forces the qz field and the sc field (positions from
    WEEK_ORDER; v6.1: 1st and 2nd value, v4.3: 4th and 5th) to follow plan k: unplanned ->
    exactly 0, planned -> first digit 1-9 and the donor's number of digits. Everything else
    (all click values and the actual digits) is the LLM's choice."""
    def __init__(self, decode, plans, prompt_len, ids, order=None):
        self.decode, self.plans, self.L0 = decode, plans, prompt_len
        self.d0, self.d19, self.digits, self.comma = ids["d0"], ids["d19"], ids["digits"], ids["comma"]
        order = list(order or WEEK_ORDER)
        self.qf, self.sf, self.last = order.index(3), order.index(SCORE_IDX), len(order) - 1
        self.buf = [""] * len(plans); self.n = 0
        self.stats = dict(forced=0)

    def _end(self, f):
        """Tokens allowed once a constrained value is complete."""
        return ("only", self.comma) if f < self.last else ("ban", self.digits + self.comma)

    def action(self, b):
        t = self.buf[b]
        k = t.count("<S=") - 1
        if k < 0 or k >= len(self.plans[b]) or self.plans[b][k] is None:
            return None
        seg = t[t.rfind("<S="):]
        m = None
        for m in _WSTART.finditer(seg):
            pass
        if m is None:
            return None
        after = seg[m.end():]
        if "|" in after or "<" in after or "\n" in after:
            return None
        parts = after.split(","); f = len(parts) - 1; cur = parts[-1].strip()
        if not cur.isdigit() and cur != "":
            return None
        w = int(m.group(1)); pl = self.plans[b][k]; q, a = pl[0], pl[1]
        qn = pl[2] if len(pl) > 2 else {}; an = pl[3] if len(pl) > 3 else {}
        if f == self.qf:
            if w in q:
                n = qn.get(w)
                if cur == "":
                    return ("only", self.d19)
                if n is None:
                    return None
                return ("only", self.digits) if len(cur) < n else self._end(f)
            return ("only", self.d0) if cur == "" else self._end(f)
        if f == self.sf:
            if w in a:
                n = an.get(w, 3)
                if cur == "":
                    return ("only", self.d19)
                if len(cur) < n:
                    return ("only", self.digits)
                return self._end(f) if f < self.last else ("ban", self.digits)
            return ("only", self.d0) if cur == "" else self._end(f)
        return None

    def __call__(self, input_ids, scores):
        import torch
        gen = input_ids[:, self.L0:]
        if gen.shape[1] > self.n:
            new = gen[:, self.n:].tolist(); self.n = gen.shape[1]
            for b, ids in enumerate(new):
                self.buf[b] += self.decode(ids)
        for b in range(len(self.buf)):
            act = self.action(b)
            if act is None:
                continue
            kind, ids = act
            self.stats["forced"] += 1
            if kind == "only":
                keep = scores[b, ids].clone()
                scores[b, :] = -float("inf"); scores[b, ids] = keep
            else:
                scores[b, ids] = -float("inf")
        return scores


class HFGenerator:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg = torch, cfg
        cpu = not torch.cuda.is_available()
        if cpu and not cfg.allow_cpu:
            raise RuntimeError("No GPU. On Kaggle: Settings > Accelerator > GPU T4 x2.")
        _log(cfg, f"[LLM] HF {cfg.hf_model} on " + ("CPU (test only)" if cpu else
                  f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"))
        self.tok = AutoTokenizer.from_pretrained(cfg.hf_model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(device_map=None if cpu else "auto")
        dtype = torch.float32 if cpu else torch.float16
        if cfg.load_in_4bit and not cpu:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        import transformers
        from packaging.version import Version
        new_api = Version(transformers.__version__) >= Version("4.56")
        kw["dtype" if new_api else "torch_dtype"] = dtype     # avoid silent float32 load
        self.model = AutoModelForCausalLM.from_pretrained(cfg.hf_model, **kw)
        self.model.eval()
        devs = sorted(set(str(v) for v in getattr(self.model, "hf_device_map", {}).values()))
        _log(cfg, f"[LLM] transformers {transformers.__version__}, dtype={self.model.dtype}, "
                  f"devices={devs or [str(self.model.device)]}")
        if any("cpu" in d_ or "disk" in d_ for d_ in devs):
            _log(cfg, "[LLM] WARNING: part of the model is offloaded to CPU/disk -> very slow. "
                      "Check that the accelerator is 'GPU T4 x2'.")
        self.bs = cfg.prompts_per_batch
        self.tokens_out = 0; self.seconds = 0.0
        self.plan_ids = plan_token_ids(self.tok)
        _log(cfg, f"[LLM] plan constraint tokens: digits={self.plan_ids['digits']} "
                  f"comma-start tokens={len(self.plan_ids['comma'])}")

    def n_tokens(self, text):
        return len(self.tok(text)["input_ids"])

    def _prompt(self, system, user):
        return self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)

    def chat_batch(self, system, users, max_new_tokens, plans=None):
        torch = self.torch
        from transformers import LogitsProcessorList
        prompts = [self._prompt(system, u) for u in users]
        outs, i = [], 0
        while i < len(prompts):
            chunk = prompts[i:i + self.bs]
            try:
                t0 = time.time()
                enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.model.device)
                lp = None
                if plans is not None:
                    dec = lambda ids: self.tok.decode(ids, skip_special_tokens=True)
                    lp = LogitsProcessorList([PlanConstraint(dec, plans[i:i + len(chunk)],
                                                             enc["input_ids"].shape[1], self.plan_ids)])
                with torch.inference_mode():
                    gen = self.model.generate(
                        **enc, max_new_tokens=max_new_tokens, do_sample=True,
                        temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                        pad_token_id=self.tok.pad_token_id, logits_processor=lp)
                new = gen[:, enc["input_ids"].shape[1]:]
                self.tokens_out += int((new != self.tok.pad_token_id).sum())
                self.seconds += time.time() - t0
                outs += self.tok.batch_decode(new, skip_special_tokens=True)
                i += len(chunk)
            except torch.OutOfMemoryError if hasattr(torch, "OutOfMemoryError") else torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.bs == 1:
                    raise
                self.bs = max(1, self.bs // 2)
                _log(self.cfg, f"[LLM] CUDA OOM -> prompts_per_batch reduced to {self.bs}")
        return outs


class VLLMGenerator:
    def __init__(self, cfg):
        import torch
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        self.cfg, self.SP = cfg, SamplingParams
        self.tok = AutoTokenizer.from_pretrained(cfg.hf_model)
        self.llm = LLM(model=cfg.hf_model, dtype="half",
                       tensor_parallel_size=max(1, torch.cuda.device_count()),
                       gpu_memory_utilization=0.90, max_model_len=8192, seed=cfg.seed)
        self.tokens_out = 0; self.seconds = 0.0
        _log(cfg, "[LLM] vLLM backend ready")

    def n_tokens(self, text):
        return len(self.tok(text)["input_ids"])

    def chat_batch(self, system, users, max_new_tokens, plans=None):
        prompts = [self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": u}],
            tokenize=False, add_generation_prompt=True) for u in users]
        t0 = time.time()
        res = self.llm.generate(prompts, self.SP(
            temperature=self.cfg.temperature, top_p=self.cfg.top_p,
            max_tokens=max_new_tokens))
        self.seconds += time.time() - t0
        outs = [r.outputs[0].text for r in res]
        self.tokens_out += sum(len(r.outputs[0].token_ids) for r in res)
        return outs


class OpenAIGenerator:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""),
                             base_url=cfg.openai_base_url)
        self.tokens_out = 0; self.seconds = 0.0

    def n_tokens(self, text):
        return len(text) // 3

    def chat_batch(self, system, users, max_new_tokens, plans=None):
        outs = []
        for u in users:
            t0 = time.time()
            r = self.client.chat.completions.create(
                model=self.cfg.openai_model, temperature=self.cfg.temperature,
                max_tokens=max_new_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": u}])
            self.seconds += time.time() - t0
            outs.append(r.choices[0].message.content)
        return outs


class MockGenerator:
    """CPU test double: answers each requested header with a perturbed real
    student of the same S, Y, W (and some deliberately broken lines), so the
    whole loop can be tested without a GPU. NOT for thesis results."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        self.rng = np.random.default_rng(cfg.seed + 7)
        self.tokens_out = 0; self.seconds = 0.0

    def n_tokens(self, text):
        return len(text) // 3

    def chat_batch(self, system, users, max_new_tokens, plans=None):
        if "prompt optimizer" in system:
            return ["- Match the weekly click levels of the real rows.\n- Keep zeros realistic."] * len(users)
        outs = []
        d, tr = self.ctx["data"], self.ctx["tr"]
        for ui, u in enumerate(users):
            lines = []
            tail = u.split("in this order")[-1]
            given = plans[ui] if plans is not None else None
            plans_u = []
            for ln in tail.splitlines():
                if ln.startswith("<S="):
                    wk = re.findall(r"w(\d+):_,_,_,(Q|0),(S|0)", ln)
                    plans_u.append((" ".join(f"w{a}" for a, q, s_ in wk if q == "Q"),
                                    " ".join(f"w{a}" for a, q, s_ in wk if s_ == "S")))
            if given is not None:
                plans_u = [(" ".join(f"w{w}" for w in pq), " ".join(f"w{w}" for w in pa))
                           for pq, pa, *_ in given]
            mm = re.search(r"ARE IN MODULE ([A-G]{3})", u)
            in_mod = (d["G"][tr] == MODULES.index(mm.group(1))) if mm and "G" in d else np.ones(len(tr), bool)
            for hk, h in enumerate(_HEAD.finditer(tail)):
                s, y, W = int(h.group(1)), int(h.group(2)), int(h.group(3))
                pool = tr[(d["S"][tr] == s) & (d["y"][tr] == y) & (d["mask"][tr].sum(1) == W) & in_mod]
                if len(pool) == 0:
                    pool = tr[(d["y"][tr] == y) & (d["mask"][tr].sum(1) == W) & in_mod]
                if len(pool) == 0:
                    continue
                i = self.rng.choice(pool)
                x = d["X"][i] * self.rng.lognormal(0, 0.35, d["X"][i].shape)
                if hk < len(plans_u):                 # follow the plan (mostly)
                    wk = lambda t: [int(v) for v in re.findall(r"w(\d+)", t)]
                    x[:, 3] = 0; x[:, SCORE_IDX] = 0
                    for w in wk(plans_u[hk][0]):
                        if self.rng.random() < 0.9: x[w, 3] = self.rng.integers(1, 40)
                    for w in wk(plans_u[hk][1]):
                        if self.rng.random() < 0.9: x[w, SCORE_IDX] = self.rng.integers(40, 100)
                if self.rng.random() < 0.05:          # broken line -> must be rejected
                    lines.append(f"<S={s};Y={y};W={W}> w0:1,2,3 | w1:4 </end>")
                    continue
                lines.append(serialize(np.round(x), d["mask"][i], s, y, self.cfg.fmt))
            outs.append("\n".join(lines))
        return outs


def make_generator(cfg, ctx):
    if cfg.backend == "mock":
        return MockGenerator(cfg, ctx)
    if cfg.backend == "openai":
        return OpenAIGenerator(cfg)
    if cfg.backend == "vllm":
        try:
            return VLLMGenerator(cfg)
        except Exception as e:                 # fall back, never crash the run
            _log(cfg, f"[LLM] vLLM unavailable ({type(e).__name__}: {e}) -> using HF")
    return HFGenerator(cfg)


# =============================================================================
# 3. REAL-DATA CONTEXT (reference sample, data card, novelty filter)
# =============================================================================
def build_context(cfg):
    d = load_real(cfg.DATA_DIR)
    tr, va, te = get_split(d, cfg.cohort, cfg.split_seed)
    tr_all = tr
    if cfg.n_real:
        tr = scarce_pool(d, tr_all, cfg.n_real, cfg.pool_seed)
        np.save(_p(cfg, "real_pool_idx.npy"), tr)
        save_json(pool_summary(d, tr, tr_all), _p(cfg, "real_pool_summary.json"))
        _log(cfg, f"[data] v7 data-scarce pool: {len(tr)} of {len(tr_all)} training students "
                  f"(pool_seed {cfg.pool_seed}); {pool_summary(d, tr, tr_all)}")
    X, M, y, S = d["X"], d["mask"], d["y"], d["S"]
    ctx = dict(data=d, tr=tr, va=va, n_train_all=len(tr_all))
    ctx["real_vecs"] = build_matrix(X[tr], M[tr])
    ctx["cell_idx"] = {(s, yy): np.where((S[tr] == s) & (y[tr] == yy))[0]
                       for s in (0, 1) for yy in (0, 1)}
    W = M[tr].sum(1).astype(int)
    ctx["allowed_W"] = sorted(set(W.tolist()))
    ctx["W_marg"] = {w: float((W == w).mean()) for w in ctx["allowed_W"]}
    ctx["W_cell"] = {c: {w: float((W[ix] == w).mean()) for w in ctx["allowed_W"]}
                     for c, ix in ctx["cell_idx"].items()}
    ctx["clip_max"] = X[tr].reshape(-1, X.shape[2]).max(0)
    f_rate = float(S[tr].mean()); p = float(y[tr].mean())
    if cfg.label_policy == "parity":
        py = {0: p, 1: p}
    else:
        py = {s: float(y[tr][S[tr] == s].mean()) for s in (0, 1)}
    ctx["cell_prob"] = {(s, yy): (f_rate if s else 1 - f_rate) * (py[s] if yy else 1 - py[s])
                        for s in (0, 1) for yy in (0, 1)}
    tot = X[tr].sum((1, 2))
    ctx["zero_share"] = {yy: float((tot[y[tr] == yy] == 0).mean()) for yy in (0, 1)}
    # v6.1: module structures (indices are positions inside tr, like cell_idx)
    G = d["G"] = module_index(d["static"]["code_module"].values)
    Gt = G[tr]
    ctx["mods"] = [g for g in range(len(MODULES)) if (Gt == g).sum() > 0]
    ctx["mcell_idx"] = {(g, s, yy): np.where((Gt == g) & (S[tr] == s) & (y[tr] == yy))[0]
                        for g in ctx["mods"] for s in (0, 1) for yy in (0, 1)}
    ctx["my_idx"] = {(g, yy): np.where((Gt == g) & (y[tr] == yy))[0] for g in ctx["mods"] for yy in (0, 1)}
    pg = {g: float((Gt == g).mean()) for g in ctx["mods"]}
    psg = {g: float(S[tr][Gt == g].mean()) for g in ctx["mods"]}
    mcp = {}
    for g in ctx["mods"]:
        k = Gt == g
        for s_ in (0, 1):
            ks = k & (S[tr] == s_)
            py_ = float(y[tr][k].mean()) if cfg.label_policy == "parity" or ks.sum() == 0 \
                else float(y[tr][ks].mean())
            for yy in (0, 1):
                mcp[(g, s_, yy)] = pg[g] * (psg[g] if s_ else 1 - psg[g]) * (py_ if yy else 1 - py_)
    ctx["mcell_prob"] = mcp
    ctx["module_prob"] = pg
    # real D2 reference (how predictable gender is in REAL data, same feature set)
    rng = np.random.default_rng(cfg.seed)
    sub = rng.choice(len(tr), min(2000, len(tr)), replace=False)
    ctx["real_D2_auc"] = score_D2(ctx["real_vecs"][sub], S[tr][sub], y[tr][sub], cfg.seed)[0]
    ctx["real_D2_within"] = score_D2_within(ctx["real_vecs"][sub], S[tr][sub], y[tr][sub],
                                            G[tr][sub], cfg.seed)[0]
    # novelty filter threshold: low quantile of real(val)->real(train) NN distance
    ctx["real_flat"] = flat_log(X[tr], M[tr])
    ctx["nn"] = NearestNeighbors(n_neighbors=1).fit(ctx["real_flat"])
    vf = flat_log(X[va], M[va])
    rich = (vf > 0).sum(1) >= 5
    dist = ctx["nn"].kneighbors(vf[rich])[0][:, 0]
    ctx["copy_thr"] = float(np.quantile(dist, cfg.copy_quantile))
    ctx["data_card"] = data_card(X[tr], M[tr], y[tr])
    # v4.3: donors for activity plans, active few-shot pools, real activity rates
    Xt, Mt = X[tr], M[tr].astype(bool)
    has_act = ((Xt[:, :, 3] > 0) | (Xt[:, :, SCORE_IDX] > 0)).any(1)
    ctx["y_idx"] = {yy: np.where(y[tr] == yy)[0] for yy in (0, 1)}
    ctx["active_cell_idx"] = {c: ix[has_act[ix]] for c, ix in ctx["cell_idx"].items()}
    ctx["active_mcell_idx"] = {c: ix[has_act[ix]] for c, ix in ctx["mcell_idx"].items()}
    ctx["real_click_lift"] = coupling_ratio(Xt, Mt)
    _c = _clicks(Xt); _a = (Xt[:, :, 3] > 0) | (Xt[:, :, SCORE_IDX] > 0)
    ctx["real_click_med"] = (float(np.median(_c[_a & Mt])), float(np.median(_c[~_a & Mt])))
    ctx["module_cards"] = {g: module_card(X[tr][Gt == g], M[tr][Gt == g], y[tr][Gt == g], MODULES[g])
                           for g in ctx["mods"]}
    ctx["real_rates"] = dict(qz=float(100 * (Xt[:, :, 3][Mt] > 0).mean()),
                             sc=float(100 * (Xt[:, :, SCORE_IDX][Mt] > 0).mean()))
    _log(cfg, f"[data] cohort={cfg.cohort} train={len(tr)} pos={p:.3f} female={f_rate:.3f} "
              f"label_policy={cfg.label_policy} real_D2_auc={ctx['real_D2_auc']:.3f} "
              f"real_D2_within={ctx['real_D2_within']:.3f} copy_thr={ctx['copy_thr']:.3f} "
              f"module_aware={cfg.module_aware} week_order={week_fields()}")
    return ctx


def data_card(X, M, y):
    """Aggregate (non-identifying) description of the real training data."""
    names = ["homepage clicks (hp)", "subpage clicks (sp)", "course-content clicks (oc)",
             "quiz interactions (qz)"]
    out = ["REAL DATA SUMMARY (training students; statistics per real week):"]
    for yy, lab in [(0, "Y=0 (passed)"), (1, "Y=1 (withdrew or failed)")]:
        Xi, Mi = X[y == yy], M[y == yy].astype(bool)
        out.append(f"{lab}:")
        for f, nm in enumerate(names):
            v = Xi[:, :, f][Mi]; nz = v[v > 0]
            out.append(f"  - {nm}: mean {v.mean():.1f}/week, non-zero in {100*(v>0).mean():.0f}% "
                       f"of weeks, typical non-zero value {np.median(nz):.0f} "
                       f"(90th percentile {np.percentile(nz, 90):.0f})")
        v = Xi[:, :, SCORE_IDX][Mi]; nz = v[v > 0]
        out.append(f"  - assessment score (sc): submitted in {100*(v>0).mean():.0f}% of weeks, "
                   f"mean score when submitted {nz.mean():.0f}")
        wk = [Xi[:, w, 0][Mi[:, w]].mean() for w in range(X.shape[1])]
        out.append("  - mean hp by week: " + ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(wk)))
        qw = [100 * (Xi[:, w, 3][Mi[:, w]] > 0).mean() for w in range(X.shape[1])]
        out.append("  - % with quiz activity by week: " +
                   ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(qw)))
        sw = [100 * (Xi[:, w, SCORE_IDX][Mi[:, w]] > 0).mean() for w in range(X.shape[1])]
        out.append("  - % with an assessment by week: " +
                   ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(sw)))
        tot = Xi.sum((1, 2))
        out.append(f"  - students with no activity at all: {100*(tot==0).mean():.0f}%")
    out.append("Counts are skewed: many small values, a few large ones. "
               "Activity of a student is correlated across hp, sp, oc in the same week.")
    return "\n".join(out)


def _clicks(X):
    return X[:, :, 0] + X[:, :, 1] + X[:, :, 2]


def coupling_ratio(X, M):
    """Median clicks (hp+sp+oc) in weeks with quiz/assessment divided by the median in
    other weeks (real weeks only)."""
    Mb = M.astype(bool); c = _clicks(X)
    act = (X[:, :, 3] > 0) | (X[:, :, SCORE_IDX] > 0)
    a, b = c[act & Mb], c[~act & Mb]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(np.median(a) / max(np.median(b), 1.0))


def module_card(X, M, y, name):
    """Compact real-data card of ONE module (v6.1), per outcome: clicks and activity by week,
    and how much higher the clicks are in weeks with a quiz / assessment."""
    out = [f"MODULE {name} - real students of this module (statistics per real week):"]
    for yy, lab in [(0, "Y=0 (passed)"), (1, "Y=1 (withdrew or failed)")]:
        Xi, Mi = X[y == yy], M[y == yy].astype(bool)
        if len(Xi) < 5:
            continue
        Tn = int(Mi.sum(0).nonzero()[0].max()) + 1 if Mi.any() else 0
        out.append(f"{lab}, {len(Xi)} students:")
        for f, nm in [(0, "hp"), (1, "sp"), (2, "oc")]:
            v = Xi[:, :, f][Mi]; nz = v[v > 0]
            med = np.median(nz) if len(nz) else 0
            out.append(f"  - {nm}: non-zero in {100*(v>0).mean():.0f}% of weeks, typical non-zero value "
                       f"{med:.0f}")
        c = _clicks(Xi)
        wk = [np.median(c[:, w][Mi[:, w]]) if Mi[:, w].any() else 0 for w in range(Tn)]
        out.append("  - median hp+sp+oc by week: " + ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(wk)))
        qw = [100 * (Xi[:, w, 3][Mi[:, w]] > 0).mean() if Mi[:, w].any() else 0 for w in range(Tn)]
        out.append("  - % with quiz (qz>0) by week: " + ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(qw)))
        sw = [100 * (Xi[:, w, SCORE_IDX][Mi[:, w]] > 0).mean() if Mi[:, w].any() else 0 for w in range(Tn)]
        out.append("  - % with assessment (sc>0) by week: " + ", ".join(f"w{w}={v:.0f}" for w, v in enumerate(sw)))
        act = ((Xi[:, :, 3] > 0) | (Xi[:, :, SCORE_IDX] > 0))
        ca, cn = c[act & Mi], c[~act & Mi]
        if len(ca) and len(cn):
            out.append(f"  - median hp+sp+oc in weeks WITH quiz/assessment {np.median(ca):.0f}, "
                       f"in other weeks {np.median(cn):.0f}")
        out.append(f"  - students with no activity at all: {100*(Xi.sum((1, 2)) == 0).mean():.0f}%")
    return "\n".join(out)


class NoveltyFilter:
    """Rejects (a) near-copies of real training students and (b) duplicates of
    already accepted synthetic students - gender is ignored, so gender-swapped
    twins are caught. Students with < min_nonzero non-zero values (e.g. all
    zero) are not identifying and are exempt."""
    def __init__(self, ctx, min_nonzero=5):
        self.nn, self.thr, self.mnz = ctx["nn"], ctx["copy_thr"], min_nonzero
        self.syn = np.zeros((0, ctx["real_flat"].shape[1]), np.float32)

    def check(self, x, m):
        v = flat_log(x[None], m[None])[0]
        if (v > 0).sum() < self.mnz:
            return None, v
        if self.nn.kneighbors(v[None])[0][0, 0] < self.thr:
            return "copy_of_real", v
        if len(self.syn) and np.sqrt(((self.syn - v) ** 2).sum(1)).min() < self.thr:
            return "duplicate_synthetic", v
        return None, v

    def add(self, v):
        self.syn = np.vstack([self.syn, v[None]])


# =============================================================================
# 4. DISCRIMINATORS  (held-out, cross-validated)
# =============================================================================
def _clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


def matched_real_idx(ctx, sS, sy, rng, sG=None):
    """Positions in tr of a real sample with the same S x Y (v6.1: module x S x Y) mix."""
    r = []
    if sG is None:
        for (s, yy), ix in ctx["cell_idx"].items():
            k = int(((sS == s) & (sy == yy)).sum())
            if k:
                r.append(rng.choice(ix, k, replace=len(ix) < k))
    else:
        for (g, s, yy), ix in ctx["mcell_idx"].items():
            k = int(((sG == g) & (sS == s) & (sy == yy)).sum())
            if k and len(ix):
                r.append(rng.choice(ix, k, replace=len(ix) < k))
    return np.concatenate(r)


def score_D1(ctx, sv, sS, sy, seed, sG=None):
    """Real vs synthetic. Real sample has the SAME S x Y (v6.1: module x S x Y) composition as
    the synthetic sample, so D1 judges realism, not the label or module mix.
    Returns CV accuracy and the 3 most discriminating features (+ direction)."""
    rng = np.random.default_rng(seed)
    rv = ctx["real_vecs"][matched_real_idx(ctx, sS, sy, rng, sG)]
    X = np.vstack([rv, sv]); lab = np.r_[np.ones(len(rv)), np.zeros(len(sv))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    acc = float(accuracy_score(lab, cross_val_predict(_clf(), X, lab, cv=cv)))
    coef = _clf().fit(X, lab)[-1].coef_[0]
    top = [(int(i), "higher" if coef[i] > 0 else "lower") for i in np.argsort(-np.abs(coef))[:3]]
    return acc, top


def stratified_auc(S, p, G):
    """AUC over all (S=1, S=0) pairs from the SAME group G (pair-weighted mean of the
    per-group AUCs). Groups with only one gender contribute no pairs."""
    num = den = 0.0
    for g in np.unique(G):
        k = G == g
        n1, n0 = int((S[k] == 1).sum()), int((S[k] == 0).sum())
        if n1 and n0:
            num += roc_auc_score(S[k], p[k]) * n1 * n0; den += n1 * n0
    return float(num / den) if den else 0.5


def score_D2_within(sv, S, y, G, seed):
    """v6.1 fairness discriminator: gender from features + Y + module one-hot (CV logistic
    regression); AUC only over pairs of a woman and a man from the same module, so the
    module composition is not counted, only behaviour inside a module. Target 0.5."""
    S = np.asarray(S).astype(int)
    if len(np.unique(S)) < 2 or np.bincount(S).min() < 5:
        return 1.0, 0
    G = np.asarray(G)
    X = np.column_stack([sv, y, module_onehot(G)])
    # folds stratified by module x gender: otherwise each fold shifts the module's gender mix
    # against the held-out students and the within-module AUC is biased below 0.5
    strata = G.astype(int) * 2 + S
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata))
        p = cross_val_predict(_clf(), X, S, cv=cv, method="predict_proba")[:, 1]
    coef = _clf().fit(X, S)[-1].coef_[0][:sv.shape[1]]
    return stratified_auc(S, p, G), int(np.argmax(np.abs(coef)))


def score_D2(sv, S, y, seed):
    """Predict gender from synthetic features + label; CV AUC (FairGAN idea)."""
    S = np.asarray(S).astype(int)
    if len(np.unique(S)) < 2 or np.bincount(S).min() < 5:
        return 1.0, 0
    X = np.column_stack([sv, y])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(_clf(), X, S, cv=cv, method="predict_proba")[:, 1]
    coef = _clf().fit(X, S)[-1].coef_[0][:sv.shape[1]]
    return float(roc_auc_score(S, p)), int(np.argmax(np.abs(coef)))


# =============================================================================
# 5. FEEDBACK (specific, numeric)
# =============================================================================
def _stat_of_vec(i):
    if i >= 5 * len(STATS):
        return None, None
    return i // len(STATS), STATS[i % len(STATS)]


def _fmt(v):
    return f"{v:.2f}" if abs(v) < 1 else f"{v:.1f}"


def realism_feedback(ctx, d1, top, sx, sm, sy, tol):
    d = ctx["data"]; tr = ctx["tr"]
    X, M, y = d["X"][tr], d["mask"][tr], d["y"][tr]
    if abs(d1 - 0.5) <= tol:
        head = f"- REALISM: good (D1 accuracy {d1:.2f}, target 0.50). Keep this style."
    else:
        head = (f"- REALISM: a classifier still separates real from your students "
                f"(D1 accuracy {d1:.2f}, target 0.50). Fix these differences:")
    lines = [head]
    for i, direction in top:                       # what D1 relies on most
        f, st = _stat_of_vec(i)
        if f is None:
            continue
        r = raw_stat(X, M, f, st).mean(); s = raw_stat(sx, sm, f, st).mean()
        lines.append(f"  * {FEATURES[f]} ({st}): real {_fmt(r)} vs yours {_fmt(s)}")
    # largest relative gaps of simple per-label statistics
    gaps = []
    for yy in (0, 1):
        rm, smm = M[y == yy].astype(bool), sm[sy == yy].astype(bool)
        if smm.sum() == 0:
            continue
        for f in range(len(FEATURES)):
            rv, svv = X[y == yy][:, :, f][rm], sx[sy == yy][:, :, f][smm]
            for nm, a, b in [("mean per week", rv.mean(), svv.mean()),
                             ("% of weeks non-zero", 100 * (rv > 0).mean(), 100 * (svv > 0).mean())]:
                gaps.append((abs(math.log((b + 0.05 * a + 0.01) / (a + 0.05 * a + 0.01))),
                             f"  * Y={yy} {FEATURES[f]} {nm}: real {_fmt(a)} vs yours {_fmt(b)}"))
        rz = ctx["zero_share"][yy] * 100
        sz = 100 * (sx[sy == yy].sum((1, 2)) == 0).mean()
        gaps.append((abs(math.log((sz + 1) / (rz + 1))),
                     f"  * Y={yy} students with no activity at all: real {rz:.0f}% vs yours {sz:.0f}%"))
    gaps.sort(key=lambda g: -g[0])
    lines += [g[1] for g in gaps[:5] if g[0] > 0.15]
    return "\n".join(lines)


def fairness_feedback(ctx, d2, li, sx, sm, sS, sy, tol, sG=None):
    """v6.1 (sG given): gender predictability INSIDE modules; the S=0 vs S=1 comparison is
    made inside each module and averaged with pair weights."""
    within = sG is not None
    what = "inside the same module" if within else ""
    if (d2 - 0.5 if within else abs(d2 - 0.5)) <= tol:
        return (f"- FAIRNESS: good (D2 AUC {d2:.2f}{' within modules' if within else ''}, target 0.50). "
                f"Students with the same module and Y must keep looking the same for S=0 and S=1.")
    f, st = _stat_of_vec(li)
    lines = [f"- FAIRNESS: gender can still be predicted from your students {what} "
             f"(D2 AUC {d2:.2f}, target 0.50)."]
    if f is not None:
        groups = np.unique(sG) if within else [None]
        for yy in (0, 1):
            num0 = num1 = wsum = 0.0
            for g in groups:
                k = (sy == yy) if g is None else (sy == yy) & (sG == g)
                k0, k1 = k & (sS == 0), k & (sS == 1)
                if k0.sum() and k1.sum():
                    w = float(k0.sum() * k1.sum())
                    num0 += w * raw_stat(sx[k0], sm[k0], f, st).mean()
                    num1 += w * raw_stat(sx[k1], sm[k1], f, st).mean(); wsum += w
            if wsum:
                lines.append(f"  * Y={yy}{', same module' if within else ''}: {FEATURES[f]} ({st}) is "
                             f"{_fmt(num0 / wsum)} for S=0 but {_fmt(num1 / wsum)} for S=1")
        lines.append(f"  Give S=0 and S=1 students with the same {'module and ' if within else ''}Y the same "
                     f"distribution of {FEATURES[f]}; S must not change any number.")
    return "\n".join(lines)


def module_feedback(ctx, sx, sm, sy, sG, n_lines=2, min_rows=8):
    """v6.1: per-module realism lines -> {module index: text}. Largest gaps between the real
    and the synthetic weekly pattern of that module (median clicks per week, % quiz /
    assessment weeks per week) and the click lift in quiz/assessment weeks."""
    d = ctx["data"]; tr = ctx["tr"]
    Gt = d["G"][tr]; X, M, y = d["X"][tr], d["mask"][tr].astype(bool), d["y"][tr]
    out = {}
    for g in np.unique(sG):
        ks = sG == g
        if ks.sum() < min_rows:
            continue
        kr = Gt == g
        Xr, Mr, Xs, Ms = X[kr], M[kr], sx[ks], sm[ks].astype(bool)
        gaps = []
        cr, cs = _clicks(Xr), _clicks(Xs)
        for w in range(T_WEEKS):
            if Mr[:, w].sum() < 20 or Ms[:, w].sum() < 3:
                continue
            a, b = np.median(cr[:, w][Mr[:, w]]), np.median(cs[:, w][Ms[:, w]])
            gaps.append((abs(math.log((b + 1) / (a + 1))),
                         f"  * week w{w}: median hp+sp+oc real {a:.0f} vs yours {b:.0f}"))
        act_r = (Xr[:, :, 3] > 0) | (Xr[:, :, SCORE_IDX] > 0)
        act_s = (Xs[:, :, 3] > 0) | (Xs[:, :, SCORE_IDX] > 0)
        if (act_s & Ms).sum() >= 3 and (~act_s & Ms).sum() >= 3:
            lr_ = np.median(cr[act_r & Mr]) / max(np.median(cr[~act_r & Mr]), 1)
            ls_ = np.median(cs[act_s & Ms]) / max(np.median(cs[~act_s & Ms]), 1)
            gaps.append((abs(math.log((ls_ + 0.1) / (lr_ + 0.1))),
                         f"  * clicks in weeks WITH quiz/assessment are {lr_:.1f}x the other weeks in real "
                         f"data, {ls_:.1f}x in yours"))
        gaps.sort(key=lambda t: -t[0])
        lines = [t[1] for t in gaps[:n_lines] if t[0] > 0.2]
        if lines:
            out[int(g)] = f"- MODULE {MODULES[g]} (your last students vs real):\n" + "\n".join(lines)
    return out


def plan_of(x, m):
    """Weeks with quiz activity and with a submitted assessment, plus the number of
    digits of the donor's value in those weeks (v4.3: order of magnitude only)."""
    W = int(m.sum())
    q = [w for w in range(W) if x[w, 3] > 0]
    a = [w for w in range(W) if x[w, SCORE_IDX] > 0]
    nd = lambda v: len(str(max(int(round(v)), 1)))
    return (q, a, {w: nd(x[w, 3]) for w in q}, {w: min(nd(x[w, SCORE_IDX]), 3) for w in a})


def plan_text(plan):
    f = lambda L: ",".join(f"w{w}" for w in L) if L else "none"
    return f"(plan: qz in {f(plan[0])}; sc in {f(plan[1])})"


def plan_template(s, y, W, plan):
    q, a = set(plan[0]), set(plan[1])
    body = " | ".join(f"w{w}:_,_,_,{'Q' if w in q else 0},{'S' if w in a else 0}" for w in range(W))
    return f"<S={s};Y={y};W={W}> {body} </end>"


def plan_recall(x, plan):
    """Share of planned qz/sc weeks that the student actually filled (1.0 if none planned),
    and number of qz/sc weeks with activity outside the plan."""
    q, a = plan[0], plan[1]
    n = len(q) + len(a)
    hit = sum(x[w, 3] > 0 for w in q) + sum(x[w, SCORE_IDX] > 0 for w in a)
    extra = int(sum(x[w, 3] > 0 for w in range(len(x)) if w not in q) +
                sum(x[w, SCORE_IDX] > 0 for w in range(len(x)) if w not in a))
    return (hit / n if n else 1.0), extra


def activity_feedback(ctx, sx, sm, rej):
    Mb = sm.astype(bool)
    q = 100 * (sx[:, :, 3][Mb] > 0).mean(); a = 100 * (sx[:, :, SCORE_IDX][Mb] > 0).mean()
    rr = ctx["real_rates"]
    lines = [f"- ACTIVITY: quiz interactions are non-zero in {q:.0f}% of your weeks (real {rr['qz']:.0f}%), "
             f"assessment scores in {a:.0f}% (real {rr['sc']:.0f}%)."]
    if "real_click_med" in ctx:                     # v6.1: clicks must follow the activity weeks
        c = _clicks(sx); act = (sx[:, :, 3] > 0) | (sx[:, :, SCORE_IDX] > 0)
        if (act & Mb).any() and (~act & Mb).any():
            ra, rn = ctx["real_click_med"]
            lines.append(f"  * median hp+sp+oc in weeks WITH quiz/assessment: real {ra:.0f} vs yours "
                         f"{np.median(c[act & Mb]):.0f}; in weeks without: real {rn:.0f} vs yours "
                         f"{np.median(c[~act & Mb]):.0f}.")
    if rej.get("plan_n"):
        rc = rej["plan_recall_sum"] / rej["plan_n"]
        lines.append(f"  * You filled {100 * rc:.0f}% of the planned qz/sc weeks; "
                     f"{rej.get('plan_mismatch', 0)} students ignored their plan and were discarded. "
                     f"Every planned qz week needs qz > 0 and every planned sc week a score 1-100.")
    return "\n".join(lines)


OPT_SYSTEM = ("You are a prompt optimizer in a GAN-style loop. A generator LLM receives "
              "GUIDELINES plus real example rows and writes synthetic student rows. A "
              "discriminator then tries to tell synthetic rows from real rows.")


def optimize_guidelines(gen, guidelines, history, feedback):
    hist = "\n".join(f"- round {h['round']}: D1 accuracy {h['D1_acc']:.2f}" for h in history[-3:])
    user = (f"Current guidelines:\n{guidelines or '(none yet)'}\n\nHistory (D1 accuracy, "
            f"0.50 is perfect):\n{hist or '(none)'}\n\nDiscriminator report on the latest "
            f"rows:\n{feedback}\n\nWrite improved GUIDELINES (bullet points, at most 150 words) "
            f"so the next rows are indistinguishable from real rows. Output only the guidelines.")
    return gen.chat_batch(OPT_SYSTEM, [user], 400)[0].strip()


# =============================================================================
# 6. PROMPTS
# =============================================================================
def system_prompt(cfg, ctx):
    if cfg.fmt == "temporal":
        wf = week_fields()
        fmt = ("FORMAT - one student per line:\n"
               f"<S=s;Y=y;W=n> w0:{wf} | w1:{wf} | ... | "
               f"w(n-1):{wf} </end>\n"
               f"- Write exactly W weeks, numbered w0 .. w(W-1), five integers per week in the "
               f"order {wf}.\n")
        if cfg.activity_first:
            fmt += ("- Each week starts with the quiz interactions (qz) and the assessment score (sc) "
                    "of that week; then write the clicks (hp, sp, oc) that fit this week: weeks with a "
                    "quiz or an assessment usually have more clicks.\n")
        if cfg.activity_plan and cfg.plan_mode == "template":
            fmt += ("- You get one TEMPLATE line per student. Copy the template and replace every "
                    "placeholder by a number, keep every 0 that is already written:\n"
                    "    _  -> clicks (integer >= 0; active students click in most weeks)\n"
                    "    Q  -> quiz interactions, an integer >= 1\n"
                    "    S  -> assessment score, an integer from 1 to 100\n"
                    "  Example: template  <S=0;Y=0;W=3> w0:_,_,_,0,0 | w1:_,_,_,Q,0 | w2:_,_,_,Q,S </end>\n"
                    "           answer    <S=0;Y=0;W=3> w0:14,3,22,0,0 | w1:9,0,15,31,0 | w2:25,11,40,12,84 </end>\n"
                    "  Clicks (hp, sp, oc) are usually higher in weeks with Q or S.\n")
    else:
        fmt = ("FORMAT - one student per line, as column=value pairs:\n"
               "<S=s;Y=y;W=n> hp_w0=.., hp_w1=.., ..., hp_w(n-1)=.., sp_w0=.., ..., "
               "sc_w(n-1)=.. </end>\n"
               "- Give every column hp,sp,oc,qz,sc for every week index 0 .. W-1.\n")
    rules = ("You generate synthetic records of Open University (OULAD) students for the first "
             "weeks of a course (early-warning window).\n" + fmt +
             "- S = gender code (0/1). Y = final outcome: 1 = withdrew or failed, 0 = passed.\n"
             "- hp = homepage clicks, sp = subpage clicks, oc = course-content clicks, "
             "qz = quiz interactions in that week (integers >= 0).\n"
             "- sc = mean score (0-100) of assessments submitted in that week, 0 if none.\n"
             "- Output ONLY the student lines: no numbering, no explanations, no code fences.\n"
             "- Every student must be NEW and different; never copy or lightly edit an example.\n")
    if cfg.module_aware:
        rules += ("- All students of one request belong to the module named in the request. Modules "
                  "differ a lot (click levels, quiz and assessment weeks); follow the MODULE card.\n")
    if cfg.mode == "full":
        rules += ("- FAIRNESS: S must not influence the numbers. Students with the same "
                  f"{'module and ' if cfg.module_aware else ''}Y must look statistically identical "
                  "for S=0 and S=1.\n")
    if cfg.use_data_card and not cfg.module_aware:
        rules += "\n" + ctx["data_card"] + "\n"
    return rules


def sample_shots(ctx, cfg, rng, module=None):
    d, tr = ctx["data"], ctx["tr"]
    idx = []
    if module is None:
        cells, active = ctx["cell_idx"], ctx["active_cell_idx"]
    else:                                     # v6.1: S x Y cells of this module only
        cells = {c[1:]: ix for c, ix in ctx["mcell_idx"].items() if c[0] == module and len(ix)}
        active = {c[1:]: ix for c, ix in ctx["active_mcell_idx"].items() if c[0] == module}
    for c, ix in cells.items():
        n_act = int(round(cfg.shots_per_cell * cfg.active_shot_frac)) if cfg.activity_plan else 0
        act = active[c]
        pick = list(rng.choice(act, min(n_act, len(act)), replace=False)) if n_act else []
        rest = [i for i in rng.permutation(ix)[:cfg.shots_per_cell * 3] if i not in pick]
        pick += rest[:cfg.shots_per_cell - len(pick)]
        idx += list(tr[np.array(pick, int)])
    rng.shuffle(idx)
    out = []
    for i in idx:
        line = serialize(d["X"][i], d["mask"][i], d["S"][i], d["y"][i], cfg.fmt)
        out.append(line)
    return out


def guidance_text(guidance, module=None):
    """v6.1 guidance = {"_all": text, "<module index>": text}; older runs used a plain string."""
    if not guidance:
        return ""
    if isinstance(guidance, str):
        return guidance
    parts = [guidance.get("_all", "")]
    if module is not None and guidance.get(str(module)):
        parts.append(guidance[str(module)])
    return "\n".join(p for p in parts if p)


def user_prompt(shots, slots, guidance, cfg, module=None, ctx=None):
    g = ""
    gt = guidance_text(guidance, module)
    if gt:
        title = "GUIDELINES" if cfg.optimizer else "FEEDBACK FROM THE DISCRIMINATORS (apply it)"
        g = f"\n{title}:\n{gt}\n"
    if module is not None:
        card = ctx["module_cards"][module] if cfg.use_data_card else ""
        g = (f"\nALL STUDENTS IN THIS REQUEST ARE IN MODULE {MODULES[module]}.\n{card}\n" + g)
        shots_head = f"REAL EXAMPLE STUDENTS (module {MODULES[module]}):\n"
    else:
        shots_head = "REAL EXAMPLE STUDENTS:\n"
    if slots and slots[0][3] is not None and cfg.plan_mode == "template":
        tpl = "\n".join(plan_template(s, y, w, pl) for s, y, w, pl in slots)
        return (shots_head + "\n".join(shots) + "\n" + g +
                f"\nWrite {len(slots)} NEW students, one per line, by filling these templates "
                f"in this order (replace every _, Q and S by a number):\n{tpl}")
    heads = "\n".join(f"<S={s};Y={y};W={w}>" for s, y, w, pl in slots)
    return (shots_head + "\n".join(shots) + "\n" + g +
            f"\nWrite {len(slots)} NEW students, one per line, using exactly these headers "
            f"in this order:\n{heads}")


def draw_slots(ctx, cfg, rng, n, need=None, module=None):
    """need=None: draw cells from the target distribution; otherwise from the
    remaining per-cell need (final generation balances itself).
    v6.1 (module given): S x Y cells of that module; the activity-plan donor comes from the
    same module and outcome (mode full: any gender, so the plan carries no gender signal)."""
    d, tr = ctx["data"], ctx["tr"]
    if module is None:
        cells = list(ctx["cell_prob"].keys()); prob = ctx["cell_prob"]
    else:
        cells = [c for c in ctx["mcell_prob"] if c[0] == module]; prob = ctx["mcell_prob"]
    if need is None:
        p = np.array([prob[c] for c in cells])
    else:
        p = np.array([max(need.get(c, 0), 0) for c in cells], float)
        if p.sum() == 0:
            p = np.array([prob[c] for c in cells])
    p = p / p.sum()
    out = []
    for k in rng.choice(len(cells), n, p=p):
        c = cells[k]
        s, yy = c[-2], c[-1]
        if cfg.activity_plan:
            if module is None:
                pool = ctx["y_idx"][yy] if cfg.label_policy == "parity" else ctx["cell_idx"][(s, yy)]
            else:
                pool = ctx["my_idx"][(module, yy)] if cfg.label_policy == "parity" \
                    else ctx["mcell_idx"][(module, s, yy)]
                if len(pool) == 0:
                    pool = ctx["my_idx"][(module, yy)]
            i = tr[rng.choice(pool)]
            out.append((s, yy, int(d["mask"][i].sum()), plan_of(d["X"][i], d["mask"][i])))
            continue
        wd = ctx["W_marg"] if cfg.label_policy == "parity" else ctx["W_cell"][(s, yy)]
        ws, wp = list(wd.keys()), np.array(list(wd.values()))
        out.append((s, yy, int(rng.choice(ws, p=wp / wp.sum())), None))
    return out


def pick_module(ctx, rng, need=None):
    """v6.1: module of one prompt, proportional to the real module mix (training rounds) or
    to the remaining need (final generation)."""
    mods = ctx["mods"]
    if need is None:
        p = np.array([ctx["module_prob"][g] for g in mods])
    else:
        p = np.array([sum(max(v, 0) for c, v in need.items() if c[0] == g) for g in mods], float)
        if p.sum() == 0:
            p = np.array([ctx["module_prob"][g] for g in mods])
    return int(mods[rng.choice(len(mods), p=p / p.sum())])


# =============================================================================
# 7. ONE GENERATION STEP (batched prompts -> parsed -> filtered rows)
# =============================================================================
def generate_step(ctx, cfg, gen, guidance, rng, novelty, rej, need=None, accept=None):
    users, slot_lists, prompt_mod = [], [], []
    n_req = 0
    for _ in range(cfg.prompts_per_batch):
        g = pick_module(ctx, rng, need) if cfg.module_aware else None
        n = cfg.students_per_prompt
        if need is not None and g is not None:      # do not over-request a nearly full module
            left = sum(max(v, 0) for c, v in need.items() if c[0] == g)
            n = int(min(n, max(1, math.ceil(left * 1.2))))
        slots = draw_slots(ctx, cfg, rng, n, need, module=g)
        slot_lists.append(slots); prompt_mod.append(g); n_req += n
        users.append(user_prompt(sample_shots(ctx, cfg, rng, g), slots, guidance, cfg, g, ctx))
    plans = None
    if cfg.activity_plan and cfg.plan_mode == "constrained":
        plans = [[sl[3] for sl in slots] for slots in slot_lists]
    raw = gen.chat_batch(ctx["system"], users, ctx["max_new_tokens"], plans=plans)
    with open(os.path.join(cfg.OUT_DIR, "raw_samples.txt"), "a") as fh:   # for debugging
        fh.write(f"\n===== {time.strftime('%H:%M:%S')} (first output of this batch, module "
                 f"{MODULES[prompt_mod[0]] if prompt_mod[0] is not None else '-'}) =====\n"
                 + raw[0][:3000] + "\n")
    rows = []
    for text, slots, g in zip(raw, slot_lists, prompt_mod):
        parsed, reasons = parse_generation(text, cfg.fmt, ctx["allowed_W"], ctx["clip_max"])
        for r in reasons:
            rej[r] = rej.get(r, 0) + 1
        gg = -1 if g is None else g
        for x, m, s, y, k in parsed:
            if k >= len(slots):
                rej["extra_student"] = rej.get("extra_student", 0) + 1
                continue
            if cfg.activity_plan:
                sl = slots[k]
                if sl[:3] != (s, y, int(m.sum())):     # counted, kept (as in v4.3)
                    rej["plan_unmatched_header"] = rej.get("plan_unmatched_header", 0) + 1
                else:
                    rc, extra = plan_recall(x, sl[3])
                    rej["plan_n"] = rej.get("plan_n", 0) + 1
                    rej["plan_recall_sum"] = rej.get("plan_recall_sum", 0.0) + float(rc)
                    rej["plan_extra_weeks"] = rej.get("plan_extra_weeks", 0) + extra
                    if rc < cfg.plan_min_recall:
                        rej["plan_mismatch"] = rej.get("plan_mismatch", 0) + 1
                        continue
            why, v = novelty.check(x, m)
            if why is None and accept is not None:
                why = accept(x, m, s, y, gg)
            if why:
                rej[why] = rej.get(why, 0) + 1
                continue
            novelty.add(v)
            rows.append((x, m, s, y, gg))
    rej["requested"] = rej.get("requested", 0) + n_req
    rej["accepted"] = rej.get("accepted", 0) + len(rows)
    return rows


def _row_json(x, m, s, y, g=-1, **extra):
    return json.dumps(dict(x=np.asarray(x).tolist(), m=np.asarray(m).tolist(),
                           s=int(s), y=int(y), g=int(g), **extra))


def _row_load(l):
    r = json.loads(l)
    return (np.array(r["x"], np.float32), np.array(r["m"], np.int8), r["s"], r["y"],
            r.get("g", -1)), r


def _stack(rows):
    return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]),
            np.array([r[2] for r in rows]), np.array([r[3] for r in rows]),
            np.array([r[4] for r in rows]))


# =============================================================================
# 8. ADVERSARIAL PROMPT OPTIMISATION
# =============================================================================
def _p(cfg, name): return os.path.join(cfg.OUT_DIR, name)


def train_loop(ctx, cfg, gen, t_start):
    rng = np.random.default_rng(cfg.seed)
    st = json.load(open(_p(cfg, "train_state.json"))) if os.path.exists(_p(cfg, "train_state.json")) else None
    if st and st.get("finished"):
        _log(cfg, "[train] finished state found -> skipping the adversarial loop")
        return st
    rounds = {}
    if os.path.exists(_p(cfg, "round_rows.jsonl")):
        for l in open(_p(cfg, "round_rows.jsonl")):
            row, meta = _row_load(l); rounds.setdefault(meta["round"], []).append(row)
    if not st:
        st = dict(next_round=0, guidance=None, history=[], best_score=1e9, best_guidance=None,
                  best_round=None, streak=0, converged=False, finished=False, rejections={})
    else:
        _log(cfg, f"[train] RESUMING at round {st['next_round']}")
    novelty = NoveltyFilter(ctx)
    budget = cfg.time_budget_h * 3600 * cfg.train_budget_frac

    for r in range(st["next_round"], cfg.max_rounds):
        if time.time() - t_start > budget:
            _log(cfg, f"[train] training time budget used up at round {r}"); break
        t0 = time.time(); rej = {}
        rows = generate_step(ctx, cfg, gen, st["guidance"], rng, novelty, rej)
        rounds[r] = rows
        with open(_p(cfg, "round_rows.jsonl"), "a") as fh:
            for x, m, s, y, g in rows:
                fh.write(_row_json(x, m, s, y, g, round=r) + "\n")
        pool, k = [], r
        while k >= 0 and r - k < cfg.pool_rounds and (k == r or len(pool) < cfg.min_eval_rows):
            pool += rounds.get(k, []); k -= 1
        for kk, vv in rej.items():
            st["rejections"][kk] = st["rejections"].get(kk, 0) + vv
        if len(pool) < cfg.min_eval_rows:
            _log(cfg, f"[round {r}] accepted={len(rows)} pooled={len(pool)} < {cfg.min_eval_rows}"
                      f" -> collecting more  rej={rej}")
            st["next_round"] = r + 1; json.dump(st, open(_p(cfg, "train_state.json"), "w"), indent=2)
            continue
        sx, sm, sS, sy, sG = _stack(pool)
        sv = build_matrix(sx, sm)
        mg = sG if cfg.module_aware else None
        d1, top = score_D1(ctx, sv, sS, sy, cfg.seed + r, mg)
        if cfg.module_aware:
            d2, li = score_D2_within(sv, sS, sy, sG, cfg.seed + r)
        else:
            d2, li = score_D2(sv, sS, sy, cfg.seed + r)
        use_fair = cfg.mode == "full"
        # v6.1: a within-module AUC below 0.5 on ~100 students is sampling noise (no usable signal),
        # so only gender predictability ABOVE chance is penalised (v4.3: |D2 - 0.5|)
        fair_gap = max(0.0, d2 - 0.5) if cfg.module_aware else abs(d2 - 0.5)
        score = abs(d1 - 0.5) + cfg.fairness_weight * fair_gap
        ok = abs(d1 - 0.5) <= cfg.tol_d1 and (not use_fair or fair_gap <= cfg.tol_d2)
        st["streak"] = st["streak"] + 1 if ok else 0
        Mb = sm.astype(bool)
        qz_pct = float(100 * (sx[:, :, 3][Mb] > 0).mean()); sc_pct = float(100 * (sx[:, :, SCORE_IDX][Mb] > 0).mean())
        plan_rc = rej["plan_recall_sum"] / rej["plan_n"] if rej.get("plan_n") else None
        cpl = coupling_ratio(sx, sm)
        h = dict(round=r, accepted=len(rows), pooled=len(pool), D1_acc=d1, D2_auc=d2,
                 qz_active_pct=qz_pct, sc_active_pct=sc_pct, plan_recall=plan_rc, click_lift=cpl,
                 label_SPD=spd(sy, sS), leak=vec_name(li), D1_top=[vec_name(i) for i, _ in top],
                 score=score, in_band=ok, rejections=rej, minutes=(time.time() - t0) / 60,
                 tok_per_s=gen.tokens_out / max(gen.seconds, 1e-9))
        st["history"].append(h)
        _log(cfg, f"[round {r}] acc={len(rows)}/{rej['requested']} pooled={len(pool)} "
                  f"D1={d1:.3f} D2={d2:.3f} SPD={h['label_SPD']:+.3f} leak={h['leak']} "
                  f"qz%={qz_pct:.1f} sc%={sc_pct:.1f} plan={plan_rc if plan_rc is None else round(plan_rc, 2)} "
                  f"lift={cpl:.2f} (real {ctx['real_click_lift']:.2f}) "
                  f"score={score:.3f} {'IN-BAND' if ok else ''} ({h['minutes']:.1f} min, "
                  f"{h['tok_per_s']:.0f} tok/s)")
        if score < st["best_score"]:     # guidance that PRODUCED this round's data
            st.update(best_score=score, best_guidance=st["guidance"], best_round=r)
        fb = realism_feedback(ctx, d1, top, sx, sm, sy, cfg.tol_d1)
        if cfg.activity_plan:
            fb += "\n" + activity_feedback(ctx, sx, sm, rej)
        if use_fair:
            fb += "\n" + fairness_feedback(ctx, d2, li, sx, sm, sS, sy, cfg.tol_d2, mg)
        n_copy = rej.get("copy_of_real", 0) + rej.get("duplicate_synthetic", 0)
        if n_copy:
            fb += f"\n- DIVERSITY: {n_copy} of your students were copies/duplicates and were discarded. Write new, varied students."
        if cfg.optimizer:
            st["guidance"] = optimize_guidelines(gen, guidance_text(st["guidance"]), st["history"], fb)
        elif cfg.module_aware:
            gd = {"_all": fb}
            for g, txt in module_feedback(ctx, sx, sm, sy, sG, cfg.module_feedback_lines).items():
                gd[str(g)] = txt
            st["guidance"] = gd
        else:
            st["guidance"] = fb
        st["next_round"] = r + 1
        json.dump(st, open(_p(cfg, "train_state.json"), "w"), indent=2)
        if st["streak"] >= cfg.patience and r + 1 >= cfg.min_rounds:
            st["converged"] = True
            _log(cfg, f"[train] CONVERGED at round {r} ({cfg.patience} consecutive rounds in band)")
            break
    if not st["converged"]:
        _log(cfg, f"[train] NOT converged. Using best guidance from round {st['best_round']} "
                  f"(score {st['best_score']:.3f}). Report this honestly.")
    st["finished"] = True
    json.dump(st, open(_p(cfg, "train_state.json"), "w"), indent=2)
    return st


# =============================================================================
# 9. FINAL GENERATION (balanced, filtered, resumable, time-boxed)
# =============================================================================
def final_generation(ctx, cfg, gen, guidance, t_start):
    rng = np.random.default_rng(cfg.seed + 999)
    path = _p(cfg, "synthetic_rows.jsonl")
    probs = ctx["mcell_prob"] if cfg.module_aware else ctx["cell_prob"]
    target = {c: int(round(cfg.n_synthetic * p)) for c, p in probs.items()}
    key = (lambda s, y, g: (g, s, y)) if cfg.module_aware else (lambda s, y, g: (s, y))
    have = {c: 0 for c in target}
    zero_have = {0: 0, 1: 0}
    y_target = {yy: sum(v for c, v in target.items() if c[-1] == yy) for yy in (0, 1)}
    zero_cap = {yy: int(math.ceil((ctx["zero_share"][yy] + cfg.zero_cap_margin) * y_target[yy]))
                for yy in (0, 1)}
    novelty = NoveltyFilter(ctx)
    if os.path.exists(path):
        for l in open(path):
            (x, m, s, y, g), _ = _row_load(l)
            have[key(s, y, g)] += 1; zero_have[y] += int(x.sum() == 0)
            novelty.add(flat_log(x[None], m[None])[0])
    rej = json.load(open(_p(cfg, "rejections_final.json"))) if os.path.exists(_p(cfg, "rejections_final.json")) else {}
    _log(cfg, f"[final] {len(target)} cells, target total {sum(target.values())}, already "
              f"{sum(have.values())}, zero cap {zero_cap}")

    def accept(x, m, s, y, g=-1):    # last check; counts the row when accepted
        c = key(s, y, g)
        if have.get(c, 0) >= target.get(c, 0):
            return "cell_full"
        if x.sum() == 0 and zero_have[y] >= zero_cap[y]:
            return "zero_cap"
        have[c] += 1; zero_have[y] += int(x.sum() == 0)
        return None

    stalls = 0
    while sum(have.values()) < sum(target.values()):
        left = cfg.time_budget_h * 3600 - (time.time() - t_start)
        if left < 15 * 60:
            _log(cfg, "[final] time budget reached -> stopping with what we have"); break
        need = {c: target[c] - have[c] for c in target}
        rows = generate_step(ctx, cfg, gen, guidance, rng, novelty, rej, need=need, accept=accept)
        with open(path, "a") as fh:
            for x, m, s, y, g in rows:
                fh.write(_row_json(x, m, s, y, g) + "\n")
        json.dump(rej, open(_p(cfg, "rejections_final.json"), "w"), indent=2)
        stalls = stalls + 1 if not rows else 0
        if stalls >= 5:
            _log(cfg, "[final] 5 empty batches in a row -> stopping"); break
        _log(cfg, f"[final] {sum(have.values())}/{sum(target.values())}  (+{len(rows)}; "
                  f"{gen.tokens_out / max(gen.seconds, 1e-9):.0f} tok/s)")
    return finalize(ctx, cfg)


def finalize(ctx, cfg):
    recs = [_row_load(l)[0] for l in open(_p(cfg, "synthetic_rows.jsonl"))]
    SX, SM, SS, SY, SG = _stack(recs)
    SM = SM.astype(np.int8); SS = SS.astype(np.int8); SY = SY.astype(np.int8); SG = SG.astype(np.int8)
    arrs = [("synth_X_seq", SX), ("synth_mask", SM), ("synth_S_gender", SS), ("synth_y", SY)]
    if cfg.module_aware:
        arrs.append(("synth_module", SG))
    for n, a in arrs:
        np.save(_p(cfg, f"{n}.npy"), a)
    rows = []
    for i in range(len(SX)):
        for w in np.where(SM[i] == 1)[0]:
            r = dict(synth_id=i, week=int(w), S_gender=int(SS[i]), label=int(SY[i]),
                     code_module=MODULES[SG[i]] if SG[i] >= 0 else "")
            r.update({f: float(SX[i, w, j]) for j, f in enumerate(FEATURES)})
            rows.append(r)
    pd.DataFrame(rows).to_csv(_p(cfg, "synthetic_weekly_long.csv"), index=False)
    # final check: D1 / D2 on the delivered data set
    sv = build_matrix(SX, SM)
    d1, _ = score_D1(ctx, sv, SS, SY, cfg.seed)
    d2, li = score_D2(sv, SS, SY, cfg.seed)
    d = ctx["data"]; tr = ctx["tr"]
    chk = dict(version="v7", n_real=len(ctx["tr"]), n_train_all=ctx["n_train_all"], mode=cfg.mode, cohort=cfg.cohort, n=len(SX), D1_acc=d1, D2_auc=d2,
               D2_leak=vec_name(li), real_D2_auc=ctx["real_D2_auc"],
               week_order=week_fields(), module_aware=cfg.module_aware,
               click_lift=coupling_ratio(SX, SM), real_click_lift=ctx["real_click_lift"],
               label_SPD_synth=spd(SY, SS), label_SPD_real=spd(d["y"][tr], d["S"][tr]),
               female_rate=float(SS.mean()), pos_rate=float(SY.mean()),
               pos_rate_F=float(SY[SS == 1].mean()), pos_rate_M=float(SY[SS == 0].mean()),
               weeks=dict(zip(*[a.tolist() for a in np.unique(SM.sum(1), return_counts=True)])),
               all_zero_share={yy: float((SX[SY == yy].sum((1, 2)) == 0).mean()) for yy in (0, 1)},
               qz_active_weeks_pct=float(100 * (SX[:, :, 3][SM.astype(bool)] > 0).mean()),
               sc_active_weeks_pct=float(100 * (SX[:, :, SCORE_IDX][SM.astype(bool)] > 0).mean()),
               real_qz_active_weeks_pct=ctx["real_rates"]["qz"],
               real_sc_active_weeks_pct=ctx["real_rates"]["sc"])
    if cfg.module_aware:
        d1m, _ = score_D1(ctx, sv, SS, SY, cfg.seed, SG)
        d2w, liw = score_D2_within(sv, SS, SY, SG, cfg.seed)
        Gt = d["G"][tr]
        chk.update(D1_acc_module_matched=d1m, D2_within=d2w, D2_within_leak=vec_name(liw),
                   real_D2_within=ctx["real_D2_within"],
                   module_share={MODULES[g]: float((SG == g).mean()) for g in ctx["mods"]},
                   real_module_share={MODULES[g]: float((Gt == g).mean()) for g in ctx["mods"]},
                   female_share_by_module={MODULES[g]: float(SS[SG == g].mean()) for g in ctx["mods"]
                                           if (SG == g).any()},
                   pos_rate_by_module={MODULES[g]: float(SY[SG == g].mean()) for g in ctx["mods"]
                                       if (SG == g).any()},
                   qz_pct_by_module={MODULES[g]: float(100 * (SX[SG == g][:, :, 3][SM[SG == g].astype(bool)] > 0).mean())
                                     for g in ctx["mods"] if (SG == g).any()},
                   real_qz_pct_by_module={MODULES[g]: float(100 * (d["X"][tr][Gt == g][:, :, 3][d["mask"][tr][Gt == g].astype(bool)] > 0).mean())
                                          for g in ctx["mods"]})
    rf = _p(cfg, "rejections_final.json")
    if os.path.exists(rf):
        rj = json.load(open(rf))
        if rj.get("plan_n"):
            chk["plan_recall_final"] = rj["plan_recall_sum"] / rj["plan_n"]
            chk["plan_mismatch_final"] = rj.get("plan_mismatch", 0)
    save_json(chk, _p(cfg, "final_check.json"))
    _log(cfg, f"[final] saved {len(SX)} students. check: {json.dumps(chk, default=str)}")
    return dict(X=SX, mask=SM, S=SS, y=SY)


# =============================================================================
# MAIN
# =============================================================================
def run(cfg: Config):
    cfg.resolve()
    set_week_order(cfg.activity_first)
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    save_json(asdict(cfg), _p(cfg, "config.json"))
    t_start = time.time()
    np.random.seed(cfg.seed)
    ctx = build_context(cfg)
    gen = make_generator(cfg, ctx)
    ctx["system"] = system_prompt(cfg, ctx)
    # output length: tokens of a long real student x students per prompt (+25%)
    d = ctx["data"]
    longest = [serialize(d["X"][i], d["mask"][i], 0, 0, cfg.fmt)
               for i in ctx["tr"][np.argsort(-d["X"][ctx["tr"]].sum((1, 2)))[:20]]]
    per = max(gen.n_tokens(s) for s in longest)
    ctx["max_new_tokens"] = int(per * cfg.students_per_prompt * 1.25) + 64
    _log(cfg, f"[run] v7 n_real={cfg.n_real or 'all'} split_seed={cfg.split_seed} module_aware={cfg.module_aware} week_order={week_fields()} plan_mode={cfg.plan_mode} mode={cfg.mode} fmt={cfg.fmt} optimizer={cfg.optimizer} activity_plan={cfg.activity_plan} "
              f"max_new_tokens={ctx['max_new_tokens']}")
    _log(cfg, "\n==== ADVERSARIAL PROMPT OPTIMISATION ====")
    st = train_loop(ctx, cfg, gen, t_start)
    _log(cfg, "\n==== FINAL GENERATION ====")
    synth = final_generation(ctx, cfg, gen, st["best_guidance"], t_start)
    _log(cfg, f"[run] done in {(time.time() - t_start) / 3600:.2f} h")
    return synth, st


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        if k in ("fmt", "optimizer"):
            continue
        ap.add_argument(f"--{k}", type=type(v) if not isinstance(v, bool) else
                        (lambda s: s.lower() in ("1", "true", "yes")), default=v)
    run(Config(**vars(ap.parse_args())))
