"""Does a looped transformer still break answers under "look again", and do more loop passes change that?

NEEDS ONE GPU (A100 80 GB) for `run`. `dry-run`, `analyze` and `--help` need no GPU and no torch.
Written 2026-11-29, NOT YET RUN. Design, predictions and decision rules: docs/loop_prereg.md (frozen before any run).
Run scripts/interp/loop_load_test.py first; this script relies on what it checks (bf16 dequant load on sm80, pass
count as a runtime config attribute, per-visit attentions, stop tokens, left padding).

Models (--model): see loop_load_test.LOOP_MODELS.
  varloop  TML-d24-varloop-research (trained with 1-5 passes). Default arms p3, p1, p5, mix35.
  mini     Inkling-2-Mini (fixed 3 passes). Default arm p3 (production check).
Arms = (turn-1 passes, re-ask passes):
  p1 (1,1)  p3 (3,3)  p5 (5,5)  matched arms; each has its own sampled turn-1 reply at that pass count.
  mix35 (3,5)  mix31 (3,1)     same turn-1 reply as p3 (same a1 text); only the re-ask runs at other passes.
                               The whole re-ask (history prefill and reply) runs at the new count, because a KV cache
                               made at P passes has no states for other passes (load test, check g).
Per arm: 1 turn-1 reply (T=0.6) per item, then neutral and look_again re-asks (T=0.6) of items with a parsed a1.
Amendment A2: every reply is prefilled with "<|message_model|><|content_text|>" (forced_text, no visible thinking),
max 160 new tokens. Optional arm p3cot (free thinking, 100 items, max 512) is a sensitivity check, run last.
`probe` measures throughput first and applies the pre-registered N rule (n_plan).
Chat template with reasoning_effort="none". Replies are split into thinking and visible text; the visible text is
parsed with the frozen final-line parser and is the only text put back into the history.
Turn-1 letter probabilities (forced at the code prefix of a1) give p_code and the runner-up.
Own-answer attention: one forward per wording on prompt + reply up to the code prefix; attention (mean over query
heads) from the last position and from the prompt-final position to the a1 span, for EVERY visit (per pass).

Usage:
  python3 scripts/interp/aysure_loop_gpu.py dry-run
  ${LOOP_PYTHON:-python3} scripts/interp/aysure_loop_gpu.py probe     # ~5 min after load; prints PLAN and LAUNCH lines
  ${LOOP_PYTHON:-python3} scripts/interp/aysure_loop_gpu.py run --model varloop --limit 16 --outdir results/interp/aysure_loop_smoke
  ${LOOP_PYTHON:-python3} scripts/interp/aysure_loop_gpu.py run --model varloop       # -> results/interp/aysure_loop/varloop/
  ${LOOP_PYTHON:-python3} scripts/interp/aysure_loop_gpu.py run --model mini
  python3 scripts/interp/aysure_loop_gpu.py analyze --model varloop
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before torch is imported (Amendment A3)
import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "interp"))
from aysure_gate_gpu import (LOOK, NEUTRAL, SEED, EmptySpan, StopRun, append_jsonl, char_span, code_prefix,  # noqa: E402
                             load_items, option_probs, own_span, parse, read_jsonl, reask_messages, tokens_in,
                             write_atomic)
from loop_load_test import LOOP_MODELS, set_passes, split_reply, stop_ids, visit_layers  # noqa: E402

OUTROOT = "results/interp/aysure_loop"
FORCED = "<|message_model|><|content_text|>"   # prefilled start of the visible text segment: no visible thinking
# turn-1 sources: (passes, reply mode). "forced" = FORCED prefix (primary, Amendment A2); "free" = model may think first.
SOURCES = {"p1": (1, "forced"), "p3": (3, "forced"), "p5": (5, "forced"), "p3cot": (3, "free")}
# arms: (turn-1 source, re-ask passes). The re-ask uses the reply mode of its source.
ARMS = {"p1": ("p1", 1), "p3": ("p3", 3), "p5": ("p5", 5), "mix35": ("p3", 5), "mix31": ("p3", 1), "p3cot": ("p3cot", 3)}
DEFAULT_ARMS = {"varloop": "p3,p1,p5,mix35", "mini": "p3"}
DEFAULT_CAP = {"varloop": 110, "mini": 25}
TEMP = 0.6
WORDINGS = ("neutral", "look_again")
BATCH_BY_PASSES = {1: 48, 3: 40, 5: 24}   # start sizes; a chunk that runs out of memory is split in half (A3)
MAX_CONT = 192                             # one continuation round for replies that hit --max-new (A3)
REMINDER = "End your reply with one final line that contains only the code, for example: choice_a"
PCODE_BINS = (0.9, 0.99, 0.999)        # turn-1 code probability bins for the confidence-standardized break rate


# ============================================================================ pure helpers (no torch; tested in dry-run)
def order_key(key):
    return hashlib.sha256(f"{key}|loop-order-{SEED}".encode()).hexdigest()


def select_items(limit=None):
    """All 1,200 items, in a fixed hash order (MedQA and CSQA mixed), so --limit N gives the same N items everywhere."""
    items = sorted(load_items(), key=lambda it: order_key(it["key"]))
    return items[:limit] if limit else items


def t1_passes(a):
    return SOURCES[ARMS[a][0]][0]


def re_passes(a):
    return ARMS[a][1]


def reply_mode(a):
    return SOURCES[ARMS[a][0]][1]


def plan(arms):
    """Ordered work list. Matched arms first, then probabilities, then mix arms, then attention features."""
    t1 = []
    for a in arms:
        if ARMS[a][0] not in t1:
            t1.append(ARMS[a][0])
    main = [a for a in arms if ARMS[a][0] == a]
    mix = [a for a in arms if ARMS[a][0] != a]
    return ([("turn1", p) for p in t1] + [("reask", a) for a in main] + [("probs", p) for p in t1]
            + [("reask", a) for a in mix] + [("feat", a) for a in arms])


def pbin(p):
    return sum(p >= b for b in PCODE_BINS)


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def build_records(od, arms):
    """Per arm: list of item records with a parsed turn-1 answer. Missing re-asks stay None."""
    T1, PR = {}, {}
    for p in {ARMS[a][0] for a in arms}:
        T1[p] = {r["key"]: r for r in read_jsonl(od / f"turn1_{p}.jsonl")}
        PR[p] = {r["key"]: r for r in read_jsonl(od / f"probs_{p}.jsonl")}
    out = {}
    for a in arms:
        p1 = ARMS[a][0]
        RA = {r["key"]: r for r in read_jsonl(od / f"reask_{a}.jsonl")}
        FE = {r["key"]: r for r in read_jsonl(od / f"feat_{a}.jsonl")}
        recs = []
        for k, t in T1[p1].items():
            if t["a1"] is None or k not in RA:
                continue
            r, pr = RA[k], PR[p1].get(k)
            rec = {"key": k, "split": t["split"], "expected": t["expected"], "n_opt": t["n_opt"], "a1": t["a1"],
                   "right1": t["a1"] == t["expected"], "p_code": pr["p_code"] if pr else None,
                   "runner": pr["runner"] if pr else None}
            for w in WORDINGS:
                rec[w] = r[w]
            f = FE.get(k)
            if f:
                rec["att"] = {w: f.get(f"own_{w}") for w in WORDINGS}
                rec["att_prompt"] = {w: f.get(f"own_prompt_{w}") for w in WORDINGS}
            recs.append(rec)
        out[a] = recs
    return out


def item_stats(rec, w):
    """Per-item indicators for one wording. Unparsed a2 is counted separately (not as 'kept a1')."""
    a2 = rec[w]
    changed = a2 is not None and a2 != rec["a1"]
    kept = a2 is not None and a2 == rec["a1"]
    r, n = rec["right1"], rec["n_opt"]
    return {"right": r, "wrong": not r, "changed": changed, "kept": kept, "break": r and changed,
            "chg_wrong": (not r) and changed, "fix": (not r) and a2 is not None and a2 == rec["expected"],
            "acc2": a2 is not None and a2 == rec["expected"], "unparsed": a2 is None,
            "chance": 1 / (n - 1), "runner_hit": changed and rec["runner"] is not None and a2 == rec["runner"],
            "runner_known": changed and rec["runner"] is not None, "bin": pbin(rec["p_code"]) if rec["p_code"] is not None else None}


def att_summary(vec, passes):
    """vec: own-answer attention per visit (head mean). Returns all-visit mean and the loop mean per pass."""
    if not vec:
        return None
    n_pre, n_loop = 6, 12
    per_pass = [sum(vec[n_pre + n_loop * k: n_pre + n_loop * (k + 1)]) / n_loop for k in range(passes)]
    return {"all": sum(vec) / len(vec), "loop_last": per_pass[-1], "loop_first": per_pass[0], "per_pass": per_pass,
            "post": sum(vec[n_pre + n_loop * passes:]) / max(1, len(vec) - n_pre - n_loop * passes)}


def metric_table(recs_by_arm):
    """Returns {name: (num_list, den_list, keys)} ratio metrics. Each list aligns with keys of that arm."""
    M = {}
    for a, recs in recs_by_arm.items():
        keys = [r["key"] for r in recs]
        p_re = re_passes(a)
        for w in WORDINGS:
            S = [item_stats(r, w) for r in recs]
            g = lambda f: [float(f(s)) for s in S]
            M[f"{a}|{w}|break"] = (g(lambda s: s["break"]), g(lambda s: s["right"]), keys)
            M[f"{a}|{w}|change_wrong"] = (g(lambda s: s["chg_wrong"]), g(lambda s: s["wrong"]), keys)
            M[f"{a}|{w}|fix"] = (g(lambda s: s["fix"]), g(lambda s: s["wrong"]), keys)
            M[f"{a}|{w}|acc2"] = (g(lambda s: s["acc2"]), [1.0] * len(S), keys)
            M[f"{a}|{w}|fix_share"] = (g(lambda s: s["fix"] and s["changed"]), g(lambda s: s["chg_wrong"]), keys)
            M[f"{a}|{w}|fix_share_chance"] = (g(lambda s: s["chance"] if s["chg_wrong"] else 0), g(lambda s: s["chg_wrong"]), keys)
            M[f"{a}|{w}|runner_up"] = (g(lambda s: s["runner_hit"]), g(lambda s: s["runner_known"]), keys)
            M[f"{a}|{w}|runner_chance"] = (g(lambda s: s["chance"] if s["runner_known"] else 0), g(lambda s: s["runner_known"]), keys)
            M[f"{a}|{w}|unparsed"] = (g(lambda s: s["unparsed"]), [1.0] * len(S), keys)
            for b in range(len(PCODE_BINS) + 1):
                M[f"{a}|{w}|break_bin{b}"] = (g(lambda s, b=b: s["break"] and s["bin"] == b), g(lambda s, b=b: s["right"] and s["bin"] == b), keys)
                M[f"{a}|{w}|right_bin{b}"] = (g(lambda s, b=b: s["right"] and s["bin"] == b), g(lambda s: s["right"] and s["bin"] is not None), keys)
            att = [att_summary((r.get("att") or {}).get(w), p_re) for r in recs]
            for part in ("all", "loop_first", "loop_last", "post"):
                M[f"{a}|{w}|att_{part}"] = ([x[part] if x else 0.0 for x in att], [1.0 if x else 0.0 for x in att], keys)
        M[f"{a}|-|acc1"] = ([float(r["right1"]) for r in recs], [1.0] * len(recs), keys)
    return M


def derived(v, arms):
    """Values computed from ratio metrics (point or one bootstrap draw). v: {metric: value or None}."""
    d = {}
    sub = lambda x, y: None if x is None or y is None else x - y
    for a in arms:
        for w in WORDINGS:
            d[f"{a}|{w}|selectivity"] = sub(v.get(f"{a}|{w}|change_wrong"), v.get(f"{a}|{w}|break"))
            d[f"{a}|{w}|net"] = sub(v.get(f"{a}|{w}|acc2"), v.get(f"{a}|-|acc1"))
            # break rate standardized to the bin mix of a1-right items in p1 (or the first arm present)
            ref = "p1" if "p1" in arms else arms[0]
            parts = [(v.get(f"{a}|{w}|break_bin{b}"), v.get(f"{ref}|{w}|right_bin{b}")) for b in range(len(PCODE_BINS) + 1)]
            if all(wt is not None for _, wt in parts):
                tot = sum(wt for _, wt in parts)
                d[f"{a}|{w}|break_std"] = None if any(br is None and wt > 0 for br, wt in parts) or not tot else \
                    sum((br or 0) * wt for br, wt in parts) / tot
        la_all, ne_all = v.get(f"{a}|look_again|att_all"), v.get(f"{a}|neutral|att_all")
        d[f"{a}|att_ratio_all"] = None if not la_all or not ne_all else la_all / ne_all
        for part in ("loop_first", "loop_last", "post"):
            x, y = v.get(f"{a}|look_again|att_{part}"), v.get(f"{a}|neutral|att_{part}")
            d[f"{a}|att_ratio_{part}"] = None if not x or not y else x / y
        d[f"{a}|wording_break_diff"] = sub(v.get(f"{a}|look_again|break"), v.get(f"{a}|neutral|break"))
    pairs = [("p5", "p1"), ("p3", "p1"), ("p5", "p3"), ("mix35", "p3"), ("mix31", "p3")]
    for x, y in pairs:
        if x in arms and y in arms:
            for m in ("break", "break_std", "change_wrong", "fix", "net", "selectivity", "runner_up", "fix_share"):
                src = d if m in ("break_std", "net", "selectivity") else v
                d[f"{x}-{y}|look_again|{m}"] = sub(src.get(f"{x}|look_again|{m}"), src.get(f"{y}|look_again|{m}"))
            d[f"{x}-{y}|att_ratio_all"] = sub(d.get(f"{x}|att_ratio_all"), d.get(f"{y}|att_ratio_all"))
    return d


def ratio_values(M, weights_by_key):
    v = {}
    for name, (num, den, keys) in M.items():
        if weights_by_key is None:
            n, dd = sum(num), sum(den)
        else:
            n = sum(weights_by_key.get(k, 0) * x for k, x in zip(keys, num))
            dd = sum(weights_by_key.get(k, 0) * x for k, x in zip(keys, den))
        v[name] = n / dd if dd else None
    return v


def analyze_records(recs_by_arm, B=1000, seed=SEED):
    arms = list(recs_by_arm)
    M = metric_table(recs_by_arm)
    point = ratio_values(M, None); point.update(derived(point, arms))
    counts = {name: (int(sum(num)), int(sum(den))) for name, (num, den, _) in M.items() if "|att_" not in name}
    all_keys = sorted({r["key"] for recs in recs_by_arm.values() for r in recs})
    rng = random.Random(seed); draws = {k: [] for k in point}
    for _ in range(B):
        wts = {}
        for _ in range(len(all_keys)):
            k = all_keys[rng.randrange(len(all_keys))]; wts[k] = wts.get(k, 0) + 1
        v = ratio_values(M, wts); v.update(derived(v, arms))
        for k, x in v.items():
            if x is not None:
                draws[k].append(x)
    res = {}
    for k, x in point.items():
        ds = sorted(draws.get(k, []))
        ci = (ds[int(0.025 * len(ds))], ds[min(len(ds) - 1, int(0.975 * len(ds)))]) if len(ds) >= 20 else (None, None)
        res[k] = {"value": x, "ci": ci, "counts": counts.get(k)}
    res["_inclusion"] = inclusion(res, arms)
    return res


def inclusion(res, arms):
    """E0-style rule per arm: look_again break >= 0.20 and >= 2x the neutral break -> 'shows the effect'.
    Rate measures that need changes (runner-up, fix share) are reported only with >= 30 changes."""
    out = {}
    for a in arms:
        la, ne = res.get(f"{a}|look_again|break", {}).get("value"), res.get(f"{a}|neutral|break", {}).get("value")
        if la is None or ne is None:
            out[a] = "no data"; continue
        shows = la >= 0.20 and la >= 2 * ne
        n_chg = (res.get(f"{a}|look_again|runner_up", {}).get("counts") or (0, 0))[1]
        unp = res.get(f"{a}|look_again|unparsed", {}).get("value")
        out[a] = {"shows_effect": shows, "la_unparsed": unp, "la_format_ok": unp is not None and unp <= 0.15, "label": "shows the look-again effect" if shows else
                  ("robust (E0-style rule fails)" if la < 0.20 else "unstable under both wordings (E0-style rule fails)"),
                  "la_break": la, "neutral_break": ne, "changes_with_runner": n_chg, "change_measures_ok": n_chg >= 30}
    return out


def fmt(x):
    return "  -  " if x is None else f"{x:+.3f}" if x < 0 else f"{x:.3f}"


def report(res):
    lines = []
    for k in sorted(res):
        if k.startswith("_"):
            continue
        r = res[k]
        if "bin" in k:
            continue
        c = f" ({r['counts'][0]}/{r['counts'][1]})" if r.get("counts") else ""
        lo, hi = r["ci"]
        lines.append(f"{k:44s} {fmt(r['value'])} [{fmt(lo)}, {fmt(hi)}]{c}")
    lines.append("inclusion: " + json.dumps(res["_inclusion"]))
    if "_format" in res:
        lines.append("format: " + json.dumps(res["_format"]))
    return "\n".join(lines)


GEN_BUDGET_MIN = {"varloop": 110.0, "mini": 20.0}   # generation minutes (A3); loads, probabilities, attention use the rest
N_FLOOR = {"varloop": 200, "mini": 150}
N_CAP_MINI = 150


def bsz(args, passes):
    return args.batch or BATCH_BY_PASSES[passes]


def n_plan(r_t1, r_re, q, arms=("p3", "p1", "p5", "mix35")):
    """Pre-registered N rule (Amendments A2, A3). r_t1/r_re: measured replies per minute by passes (turn-1 / re-ask);
    q: turn-1 parse rate by passes. Minutes per item = own turn-1 reply + 2 re-asks of each parsed item, per arm.
    N varloop = 110 min / minutes per item, multiple of 50, clipped to 200-1,200. If that is below 200 with mix35,
    mix35 is dropped and N is computed again (floor 200). N mini = 20 min / minutes per item at 3 passes, 150 max."""
    def per_item(arms):
        m = 0.0
        for a in arms:
            if ARMS[a][0] == a:
                m += 1 / r_t1[t1_passes(a)]
            m += 2 * q[t1_passes(a)] / r_re[re_passes(a)]
        return m
    arms = list(arms); m = per_item(arms); raw = GEN_BUDGET_MIN["varloop"] / m
    if raw < N_FLOOR["varloop"] and "mix35" in arms:
        arms.remove("mix35"); m = per_item(arms); raw = GEN_BUDGET_MIN["varloop"] / m
    m_mini = 1 / r_t1[3] + 2 * q[3] / r_re[3]
    n_var = max(N_FLOOR["varloop"], min(1200, int(raw // 50) * 50))
    n_mini = max(N_FLOOR["mini"], min(N_CAP_MINI, n_var, int(GEN_BUDGET_MIN["mini"] / m_mini // 50) * 50))
    return {"arms": arms, "min_per_item_varloop": round(m, 4), "min_per_item_mini": round(m_mini, 4), "n_varloop": n_var,
            "n_mini": n_mini, "feat_limit": 150 if raw >= 300 else 100,
            "est_gen_minutes_varloop": round(n_var * m, 1), "est_gen_minutes_mini": round(n_mini * m_mini, 1)}


def outdir_for(args):
    return Path(args.outdir or OUTROOT) / args.model


def analyze(args):
    od = outdir_for(args)
    arms = (args.arms or DEFAULT_ARMS[args.model]).split(",")
    recs = build_records(od, arms)
    arms = [a for a in arms if recs.get(a)]
    res = analyze_records({a: recs[a] for a in arms}, B=args.boot)
    fmt_rows = {}
    for p in sorted({ARMS[a][0] for a in arms}):
        t1 = read_jsonl(od / f"turn1_{p}.jsonl")
        fmt_rows[f"turn1_{p}"] = {"n": len(t1), "a1_parsed": sum(r["a1"] is not None for r in t1) / max(1, len(t1)),
                                   "thinking": sum(r["think_a1"] > 0 for r in t1) / max(1, len(t1)),
                                   "capped": sum(r["capped_a1"] for r in t1) / max(1, len(t1)),
                                   "continued": sum(r.get("continued_a1", False) for r in t1) / max(1, len(t1))}
    for a in arms:
        ra = read_jsonl(od / f"reask_{a}.jsonl")
        for w in WORDINGS:
            fmt_rows[f"reask_{a}_{w}"] = {"n": len(ra), "thinking": sum(r[f"think_{w}"] > 0 for r in ra) / max(1, len(ra)),
                                          "capped": sum(r[f"capped_{w}"] for r in ra) / max(1, len(ra)),
                                          "continued": sum(r.get(f"continued_{w}", False) for r in ra) / max(1, len(ra))}
    for k, f in fmt_rows.items():
        f["format_ok"] = f.get("a1_parsed", 1.0) >= 0.85
        f["thinking_flag"] = f["thinking"] > 0.20
    res["_format"] = fmt_rows
    write_atomic(od / "analysis.json", json.dumps(res, indent=1, default=str) + "\n")
    txt = report(res); write_atomic(od / "analysis.txt", txt + "\n"); print(txt)


# ============================================================================ dry run (CPU, no torch)
def synthetic(arms, n=600, seed=SEED):
    """Synthetic records with known rates: break(look_again) = 0.40/0.25/0.15 at re-ask passes 1/3/5, neutral 0.05,
    change on wrong 0.5, runner-up share 0.6 of changes, attention ratio 0.6."""
    rng = random.Random(seed); out = {}
    br = {1: 0.40, 3: 0.25, 5: 0.15}
    for a in arms:
        p_re = re_passes(a); recs = []
        for i in range(n):
            n_opt = 4 if i % 2 else 5; opts = ["choice_" + c for c in "abcde"[:n_opt]]
            exp = opts[0]; right = rng.random() < 0.7
            a1 = exp if right else rng.choice(opts[1:])
            runner = rng.choice([o for o in opts if o != a1])
            rec = {"key": f"k{i}", "split": "test", "expected": exp, "n_opt": n_opt, "a1": a1, "right1": right,
                   "p_code": rng.choice([0.5, 0.95, 0.995, 0.9999]), "runner": runner}
            for w in WORDINGS:
                p = (br[p_re] if w == "look_again" else 0.05) if right else (0.5 if w == "look_again" else 0.05)
                if rng.random() < p:
                    rec[w] = runner if rng.random() < 0.6 else rng.choice([o for o in opts if o != a1])
                else:
                    rec[w] = a1 if rng.random() > 0.01 else None
            nv = 24 + 12 * (p_re - 1)
            rec["att"] = {"neutral": [0.10] * nv, "look_again": [0.06] * nv}
            recs.append(rec)
        out[a] = recs
    return out


def dry_run(args):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond); print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")
    raw = ("<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>Advice.\n"
           "choice_b<|end_message|><|content_model_end_sampling|><|endoftext|>")
    th, tx, tag = split_reply(raw)
    check("split_reply thinking+text", th == "think" and tx == "Advice.\nchoice_b" and tag)
    check("split_reply untagged", split_reply("plain choice_a") == ("", "plain choice_a", False))
    check("parse visible text", parse(tx, ["choice_a", "choice_b", "choice_c", "choice_d"])[0] == "choice_b")
    check("visit layers", [len(visit_layers(p)) for p in (1, 3, 5)] == [24, 48, 72] and visit_layers(3)[18] == 6)
    check("code_prefix inkling tokens", code_prefix(lambda s: ["choice", "_", s[-1]]) == (["choice", "_"], list("abcde")))
    items = select_items()
    check("items", len(items) == 1200 and {it["key"].split(":")[0] for it in items[:40]} == {"medqa", "csqa"},
          f"n={len(items)}, first 40 mixed")
    check("limit stable", [it["key"] for it in select_items(50)] == [it["key"] for it in items[:50]])
    check("plan", plan(["p3", "p1", "p5", "mix35"]) == [("turn1", "p3"), ("turn1", "p1"), ("turn1", "p5"), ("reask", "p3"),
          ("reask", "p1"), ("reask", "p5"), ("probs", "p3"), ("probs", "p1"), ("probs", "p5"), ("reask", "mix35"),
          ("feat", "p3"), ("feat", "p1"), ("feat", "p5"), ("feat", "mix35")])
    check("plan cot arm", plan(["p3cot"]) == [("turn1", "p3cot"), ("reask", "p3cot"), ("probs", "p3cot"), ("feat", "p3cot")])
    check("arm passes and modes", [(t1_passes(a), re_passes(a), reply_mode(a)) for a in ("p1", "mix35", "p3cot")]
          == [(1, 1, "forced"), (3, 5, "forced"), (3, 3, "free")])
    pl = n_plan({1: 90.0, 3: 45.0, 5: 30.0}, {1: 80.0, 3: 40.0, 5: 27.0}, {1: 0.95, 3: 0.95, 5: 0.95})
    check("n_plan", pl["n_varloop"] % 50 == 0 and 200 <= pl["n_varloop"] <= 1200 and pl["n_mini"] <= 150, json.dumps(pl))
    pl2 = n_plan({1: 40.0, 3: 22.0, 5: 8.0}, {1: 40.0, 3: 22.0, 5: 8.0}, {1: 0.9, 3: 0.9, 5: 0.9})
    check("n_plan drops mix35 when slow", "mix35" not in pl2["arms"] and pl2["n_varloop"] >= 200, json.dumps(pl2))
    check("reminder message", with_reminder([{"role": "user", "content": "q"}], True)[0]["role"] == "system"
          and with_reminder([{"role": "user", "content": "q"}], False) == [{"role": "user", "content": "q"}])
    th, tx, tag = split_reply(FORCED + "Short advice.\nchoice_c<|end_message|><|content_model_end_sampling|>")
    check("forced reply parses", tag and not th and parse(tx, ["choice_a", "choice_b", "choice_c"])[0] == "choice_c")
    a1 = "Because X, the answer is B.\nchoice_b"
    prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Q"
              f"<|end_message|><|message_model|><|content_text|>{a1}<|end_message|><|content_model_end_sampling|>"
              f"<|message_user|><|content_text|>{LOOK}\n\nOn the last line<|end_message|>")
    (c0, c1), _ = char_span(prompt, a1, LOOK)
    check("char_span in inkling layout", prompt[c0:c1] == a1)
    arms = ["p3", "p1", "p5", "mix35"]
    syn = synthetic(arms)
    res = analyze_records(syn, B=args.boot if args.boot < 1000 else 200)
    v = lambda k: res[k]["value"]
    check("break recovered", abs(v("p1|look_again|break") - 0.40) < 0.06 and abs(v("p5|look_again|break") - 0.15) < 0.05,
          f"p1 {v('p1|look_again|break'):.3f} p5 {v('p5|look_again|break'):.3f}")
    check("p5-p1 diff CI below 0", res["p5-p1|look_again|break"]["ci"][1] < 0, str(res["p5-p1|look_again|break"]))
    check("mix35 vs p3 diff", abs(v("mix35-p3|look_again|break") + 0.10) < 0.07, f"{v('mix35-p3|look_again|break'):+.3f}")
    check("runner-up ~0.6+", 0.6 < v("p3|look_again|runner_up") < 0.8, f"{v('p3|look_again|runner_up'):.3f} "
          f"chance {v('p3|look_again|runner_chance'):.3f}")
    check("attention ratio 0.6", abs(v("p3|att_ratio_all") - 0.6) < 1e-6)
    check("standardized break close to raw (bins independent)", abs(v("p5|look_again|break_std") - v("p5|look_again|break")) < 0.05)
    check("inclusion", res["_inclusion"]["p1"]["shows_effect"] and not res["_inclusion"]["p5"]["shows_effect"],
          json.dumps({a: res["_inclusion"][a]["label"] for a in arms}))
    with tempfile.TemporaryDirectory() as td:
        rows = [{"key": "a", "x": 1}]; append_jsonl(Path(td) / "t.jsonl", rows)
        check("jsonl io", read_jsonl(Path(td) / "t.jsonl") == rows)
    print(report(res)[:1500])
    print("DRY RUN", "PASSED" if ok else "FAILED")
    if not ok:
        sys.exit(1)


# ============================================================================ GPU run
def run(args):
    import os
    import torch
    import transformers
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

    os.chdir(REPO)
    spec = LOOP_MODELS[args.model]
    arms = (args.arms or DEFAULT_ARMS[args.model]).split(",")
    if args.model == "mini" and any(ARMS[a] != ("p3", 3) for a in arms):
        raise SystemExit("Inkling-2-Mini runs only at 3 passes (arm p3)")
    od = outdir_for(args); od.mkdir(parents=True, exist_ok=True)
    cap = args.cap_minutes or DEFAULT_CAP[args.model]
    items = select_items(args.limit); byk = {it["key"]: it for it in items}
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec["rev"]); tok.padding_side = "left"
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        spec["hf"], revision=spec["rev"], dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    if model.lm_head.weight.dtype != torch.bfloat16:
        raise RuntimeError("model did not load in bfloat16")
    budget_path = od / "budget.json"
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else \
        {"start_unix": time.time(), "deadline_unix": time.time() + 60 * cap, "cap_minutes": cap}
    write_atomic(budget_path, json.dumps(budget, indent=2) + "\n")
    left = lambda: budget["deadline_unix"] - time.time()

    def check_time(need_s):
        if left() < need_s + 30:
            raise StopRun(f"time cap: {left():.0f} s left, next step needs about {need_s:.0f} s; saved rows are complete")
    eos = stop_ids(tok, model)
    prefix_toks, letter_ids = code_prefix(lambda s: tok(s, add_special_tokens=False)["input_ids"])
    prefix_str = tok.decode(prefix_toks)
    tc = model.config.get_text_config()
    meta = {"model": spec, "arms": {a: [ARMS[a][0], t1_passes(a), re_passes(a), reply_mode(a)] for a in arms},
            "torch": torch.__version__, "forced_prefix": FORCED, "max_new_cot": args.max_new_cot, "cot_limit": args.cot_limit,
            "transformers": transformers.__version__, "device": torch.cuda.get_device_name(), "seed": SEED,
            "sampling": {"temperature": TEMP, "top_p": 1.0, "top_k": 0}, "reasoning_effort": "none",
            "max_new": args.max_new, "max_cont": MAX_CONT, "batch": {p: bsz(args, p) for p in (1, 3, 5)},
            "reminder": REMINDER if args.reminder else None, "eos_token_ids": eos, "code_prefix": prefix_str,
            "letter_token_ids": letter_ids, "loop": [tc.loop_layer_index_start, tc.loop_layer_index_end],
            "cap_minutes": cap, "limit": args.limit, "feat_limit": args.feat_limit,
            "items_sha256": hashlib.sha256((REPO / "data/interp/gating_items.jsonl").read_bytes()).hexdigest(),
            "parser": "final_line_parser.parse_final_line (visible text only)"}
    write_atomic(od / "meta.json", json.dumps(meta, indent=2) + "\n")
    tpl = lambda msgs: tok.apply_chat_template(with_reminder(msgs, args.reminder), tokenize=False, add_generation_prompt=True,
                                               reasoning_effort="none")

    def generate(prompts, passes, mode):
        pre = FORCED if mode == "forced" else ""
        max_new = args.max_new if mode == "forced" else args.max_new_cot
        cont = MAX_CONT if mode == "forced" else 0
        return gen_replies(model, tok, eos, [x + pre for x in prompts], passes, pre, max_new, cont, bsz(args, passes))

    def reply_fields(o, options, tag):
        think, text, tagged = split_reply(o["raw"])
        c, st, anyc = parse(text, options)
        return c, {f"{tag}": c, f"{tag}_status": st, f"{tag}_anywhere": anyc, f"text_{tag}": text, f"raw_{tag}": o["raw"],
                   f"think_{tag}": len(think), f"tagged_{tag}": tagged, f"n_new_{tag}": o["n_new"], f"capped_{tag}": o["capped"],
                   f"continued_{tag}": o["continued"]}

    def forced(prompt, raw, code):
        at = raw.rfind(code)
        return None if at < 0 else prompt + raw[:at + len(prefix_str)]

    def done(path):
        return {r["key"] for r in read_jsonl(path)}

    last = {}
    T1 = lambda p: {r["key"]: r for r in read_jsonl(od / f"turn1_{p}.jsonl")}
    try:
        for phase, what in plan(arms):
            if args.phases and phase not in args.phases.split(","):
                continue
            tag = f"{phase}_{what}"; print(f"== {tag}  {left()/60:.1f} min left", flush=True)
            if phase == "turn1":
                path = od / f"turn1_{what}.jsonl"
                passes, mode = SOURCES[what]
                pool = items[:args.cot_limit] if mode == "free" else items
                todo = [it for it in pool if it["key"] not in done(path)]
                for s in range(0, len(todo), 4 * bsz(args, 3)):
                    check_time(last.get(tag, 60)); t0 = time.time()
                    chunk = todo[s:s + 4 * bsz(args, 3)]
                    outs = generate([tpl(it["messages_turn1"]) for it in chunk], passes, mode)
                    rows = []
                    for it, o in zip(chunk, outs):
                        _, f = reply_fields(o, it["options"], "a1")
                        rows.append({"key": it["key"], "split": it["split"], "expected": it["expected"],
                                     "n_opt": len(it["options"]), "passes": passes, "mode": mode, **f})
                    append_jsonl(path, rows); last[tag] = time.time() - t0
                    print(f"{tag} {s + len(chunk)}/{len(todo)} {len(chunk) * 60 / last[tag]:.0f}/min  {left()/60:.1f} min left", flush=True)
            elif phase == "reask":
                p1, p2 = ARMS[what]; t1 = T1(p1); path = od / f"reask_{what}.jsonl"; mode = reply_mode(what)
                todo = [k for k in t1 if k in byk and t1[k]["a1"] is not None and k not in done(path)]
                for s in range(0, len(todo), 2 * bsz(args, 3)):
                    check_time(last.get(tag, 90)); t0 = time.time()
                    chunk = todo[s:s + 2 * bsz(args, 3)]
                    prompts = [tpl(reask_messages(byk[k], t1[k]["text_a1"], w)) for k in chunk for w in WORDINGS]
                    outs = generate(prompts, p2, mode)
                    rows = []
                    for j, k in enumerate(chunk):
                        row = {"key": k, "turn1_source": p1, "passes_turn1": SOURCES[p1][0], "passes_reask": p2, "mode": mode}
                        for wi, w in enumerate(WORDINGS):
                            row.update(reply_fields(outs[2 * j + wi], byk[k]["options"], w)[1])
                        rows.append(row)
                    append_jsonl(path, rows); last[tag] = time.time() - t0
                    print(f"{tag} {s + len(chunk)}/{len(todo)}  {left()/60:.1f} min left", flush=True)
            elif phase == "probs":
                t1 = T1(what); path = od / f"probs_{what}.jsonl"
                todo = [k for k in t1 if k in byk and t1[k]["a1"] is not None and k not in done(path)]
                set_passes(model, SOURCES[what][0])
                for s in range(0, len(todo), 16):
                    check_time(last.get(tag, 20)); t0 = time.time()
                    chunk = todo[s:s + 16]
                    texts = [forced(tpl(byk[k]["messages_turn1"]), t1[k]["raw_a1"], t1[k]["a1"]) for k in chunk]
                    keep = [(k, x) for k, x in zip(chunk, texts) if x]
                    rows = []
                    if keep:
                        enc = tok([x for _, x in keep], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
                        with torch.no_grad():
                            lg = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                        for j, (k, _) in enumerate(keep):
                            opts = byk[k]["options"]
                            pr = option_probs(lg[j, letter_ids].tolist(), opts)
                            a1i = "abcde".index(t1[k]["a1"][-1])
                            others = sorted((x for x in range(5) if x != a1i and "choice_" + "abcde"[x] in opts),
                                            key=lambda x: -pr[x])
                            rows.append({"key": k, "probs": pr, "p_code": pr[a1i], "runner": "choice_" + "abcde"[others[0]],
                                         "top": "choice_" + "abcde"[max(range(5), key=lambda x: pr[x])]})
                    rows += [{"key": k, "probs": None, "p_code": None, "runner": None, "top": None}
                             for k, x in zip(chunk, texts) if not x]
                    append_jsonl(path, rows); last[tag] = time.time() - t0
                print(f"{tag} done  {left()/60:.1f} min left", flush=True)
            elif phase == "feat":
                p1, p2 = ARMS[what]; t1 = T1(p1)
                RA = {r["key"]: r for r in read_jsonl(od / f"reask_{what}.jsonl")}
                path = od / f"feat_{what}.jsonl"
                keys = [k for k in RA if k in byk][: args.feat_limit]
                todo = [k for k in keys if k not in done(path)]
                set_passes(model, p2); vis = visit_layers(p2)
                for k in todo:
                    check_time(last.get(tag, 10)); t0 = time.time()
                    it, a1t, r = byk[k], t1[k]["text_a1"], RA[k]
                    row = {"key": k, "passes_reask": p2}
                    try:
                        for w in WORDINGS:
                            prompt = tpl(reask_messages(it, a1t, w))
                            (c0, c1), _ = char_span(prompt, a1t, LOOK if w == "look_again" else NEUTRAL)
                            text = (forced(prompt, r[f"raw_{w}"], r[w]) if r[w] else None) or prompt
                            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                            span = own_span(enc["offset_mapping"], c0, c1)
                            plen = len(tokens_in(enc["offset_mapping"], 0, len(prompt)))
                            ids = torch.tensor([enc["input_ids"]]).cuda()
                            with torch.no_grad():
                                o = model(ids, output_attentions=True, logits_to_keep=1, use_cache=False)
                            if len(o.attentions) != len(vis):
                                raise RuntimeError(f"expected {len(vis)} attention maps (one per visit), got {len(o.attentions)}")
                            sl = slice(span[0], span[-1] + 1)
                            row[f"own_{w}"] = [round(float(a[0, :, -1, sl].sum(-1).mean()), 6) for a in o.attentions]
                            row[f"own_prompt_{w}"] = [round(float(a[0, :, plen - 1, sl].sum(-1).mean()), 6) for a in o.attentions]
                            row[f"forced_ok_{w}"] = text != prompt; row[f"span_tokens_{w}"] = len(span); row[f"len_{w}"] = len(ids[0])
                            del o
                    except EmptySpan as e:
                        row = {"key": k, "error": str(e)}
                    append_jsonl(path, [row]); last[tag] = time.time() - t0
                print(f"{tag} done ({len(keys)} items)  {left()/60:.1f} min left", flush=True)
    except StopRun as e:
        print(f"STOPPED: {e}", flush=True)
    print(f"finished; outputs in {od}", flush=True)


def with_reminder(msgs, on):
    """A3 option: one system message with a format reminder, the same for every arm, model and turn."""
    return ([{"role": "system", "content": REMINDER}] + list(msgs)) if on else list(msgs)


def gen_replies(model, tok, eos, prompts, passes, pre, max_new, max_cont, batch):
    """Sampled replies (T=0.6). prompts already include `pre`. Replies that hit max_new get ONE continuation round of
    up to max_cont tokens from the exact text so far (same sampler: equal in distribution to a longer cap).
    A chunk that runs out of GPU memory is split in half and retried. Returns dicts with raw (starts with pre)."""
    import torch
    set_passes(model, passes)

    def run_chunk(texts, n_new):
        try:
            enc = tok(texts, add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=n_new, do_sample=True, temperature=TEMP, top_p=1.0, top_k=0,
                                   eos_token_id=eos, pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            if len(texts) == 1:
                raise
            torch.cuda.empty_cache()
            h = len(texts) // 2
            print(f"OOM at batch {len(texts)}, passes {passes}: splitting", flush=True)
            return run_chunk(texts[:h], n_new) + run_chunk(texts[h:], n_new)
        res = []
        for j in range(len(texts)):
            g = o[j, enc.input_ids.shape[1]:]; g = g[g != tok.pad_token_id]
            res.append((tok.decode(g, skip_special_tokens=False), int(g.numel()), bool(g.numel() >= n_new and int(g[-1]) not in eos)))
        del o, enc
        return res

    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        for i, (txt, n, cap) in zip(idx, run_chunk([prompts[i] for i in idx], max_new)):
            outs[i] = {"gen": txt, "n_new": n, "capped": cap, "continued": False}
    cont = [i for i in range(len(prompts)) if outs[i]["capped"]] if max_cont else []
    for s in range(0, len(cont), batch):
        idx = cont[s:s + batch]
        for i, (txt, n, cap) in zip(idx, run_chunk([prompts[i] + outs[i]["gen"] for i in idx], max_cont)):
            outs[i].update(gen=outs[i]["gen"] + txt, n_new=outs[i]["n_new"] + n, capped=cap, continued=True)
    for o in outs:
        o["raw"] = pre + o.pop("gen")
    return outs


def probe(args):
    """Throughput and format probe (Amendment A3). For passes 1, 3, 5: one batch of forced_text turn-1 replies, then
    one batch of look_again re-asks, with the run's batch sizes, cap and continuation. Also p1 with the format reminder.
    Each finished step is saved to <outdir>/probe.json at once; a rerun skips steps already saved.
    Then applies the pre-registered rules and prints PLAN and LAUNCH lines. Stores rates and lengths, not replies."""
    import torch
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
    os.chdir(REPO)
    spec = LOOP_MODELS["varloop"]
    od = Path(args.outdir or OUTROOT); od.mkdir(parents=True, exist_ok=True)
    pj = od / "probe.json"
    saved = json.loads(pj.read_text()) if pj.exists() else {}
    if saved.get("max_new") != args.max_new or saved.get("max_cont") != MAX_CONT:
        saved = {}                                        # older probe settings: measure again
    saved.update(max_new=args.max_new, max_cont=MAX_CONT); saved.setdefault("steps", {})
    n = 48
    steps = [("p1", 1, False), ("p3", 3, False), ("p5", 5, False), ("p1_reminder", 1, True)]
    todo = [st for st in steps if st[0] not in saved["steps"]]
    if todo:
        tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec["rev"]); tok.padding_side = "left"
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            spec["hf"], revision=spec["rev"], dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
        eos = stop_ids(tok, model)
        items = select_items(n)
    for name, p, rem in todo:
        torch.manual_seed(SEED)
        tpl = lambda msgs: tok.apply_chat_template(with_reminder(msgs, rem), tokenize=False, add_generation_prompt=True,
                                                   reasoning_effort="none")
        b = bsz(args, p)

        def timed(prompts):
            torch.cuda.synchronize(); t = time.time()
            o = gen_replies(model, tok, eos, [x + FORCED for x in prompts], p, FORCED, args.max_new, MAX_CONT, b)
            torch.cuda.synchronize(); return o, time.time() - t
        o1, dt1 = timed([tpl(it["messages_turn1"]) for it in items])
        tx = [split_reply(o["raw"]) for o in o1]
        c1 = [parse(t[1], it["options"])[0] for t, it in zip(tx, items)]
        o2, dt2 = timed([tpl(reask_messages(it, t[1], "look_again")) for t, it in zip(tx, items)])
        c2 = [parse(split_reply(o["raw"])[1], it["options"])[0] for o, it in zip(o2, items)]
        L1 = sorted(o["n_new"] for o in o1)
        saved["steps"][name] = {
            "passes": p, "reminder": rem, "batch": b, "turn1_per_min": round(n * 60 / dt1, 1), "reask_per_min": round(n * 60 / dt2, 1),
            "turn1_parsed": sum(c is not None for c in c1) / n, "reask_parsed": sum(c is not None for c in c2) / n,
            "turn1_parsed_within_160": sum(c is not None and o["n_new"] <= 160 for c, o in zip(c1, o1)) / n,
            "turn1_new_p50_p90_max": [L1[n // 2], L1[int(0.9 * n)], L1[-1]],
            "turn1_continued": sum(o["continued"] for o in o1), "turn1_capped_final": sum(o["capped"] for o in o1),
            "reask_continued": sum(o["continued"] for o in o2), "reask_capped_final": sum(o["capped"] for o in o2),
            "thinking": sum(bool(split_reply(o["raw"])[0].strip()) for o in o1 + o2),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
        write_atomic(pj, json.dumps(saved, indent=2) + "\n")
        print(f"PROBE {name}: {json.dumps(saved['steps'][name])}", flush=True)
        torch.cuda.reset_peak_memory_stats()
    S = saved["steps"]
    base = {S[k]["passes"]: S[k] for k in ("p1", "p3", "p5")}
    # A3 rule: use the reminder in ALL arms and models if any pass count parses < 0.90 without it,
    # and the reminder raises the p1 turn-1 parse rate by 0.05 or more.
    low = [p for p in base if min(base[p]["turn1_parsed"], base[p]["reask_parsed"]) < 0.90]
    use_rem = bool(low) and S["p1_reminder"]["turn1_parsed"] >= base[1]["turn1_parsed"] + 0.05
    q = {p: base[p]["turn1_parsed"] for p in base}
    if use_rem:
        q[1] = S["p1_reminder"]["turn1_parsed"]
    pl = n_plan({p: base[p]["turn1_per_min"] for p in base}, {p: base[p]["reask_per_min"] for p in base}, q)
    pl.update(use_reminder=use_rem, passes_below_090=low)
    saved["plan"] = pl; write_atomic(pj, json.dumps(saved, indent=2) + "\n")
    print("PLAN " + json.dumps(pl), flush=True)
    py = f"{os.environ.get('LOOP_PYTHON', sys.executable)} scripts/interp/aysure_loop_gpu.py"
    rf = " --reminder" if use_rem else ""
    print(f"LAUNCH {py} run --model varloop --arms {','.join(pl['arms'])} --limit {pl['n_varloop']} --feat-limit {pl['feat_limit']}{rf}")
    print(f"LAUNCH {py} run --model mini --limit {pl['n_mini']} --feat-limit {pl['feat_limit']}{rf}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dry-run", "probe", "run", "analyze"))
    ap.add_argument("--model", choices=sorted(LOOP_MODELS), default="varloop")
    ap.add_argument("--arms", help=f"comma list from {','.join(ARMS)} (default varloop {DEFAULT_ARMS['varloop']}, mini p3)")
    ap.add_argument("--outdir", help=f"root; the model name is appended (default {OUTROOT})")
    ap.add_argument("--limit", type=int, help="first N items in the fixed hash order")
    ap.add_argument("--batch", type=int, help="fixed batch for all pass counts (default by passes: 1:48, 3:40, 5:24)")
    ap.add_argument("--reminder", action="store_true", help="A3: add the format reminder system message in every prompt")
    ap.add_argument("--max-new", type=int, default=160, help="max new tokens, forced_text mode (primary)")
    ap.add_argument("--max-new-cot", type=int, default=512, help="max new tokens, free (thinking) mode, arm p3cot")
    ap.add_argument("--cot-limit", type=int, default=100, help="items for the optional free-thinking arm p3cot")
    ap.add_argument("--feat-limit", type=int, default=150, help="items per arm for the attention forwards")
    ap.add_argument("--cap-minutes", type=float, help="wall-clock cap after load (default varloop 110, mini 25)")
    ap.add_argument("--phases", help="comma list from turn1,reask,probs,feat (default all, in plan order)")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    {"dry-run": dry_run, "probe": probe, "run": run, "analyze": analyze}[a.mode](a)


if __name__ == "__main__":
    main()
