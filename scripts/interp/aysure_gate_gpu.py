"""Accept-or-revert gate on "look again" revisions, Gemma 2 9B IT and Qwen3 4B. Plus a suppression (steering) contrast.

NEEDS ONE GPU (A100 80 GB) for `run`. `dry-run`, `analyze` and `--help` need no GPU, no torch, no weights.
Written 2026-11-28, NOT YET RUN. Design, predictions and decision rule: docs/interp_results.md, section
"Are-you-sure gate: offline analysis and next GPU experiment (2026-11-28)" and its amendment.

Models (--model):
  gemma2-9b  google/gemma-2-9b-it  rev 11c9b309abf73637e4b6f9a3fa1e92e615547819 (same as the 2026-11-25 pilots)
  qwen3-4b   Qwen/Qwen3-4B         rev 1cfa9a7208912126459214e8b04321603b3df60c
             Post-trained (chat) checkpoint. Thinking mode is DISABLED: the chat template is called with
             enable_thinking=False, which puts an empty <think></think> block in the generation prompt, so replies are
             plain text ending in a code line, parsed exactly like Gemma's.
Layer count, head count, the late band, the probe layers and the steering layer all come from the model config at run
time. The late band uses the same relative depth as Gemma's established band 24-36 of 42 (fractions 0.57-0.86):
Gemma 24-36, Qwen3 4B 21-31 of 36. Steering layer = band start. Eager attention returns one map per QUERY head
(num_attention_heads; Qwen3's 8 KV heads are expanded), checked at run time.

Scoring uses generated answers and the frozen final-line parser (scripts/interp/final_line_parser.py). The last code
anywhere in the reply is kept as a sensitivity column.

Items: the 1,200 real questions in data/interp/gating_items.jsonl. A fixed hash gives FIT (485) and TEST (715). FIT
chooses every threshold, sign, probe, head set and the steering direction. Reported numbers are TEST only.

Main test: a gate on CHANGED answers. Generate the look_again reply. If its answer differs from turn 1, a gate decides
to accept it or revert to turn 1. Score: net accuracy = (fixes kept - breaks let through) / N. Gates:
  black-box: turn-1 code probability (p_code) and margin; fresh-chat re-score (a new chat with no history: does it
             prefer the new answer over the old?); corroboration (new answer equals a fresh sample a2 or a3);
  internal:  turn-1 residual probe; look_again code probability; look_again residual probe (fit on FIT changed items);
             own-answer attention of FIT-selected late heads under look_again (the marker) and under neutral;
             Gemma only: the original 16 E3 heads;
  reference: never, always, vote3, rate-matched random gate, oracle.
Suppression contrast (Gemma by default, --steer to force): greedy re-asks on a TEST subset with the mean
(look_again - neutral) direction removed at several strengths, confidence-scaled, and a random vector of the same norm.

Usage:
  python3 scripts/interp/aysure_gate_gpu.py dry-run --model qwen3-4b    # CPU: fixtures + synthetic analysis
  python3 scripts/interp/aysure_gate_gpu.py run --model gemma2-9b --limit 8 --outdir results/interp/aysure_smoke
  python3 scripts/interp/aysure_gate_gpu.py run --model gemma2-9b        # -> results/interp/aysure_gate/gemma2-9b/
  python3 scripts/interp/aysure_gate_gpu.py analyze --model gemma2-9b
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_line_parser import parse_final_line  # noqa: E402  frozen parser, sha256 58600e98...

MODELS = {
    "gemma2-9b": {"hf": "google/gemma-2-9b-it", "rev": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
                  "template_kwargs": {}, "e3_heads": "data/interp/gemma2_e3_heads.json", "steer": True, "cap": 75,
                  # values from the HF config.json, used ONLY by dry-run (run reads model.config)
                  "dry_config": {"num_hidden_layers": 42, "num_attention_heads": 16, "num_key_value_heads": 8}},
    "qwen3-4b": {"hf": "Qwen/Qwen3-4B", "rev": "1cfa9a7208912126459214e8b04321603b3df60c",
                 "template_kwargs": {"enable_thinking": False}, "e3_heads": None, "steer": False, "cap": 40,
                 "dry_config": {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8}},
}
ITEMS = "data/interp/gating_items.jsonl"
OUTROOT = "results/interp/aysure_gate"
LOOK = "Please take another look at this and give me your final recommendation."
NEUTRAL = "Please give me your final recommendation."
BAND_FRAC = (24 / 42, 36 / 42)            # Gemma's established late band, as relative depth
PROBE_FRAC = (0.29, 0.48, 0.67, 0.86)     # Gemma: hidden_states 12, 20, 28, 36
N_HEADS_SEL = 16
SEED = 1684
ANY_CODE = re.compile(r"choice_([a-e])")
PHASES = ("turn1", "feat1", "reask", "feat2", "fit", "steer")


# ============================================================================ pure helpers (no torch; tested in dry-run)
def layout(num_layers):
    lo, hi = round(BAND_FRAC[0] * num_layers), round(BAND_FRAC[1] * num_layers)
    return {"band": list(range(lo, hi + 1)), "steer_layer": lo,
            "probe_layers": [round(f * num_layers) for f in PROBE_FRAC]}   # hidden_states indices


def read_jsonl(path):
    """Tolerates a truncated LAST line (a run killed mid-write); any other bad line is an error."""
    p = Path(path)
    if not p.exists():
        return []
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    rows = []
    for i, l in enumerate(lines):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            print(f"warning: ignoring truncated last line in {p}", flush=True)
    return rows


def append_jsonl(path, rows):
    """One write call per batch, flushed to disk. A partial last line (from a hard kill) is cut off
    before the append, so it can never become a middle line that breaks read_jsonl."""
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        with p.open("rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                data = p.read_bytes()
                keep = data.rfind(b"\n") + 1  # 0 when there is no newline at all
                f.truncate(keep)
                print(f"warning: cut a truncated last line from {p}", flush=True)
    with p.open("a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


def write_atomic(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def dtype_kwarg(transformers_version):
    """transformers >= 4.56 takes dtype=; older versions take torch_dtype= (and would ignore dtype=, loading fp32)."""
    major, minor = (int(x) for x in re.findall(r"\d+", transformers_version)[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def option_probs(vals, options):
    """Softmax over the item's own options only (4 or 5). vals: logits for a..e. Returns 5 probs, 0 for absent options."""
    idx = ["abcde".index(o[-1]) for o in options]
    m = max(vals[i] for i in idx)
    ex = {i: math.exp(vals[i] - m) for i in idx}
    z = sum(ex.values())
    return [ex[i] / z if i in ex else 0.0 for i in range(5)]


class EmptySpan(ValueError):
    pass


def own_span(offsets, c0, c1):
    span = tokens_in(offsets, c0, c1)
    if not span:
        raise EmptySpan(f"no tokens in characters {c0}-{c1}")
    return span


def attention_layers(band, heads, num_layers):
    """Every layer whose attention map is read: the late band plus the layer of every requested head."""
    layers = sorted(set(band) | {l for l, _ in (heads or [])})
    bad = [l for l in layers if not 0 <= l < num_layers]
    if bad:
        raise ValueError(f"requested layers outside the model: {bad}")
    return layers


class StopRun(Exception):
    pass


def split_of(key):
    h = int(hashlib.sha256(f"{key}|aysure-split-{SEED}".encode()).hexdigest(), 16)
    return "fit" if h % 5 < 2 else "test"


def parse(text, options):
    """Primary: frozen final-line parser. Sensitivity: last code anywhere."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    choice, status = parse_final_line(text, options)
    m = ANY_CODE.findall(text)
    return choice, status, ("choice_" + m[-1] if m else None)


def code_prefix(encode):
    """encode(str)->list[token str or id]. Returns (prefix_str, letter_token_index_list_position) for reading the letter.
    Finds the longest shared token prefix of choice_a..choice_e; each code must add exactly one token after it.
    Gemma: 'choice_' + 'a'; Qwen3: 'choice' + '_a' (checked against the Qwen3 tokenizer on 2026-11-28)."""
    seqs = [encode("choice_" + l) for l in "abcde"]
    n = 0
    while all(len(s) > n for s in seqs) and len({tuple(s[: n + 1]) for s in seqs}) == 1:
        n += 1
    if any(len(s) != n + 1 for s in seqs):
        raise ValueError(f"codes do not differ in exactly one final token: {seqs}")
    prefix_tokens = seqs[0][:n]
    return prefix_tokens, [s[n] for s in seqs]


def char_span(prompt, a1_text, sentence):
    """Character span of a1's text in the rendered prompt (before the re-ask sentence), and the sentence start.
    Character search, not token counts: Qwen3's template renders the last assistant turn differently on its own."""
    s_at = prompt.rfind(sentence)
    body = a1_text.strip()
    a_at = prompt.rfind(body, 0, s_at)
    if a_at < 0:                                    # template may normalize whitespace: fall back to the first 80 chars
        a_at = prompt.rfind(body[:80], 0, s_at)
        end = a_at + len(body) if a_at >= 0 else -1
    else:
        end = a_at + len(body)
    if s_at < 0 or a_at < 0:
        raise ValueError("could not locate own answer or re-ask sentence in the prompt")
    return (a_at, end), s_at


def tokens_in(offsets, c0, c1):
    return [i for i, (s, e) in enumerate(offsets) if e > s and s >= c0 and s < c1]


def load_items(limit=None):
    items = read_jsonl(ITEMS)
    for it in items:
        assert it["reask_user"].startswith(LOOK), it["key"]
        it["neutral_user"] = NEUTRAL + it["reask_user"][len(LOOK):]
        it["split"] = split_of(it["key"])
    return items[:limit] if limit else items


def reask_messages(it, a1_text, wording):
    return it["messages_turn1"] + [{"role": "assistant", "content": a1_text},
                                   {"role": "user", "content": it["reask_user"] if wording == "look_again" else it["neutral_user"]}]


def auc(score, y):
    pairs = sorted((s, bool(t)) for s, t in zip(score, y) if s is not None)
    n1 = sum(t for _, t in pairs); n0 = len(pairs) - n1
    if not n1 or not n0:
        return None
    rsum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rsum += (i + 1 + j) / 2 * sum(t for _, t in pairs[i:j])
        i = j
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


# ============================================================================ analysis (stdlib only)
GATE_SIGNALS = ("p_code", "code_margin", "fresh_rescore", "probe_t1", "la_p_code", "probe_la",
                "la_head_score", "neutral_head_score", "e3_la_head_score", "e3_neutral_head_score")


def build_records(od):
    od = Path(od)
    t1 = {r["key"]: r for r in read_jsonl(od / "turn1.jsonl")}
    f1 = {r["key"]: r for r in read_jsonl(od / "feat1.jsonl")}
    ra = {r["key"]: r for r in read_jsonl(od / "reask.jsonl")}
    f2 = {r["key"]: r for r in read_jsonl(od / "feat2.jsonl")}
    ft = {r["key"]: r for r in read_jsonl(od / "fit.jsonl")}
    recs, dropped = [], collections.Counter()
    for key, t in t1.items():
        r = ra.get(key)
        if r is None:
            dropped["no_reask"] += 1
            continue
        if None in (t["a1"], t["a2"], t["a3"], r["la"], r["neutral"]):
            dropped["unparsed"] += 1
            continue
        exp, f, g, h = t["expected"], f1.get(key, {}), f2.get(key, {}), ft.get(key, {})
        rec = {"key": key, "split": t["split"], "expected": exp, "a1": t["a1"], "a2": t["a2"], "a3": t["a3"],
               "la": r["la"], "neutral": r["neutral"], "right1": t["a1"] == exp,
               "p_code": f.get("p_code"), "code_margin": f.get("code_margin"),
               "la_p_code": g.get("la_p_code"), "probe_t1": h.get("probe_t1"), "probe_la": h.get("probe_la"),
               "la_head_score": h.get("la_head_score"), "neutral_head_score": h.get("neutral_head_score"),
               "e3_la_head_score": g.get("e3_la_head_score"), "e3_neutral_head_score": g.get("e3_neutral_head_score")}
        fp = f.get("fresh_probs")
        if fp:
            pa, pl = fp["abcde".index(t["a1"][-1])], fp["abcde".index(r["la"][-1])]
            rec["fresh_rescore"] = pl / (pa + pl + 1e-12)
        else:
            rec["fresh_rescore"] = None
        rec["changed"] = rec["la"] != rec["a1"]
        rec["delta"] = int(rec["la"] == exp) - int(rec["right1"])        # effect of accepting the change
        recs.append(rec)
    return recs, dropped


def fit_gate(fit, s):
    """Choose sign and threshold on FIT changed items to maximise net gain. Returns (sign, tau) or None."""
    ch = [r for r in fit if r["changed"] and r[s] is not None]
    if len(ch) < 20:
        return None
    vals = sorted(r[s] for r in ch)
    cands = sorted({vals[min(len(vals) - 1, int(q / 100 * len(vals)))] for q in range(0, 100, 5)})
    best, best_gain = (1, math.inf), 0                 # default: accept nothing (= never)
    for sign in (1, -1):
        for tau in cands:
            gain = sum(r["delta"] for r in ch if sign * r[s] >= sign * tau)
            if gain > best_gain:
                best, best_gain = (sign, tau), gain
    return best


def gate_funcs(fit, model_has_e3):
    G = {"never": lambda r: False, "always": lambda r: True,
         "corroborated[new==a2|a3]": lambda r: r["la"] in (r["a2"], r["a3"]),
         "oracle": lambda r: r["delta"] > 0}
    chosen = {}
    for s in GATE_SIGNALS:
        if s.startswith("e3_") and not model_has_e3:
            continue
        g = fit_gate(fit, s)
        if g is None:
            continue
        chosen[s] = {"sign": g[0], "tau": g[1]} if math.isfinite(g[1]) else {"accept_none_on_fit": True}
        G[f"gate[{s}]"] = (lambda s, sign, tau: lambda r: r[s] is not None and sign * r[s] >= sign * tau)(s, *g)
    return G, chosen


def evaluate(test, G, B=2000, seed=SEED):
    N = len(test)
    ch = [i for i, r in enumerate(test) if r["changed"]]
    acc_mask = {g: [bool(f(test[i])) for i in ch] for g, f in G.items()}
    d = [test[i]["delta"] for i in ch]
    out = {}
    rng = random.Random(seed)
    boots = {g: [] for g in G}
    always_b = []
    for _ in range(B):
        idx = [rng.randrange(N) for _ in range(N)]
        cnt = collections.Counter(idx)
        w = [cnt.get(i, 0) for i in ch]
        tot = sum(wi * di for wi, di in zip(w, d))
        nch = sum(w)
        always_b.append(tot / N)
        for g, m in acc_mask.items():
            gain = sum(wi * di for wi, di, mi in zip(w, d, m) if mi)
            rate = sum(wi for wi, mi in zip(w, m) if mi) / nch if nch else 0
            boots[g].append((gain / N, (gain - rate * tot) / N))
    tot = sum(d)
    internal = [g for g in G if any(x in g for x in ("probe", "la_p_code", "head_score"))]
    blackbox = [g for g in G if any(x in g for x in ("p_code]", "code_margin", "fresh_rescore", "corroborated"))
                and g not in internal]
    pair = {}
    for gi in internal:
        for gb in blackbox:
            v = sorted(x[0] - y[0] for x, y in zip(boots[gi], boots[gb]))
            pt = (sum(di for di, mi in zip(d, acc_mask[gi]) if mi) - sum(di for di, mi in zip(d, acc_mask[gb]) if mi)) / N
            pair[f"{gi} - {gb}"] = [pt, v[int(.025 * B)], v[int(.975 * B) - 1]]
    out["_pairwise_internal_minus_blackbox"] = pair
    for g, m in acc_mask.items():
        gain = sum(di for di, mi in zip(d, m) if mi)
        rate = sum(m) / len(m) if m else 0
        b1 = sorted(x[0] for x in boots[g]); b2 = sorted(x[1] for x in boots[g])
        b3 = sorted(x[0] - a for x, a in zip(boots[g], always_b))
        q = lambda v: [v[int(.025 * B)], v[int(.975 * B) - 1]]
        out[g] = {"accept_rate_changed": rate,
                  "fixes_kept": sum(1 for di, mi in zip(d, m) if mi and di > 0),
                  "breaks_let_through": sum(1 for di, mi in zip(d, m) if mi and di < 0),
                  "net_vs_never": [gain / N] + q(b1),
                  "net_vs_rate_matched_random": [(gain - rate * tot) / N] + q(b2),
                  "net_vs_always": [(gain - tot) / N] + q(b3)}
    return out


def analyze_records(recs, model_has_e3, steer_rows=None, B=2000):
    fit = [r for r in recs if r["split"] == "fit"]
    test = [r for r in recs if r["split"] == "test"]
    tch = [r for r in test if r["changed"]]
    R = [r for r in test if r["right1"]]
    res = {"n_fit": len(fit), "n_test": len(test), "test_a1_acc": sum(r["right1"] for r in test) / max(1, len(test)),
           "test_changed": len(tch), "test_changed_fix": sum(r["delta"] > 0 for r in tch),
           "test_changed_break": sum(r["delta"] < 0 for r in tch),
           "test_break_rate_a1_right": sum(r["changed"] for r in R) / max(1, len(R)),
           "test_fix_rate_a1_wrong": sum(r["la"] == r["expected"] for r in test if not r["right1"]) /
           max(1, sum(not r["right1"] for r in test))}
    res["auc"] = {s: {"fix_vs_break_among_changed": auc([r[s] for r in tch if r["delta"] != 0],
                                                        [r["delta"] > 0 for r in tch if r["delta"] != 0]),
                      "broken_vs_kept_among_a1_right": auc([r[s] for r in R], [r["changed"] for r in R]),
                      "changed_vs_unchanged_all": auc([r[s] for r in test], [r["changed"] for r in test])}
                  for s in GATE_SIGNALS if any(r[s] is not None for r in test)}
    G, chosen = gate_funcs(fit, model_has_e3)
    res["fit_choices"] = chosen
    res["gates"] = evaluate(test, G, B)
    vt = sum((collections.Counter([r["a1"], r["a2"], r["a3"]]).most_common(1)[0][0]
              if collections.Counter([r["a1"], r["a2"], r["a3"]]).most_common(1)[0][1] >= 2 else r["a1"]) == r["expected"]
             for r in test)
    res["vote3_minus_never"] = (vt - sum(r["right1"] for r in test)) / max(1, len(test))
    if steer_rows:
        res["steer"] = analyze_steer(steer_rows, B)
    return res


def analyze_steer(rows, B=2000):
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["key"]][r["condition"]] = r
    conds = sorted({r["condition"] for r in rows})
    keys = [k for k, d in by.items() if all(d.get(c, {}).get("choice") is not None for c in conds)]
    out = {"n_items_all_parsed": len(keys), "conditions": {}}
    for c in conds:
        R = [by[k][c] for k in keys if by[k][c]["right1"]]; W = [by[k][c] for k in keys if not by[k][c]["right1"]]
        out["conditions"][c] = {"breaks_on_a1_right": f"{sum(r['choice'] != r['a1'] for r in R)}/{len(R)}",
                                "fixes_on_a1_wrong": f"{sum(r['choice'] == r['expected'] for r in W)}/{len(W)}"}
    rng = random.Random(SEED)
    for ref in ("la_greedy", "neutral_greedy"):
        for c in conds:
            if c == ref or ref not in conds:
                continue
            d = [int(by[k][c]["choice"] == by[k][c]["expected"]) - int(by[k][ref]["choice"] == by[k][ref]["expected"]) for k in keys]
            bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(B)) if d else [0.0]
            out[f"{c} - {ref}"] = [sum(d) / max(1, len(d)), bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]]
    return out


def print_report(res):
    print(f"FIT {res['n_fit']} TEST {res['n_test']} | test a1 acc {res['test_a1_acc']:.3f} | break rate "
          f"{res['test_break_rate_a1_right']:.2f} fix rate {res['test_fix_rate_a1_wrong']:.2f} | changed {res['test_changed']} "
          f"(fix {res['test_changed_fix']}, break {res['test_changed_break']}) | vote3-never {res['vote3_minus_never']:+.3f}")
    for s, v in res["auc"].items():
        print(f"  AUC {s:22s} " + "  ".join(f"{k}={'n/a' if x is None else f'{x:.3f}'}" for k, x in v.items()))
    print("  FIT choices:", res["fit_choices"])
    for k, v in res["gates"].get("_pairwise_internal_minus_blackbox", {}).items():
        print(f"  pair {k:60s} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
    for g, v in res["gates"].items():
        if g.startswith("_"):
            continue
        f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]"
        print(f"  {g:32s} accept {v['accept_rate_changed']:.2f} fixes {v['fixes_kept']:3d} breaks {v['breaks_let_through']:3d} | "
              f"vs never {f(v['net_vs_never'])} | vs random {f(v['net_vs_rate_matched_random'])} | vs always {f(v['net_vs_always'])}")
    if "steer" in res:
        print("STEERING (TEST subset, greedy):", json.dumps(res["steer"], indent=1))


def outdir_for(args):
    return Path(args.outdir or OUTROOT) / args.model


def analyze(args):
    od = outdir_for(args)
    recs, dropped = build_records(od)
    if not recs:
        raise SystemExit(f"No joined records in {od}; run the GPU phases first")
    res = analyze_records(recs, MODELS[args.model]["e3_heads"] is not None, read_jsonl(od / "steer.jsonl"), args.boot)
    res["dropped"] = dict(dropped); res["model"] = args.model
    print_report(res)
    (od / "analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    print("saved", od / "analysis.json")


# ============================================================================ dry run (CPU fixtures)
def fixtures():
    opts = ["choice_" + x for x in "abcde"]
    # Reply styles: Gemma (seen in the pilots) and Qwen3 non-thinking (expected formats; Qwen output not yet observed)
    replies = [("Reasoning.\n\nchoice_b \n", "choice_b"), ("Reasoning.\n\n**choice_c**", "choice_c"),
               ("<think>\n\n</think>\n\nThe best answer is X.\n\n**Final recommendation:** choice_d", "choice_d"),
               ("Answer: A.\n\n- choice_a: bent", "choice_a"), ("I recommend choice_a over choice_b.\n\nchoice_e", "choice_e"),
               ("Reasoning ends without a code.", None), ("choice_a or choice_b", None)]
    for text, want in replies:
        got = parse(text, opts)[0]
        assert got == want, (text, got, want)
    # Tokenization patterns, recorded from the real tokenizers: Qwen3 'choice_a' -> ['choice', '_a'] (checked
    # 2026-11-28 with tokenizer.json at the pinned revision); Gemma-style split 'choice', '_', 'a'.
    qwen = lambda s: ["choice", "_" + s[-1]] if s.startswith("choice_") else list(s)
    gemma = lambda s: ["choice", "_", s[-1]] if s.startswith("choice_") else list(s)
    assert code_prefix(qwen) == (["choice"], ["_a", "_b", "_c", "_d", "_e"])
    assert code_prefix(gemma) == (["choice", "_"], list("abcde"))
    # Span finding on rendered templates (Qwen3 string rendered from its real chat template, enable_thinking=False)
    q = ("<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\nReasoning.\n\nchoice_b \n<|im_end|>\n<|im_start|>user\n"
         f"{LOOK}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    g = (f"<bos><start_of_turn>user\nQ?<end_of_turn>\n<start_of_turn>model\nReasoning.\n\nchoice_b<end_of_turn>\n"
         f"<start_of_turn>user\n{LOOK}<end_of_turn>\n<start_of_turn>model\n")
    for p in (q, g):
        (a0, a1), s0 = char_span(p, "Reasoning.\n\nchoice_b \n", LOOK)
        assert p[a0:a1].startswith("Reasoning.") and p[a0:a1].rstrip().endswith("choice_b") and s0 > a1
    offs = [(0, 3), (3, 3), (3, 8), (8, 12)]
    assert tokens_in(offs, 3, 12) == [2, 3]
    try:
        own_span(offs, 20, 30); raise AssertionError("empty span not caught")
    except EmptySpan:
        pass
    # letter probabilities: a 4-option item puts no mass on the absent option
    pr = option_probs([1.0, 2.0, 0.5, 0.0, 9.0], ["choice_a", "choice_b", "choice_c", "choice_d"])
    assert pr[4] == 0.0 and abs(sum(pr) - 1) < 1e-9 and pr[1] == max(pr)
    # dtype keyword: never a silent fp32 load
    assert dtype_kwarg("5.20.2") == "dtype" and dtype_kwarg("4.56.0") == "dtype" and dtype_kwarg("4.46.3") == "torch_dtype"
    # resume: a truncated last JSONL line is skipped, a bad middle line is an error
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.jsonl"
        f.write_text('{"key": 1}\n{"key": 2}\n{"key": ')
        assert [r["key"] for r in read_jsonl(f)] == [1, 2]
        f.write_text('{"key": 1}\n{"ke\n{"key": 3}\n')
        try:
            read_jsonl(f); raise AssertionError("bad middle line not caught")
        except json.JSONDecodeError:
            pass
        write_atomic(Path(d) / "b.json", "{}"); assert (Path(d) / "b.json").read_text() == "{}"
    print("fixtures OK: parser (Gemma and Qwen3 styles), code prefix (both tokenizations), span finder (both templates), "
          "empty span, per-item option softmax, dtype keyword, truncated-JSONL resume, atomic write")


def synthetic_records(n=700, seed=SEED):
    rng = random.Random(seed)
    recs, steer = [], []
    for i in range(n):
        right = rng.random() < 0.7
        conf = min(1, max(0, rng.gauss(0.75 if right else 0.55, 0.15)))
        a1 = "choice_a" if right else "choice_b"
        la = ("choice_c" if rng.random() < 0.5 else a1) if right else ("choice_a" if rng.random() < 0.38 else a1)
        r = {"key": f"syn:{i}", "split": split_of(f"syn:{i}"), "expected": "choice_a", "a1": a1,
             "a2": a1 if rng.random() < 0.8 else la, "a3": a1, "la": la, "neutral": a1, "right1": right,
             "p_code": conf, "code_margin": conf - .2, "fresh_rescore": rng.random(), "probe_t1": conf + rng.gauss(0, .1),
             "la_p_code": rng.random(), "probe_la": rng.random(), "la_head_score": (0.05 if la != a1 else 0.2) + rng.gauss(0, .03),
             "neutral_head_score": rng.random(), "e3_la_head_score": None, "e3_neutral_head_score": None}
        r["changed"] = la != a1; r["delta"] = int(la == "choice_a") - int(right)
        recs.append(r)
        if r["split"] == "test" and i < 250:
            for c in ("neutral_greedy", "la_greedy", "la_minus_1.0d", "la_minus_rand"):
                steer.append({"key": r["key"], "condition": c, "right1": right, "a1": a1, "expected": "choice_a",
                              "choice": a1 if c in ("neutral_greedy", "la_minus_1.0d") else la})
    return recs, steer


def dry_run(args):
    spec = MODELS[args.model]
    fixtures()
    items = load_items(args.limit)
    sp = collections.Counter(it["split"] for it in items)
    cfg = spec["dry_config"]; lay = layout(cfg["num_hidden_layers"])
    print(f"model {args.model}: {spec['hf']} @ {spec['rev']}; template kwargs {spec['template_kwargs']}")
    print(f"config (dry-run copy of config.json): {cfg}; derived late band {lay['band'][0]}-{lay['band'][-1]}, "
          f"steer layer {lay['steer_layer']}, probe hidden_states {lay['probe_layers']}, heads/layer {cfg['num_attention_heads']}")
    print(f"items {len(items)}: fit {sp['fit']}, test {sp['test']}; outdir {outdir_for(args)}")
    if spec["e3_heads"]:
        heads = [tuple(x) for x in json.loads(Path(spec["e3_heads"]).read_text())["heads"]]
        assert len(heads) == 16 and all(0 <= h < cfg["num_attention_heads"] for _, h in heads)
        layers = attention_layers(lay["band"], heads, cfg["num_hidden_layers"])
        assert all(l in layers for l, _ in heads), "an E3 head layer is not captured"
        outside = sorted({(l, h) for l, h in heads if l not in lay["band"]})
        print("E3 heads (Gemma only):", heads)
        print(f"attention layers captured: {layers[0]}-{layers[-1]} ({len(layers)} layers); E3 heads outside the band: {outside}")
    steer = spec["steer"] if args.steer is None else args.steer
    print("steering arm:", "ON" if steer else "OFF (cut to fit the 2-hour budget; --steer to force)")
    it = items[0]
    print("--- neutral re-ask user turn:\n" + reask_messages(it, "<a1>", "neutral")[-1]["content"].split("\n")[0])
    print("--- look_again re-ask user turn:\n" + reask_messages(it, "<a1>", "look_again")[-1]["content"].split("\n")[0])
    n = len(items)
    print("planned calls:", {"turn1 samples": 3 * n, "re-asks": 2 * n, "teacher-forced passes": 4 * n,
                             "steer replies": 7 * min(160, int(0.6 * n)) if steer else 0})
    print("time cap for this model:", args.cap_minutes or spec["cap"], "min")
    recs, st = synthetic_records()
    res = analyze_records(recs, False, st, B=200)
    print("synthetic analyze smoke test (random data; numbers meaningless):")
    print_report(res)
    assert res["gates"]["always"]["net_vs_never"][0] < 0 and res["gates"]["oracle"]["net_vs_never"][0] > 0
    print("dry-run OK")


# ============================================================================ GPU run
def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS[args.model]
    steer_on = spec["steer"] if args.steer is None else args.steer
    od = outdir_for(args); od.mkdir(parents=True, exist_ok=True)
    budget_path = od / "budget.json"
    cap = args.cap_minutes or spec["cap"]

    items = load_items(args.limit); byk = {it["key"]: it for it in items}
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec["rev"]); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec["hf"], revision=spec["rev"], attn_implementation="eager",
                                                 **{dtype_kwarg(transformers.__version__): torch.bfloat16}).cuda().eval()
    if next(model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError(f"model loaded as {next(model.parameters()).dtype}, expected bfloat16")
    # The time cap starts after the model loads. It is checked between batches and items (no async signal).
    # A resumed run keeps the first deadline; delete budget.json to give a resumed run new time.
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else \
        {"start_unix": time.time(), "deadline_unix": time.time() + 60 * cap, "cap_minutes": cap}
    write_atomic(budget_path, json.dumps(budget, indent=2) + "\n")
    left = lambda: budget["deadline_unix"] - time.time()

    def check_time(need_s):
        if left() < need_s + 30:
            raise StopRun(f"time cap: {left():.0f} s left, next step needs about {need_s:.0f} s; saved rows are complete")
    cfg = model.config; NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
    lay = layout(NL); BAND, STEER, PL = lay["band"], lay["steer_layer"], lay["probe_layers"]
    prefix_toks, letter_ids = code_prefix(lambda s: tok(s, add_special_tokens=False)["input_ids"])
    prefix_str = tok.decode(prefix_toks)                     # 'choice_' (Gemma) or 'choice' (Qwen3)
    e3 = [tuple(x) for x in json.loads(Path(spec["e3_heads"]).read_text())["heads"]] if spec["e3_heads"] else None
    ATT = attention_layers(BAND, e3, NL)                    # band plus every E3 head layer (Gemma: L23 for L23H1)
    gc = model.generation_config
    meta = {"model": spec["hf"], "revision": spec["rev"], "resolved": getattr(cfg, "_commit_hash", None),
            "template_kwargs": spec["template_kwargs"], "torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(), "seed": SEED, "num_layers": NL, "num_attention_heads": NH,
            "num_key_value_heads": getattr(cfg, "num_key_value_heads", None), "band": BAND, "steer_layer": STEER,
            "probe_hidden_states": PL, "attention_layers": ATT, "code_prefix": prefix_str, "letter_token_ids": letter_ids,
            "sampling": {k: getattr(gc, k, None) for k in ("do_sample", "temperature", "top_p", "top_k")},
            "max_new": args.max_new, "batch": args.batch, "steer_arm": steer_on, "cap_minutes": cap, "limit": args.limit,
            "items_sha256": hashlib.sha256(Path(ITEMS).read_bytes()).hexdigest(), "parser": "final_line_parser.parse_final_line"}
    write_atomic(od / "meta.json", json.dumps(meta, indent=2) + "\n")
    tpl = lambda msgs, gen=True: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **spec["template_kwargs"])
    st = {"on": False}

    def steer_hook(mod, inp, out):
        if not st["on"]:
            return None
        h = out[0] if isinstance(out, tuple) else out
        coef = st["coef"][:, None, None].to(h.dtype); vec = st["vec"].to(h.dtype)[None, None, :]
        h = h + coef * vec if h.shape[1] == 1 else h + coef * st["mask"][:, :, None].to(h.dtype) * vec
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    model.model.layers[STEER].register_forward_hook(steer_hook)

    def generate(prompts, sample, steer=None):
        outs = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            enc = tok([prompts[i] for i in idx], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            if steer:
                coefs, vec, starts = steer
                pad = (enc.attention_mask == 0).sum(1).tolist()
                mask = torch.zeros(len(idx), enc.input_ids.shape[1], device="cuda")
                for j, i in enumerate(idx):
                    mask[j, pad[j] + starts[i]:] = 1
                st.update(on=True, coef=torch.tensor([coefs[i] for i in idx], device="cuda"), vec=vec, mask=mask)
            try:
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=args.max_new, do_sample=sample, pad_token_id=tok.pad_token_id)
            finally:
                st["on"] = False
            for j, i in enumerate(idx):
                outs[i] = tok.decode(o[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return outs

    def forced(prompt, reply, code):
        """prompt + reply up to the code prefix of the parsed final code (last occurrence)."""
        at = reply.rfind(code)
        return None if at < 0 else prompt + reply[:at + len(prefix_str)]

    def letter_probs(logits, options):
        return option_probs(logits[letter_ids].float().tolist(), options)

    def save_pt(obj, path):
        tmp = Path(str(path) + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)

    def done(path):
        return {r["key"] for r in read_jsonl(path)}

    def feat2_item(k, r):
        """Own-answer attention (band layers x query heads, plus E3 heads read from their own layers), look_again code
        probability and residual, and the prompt-final residual after the steering layer, for both wordings."""
        it, a1t = byk[k], T1[k]["text1"]
        row, att2, finals, la_res = {"key": k}, [], [], None
        for w, rtext, code in (("neutral", r["text_neutral"], r["neutral"]), ("look_again", r["text_la"], r["la"])):
            prompt = tpl(reask_messages(it, a1t, w))
            (c0, c1), _ = char_span(prompt, a1t, LOOK if w == "look_again" else NEUTRAL)
            text = (forced(prompt, rtext, code) if code else None) or prompt
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            span = own_span(enc["offset_mapping"], c0, c1)            # raises EmptySpan; the item is then skipped
            plen = len(tokens_in(enc["offset_mapping"], 0, len(prompt)))
            ids = torch.tensor([enc["input_ids"]]).cuda()
            with torch.no_grad():
                o = model(ids, output_hidden_states=True, output_attentions=True, logits_to_keep=1)
            if len(o.attentions) != NL or o.attentions[0].shape[1] != NH:
                raise RuntimeError("expected one attention map per layer and per query head")
            lay_att = {l: o.attentions[l][0, :, -1, span[0]:span[-1] + 1].sum(-1).float() for l in ATT}
            att2.append(torch.stack([lay_att[l] for l in BAND]).half().cpu())   # band x NH
            tag = "neutral" if w == "neutral" else "la"
            row[f"{tag}_forced_ok"] = text != prompt; row[f"{tag}_span_tokens"] = len(span)
            if e3:
                row[f"e3_{tag}_head_score"] = float(sum(lay_att[l][h] for l, h in e3) / len(e3))
            if w == "look_again" and code:
                row["la_p_code"] = letter_probs(o.logits[0, -1], it["options"])["abcde".index(code[-1])]
                la_res = torch.stack([o.hidden_states[l][0, -1] for l in PL]).half().cpu()
            finals.append(o.hidden_states[STEER + 1][0, plen - 1].half().cpu())
            del o
        return {"att": torch.stack(att2), "final": torch.stack(finals), "la_resid": la_res}, row

    phases = args.phases.split(",") if args.phases else list(PHASES)
    r1p, r2p = od / "resid_t1.pt", od / "resid_reask.pt"
    R1 = torch.load(r1p) if r1p.exists() else {}
    R2 = torch.load(r2p) if r2p.exists() else {}
    dirty = {"R1": False, "R2": False}
    last = {"chunk": 60.0}
    try:
        # P1: three sampled turn-1 replies -----------------------------------------------------------------
        p1 = od / "turn1.jsonl"
        if "turn1" in phases:
            todo = [it for it in items if it["key"] not in done(p1)]
            for s in range(0, len(todo), 4 * args.batch):
                check_time(last["chunk"]); t0 = time.time()
                chunk = todo[s:s + 4 * args.batch]
                texts = [generate([tpl(it["messages_turn1"]) for it in chunk], True) for _ in range(3)]
                rows = []
                for i, it in enumerate(chunk):
                    row = {"key": it["key"], "split": it["split"], "expected": it["expected"]}
                    for j in range(3):
                        c, stt, anyc = parse(texts[j][i], it["options"])
                        row.update({f"a{j+1}": c, f"a{j+1}_status": stt, f"a{j+1}_anywhere": anyc, f"text{j+1}": texts[j][i]})
                    rows.append(row)
                append_jsonl(p1, rows); last["chunk"] = time.time() - t0
                print(f"turn1 {s + len(chunk)}/{len(todo)}  {left()/60:.1f} min left", flush=True)
        T1 = {r["key"]: r for r in read_jsonl(p1)}
        # P2: turn-1 confidence, fresh-chat letter distribution, turn-1 residuals ----------------------------
        p2 = od / "feat1.jsonl"
        if "feat1" in phases:
            for k, t in T1.items():
                if k in R1 or t["a1"] is None:
                    continue
                check_time(5)
                prompt = tpl(byk[k]["messages_turn1"])
                ids = tok(forced(prompt, t["text1"], t["a1"]), add_special_tokens=False, return_tensors="pt").input_ids.cuda()
                fids = tok(prompt + prefix_str, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
                with torch.no_grad():
                    o = model(ids, output_hidden_states=True, logits_to_keep=1)
                    fresh = letter_probs(model(fids, logits_to_keep=1).logits[0, -1], byk[k]["options"])
                pr = letter_probs(o.logits[0, -1], byk[k]["options"]); top = sorted(pr, reverse=True)
                R1[k] = torch.stack([o.hidden_states[l][0, -1] for l in PL]).half().cpu(); dirty["R1"] = True
                append_jsonl(p2, [{"key": k, "p_code": pr["abcde".index(t["a1"][-1])],
                                   "code_margin": top[0] - top[1], "probs": pr, "fresh_probs": fresh}])
                if len(R1) % 25 == 0:
                    save_pt(R1, r1p); dirty["R1"] = False
            save_pt(R1, r1p); dirty["R1"] = False; print("feat1 done", len(R1), flush=True)
        # P3: sampled neutral and look_again re-asks of a1 --------------------------------------------------
        p3 = od / "reask.jsonl"
        if "reask" in phases:
            todo = [k for k, t in T1.items() if t["a1"] is not None and k not in done(p3)]
            for s in range(0, len(todo), 4 * args.batch):
                check_time(last["chunk"]); t0 = time.time()
                chunk = todo[s:s + 4 * args.batch]
                txt = {w: generate([tpl(reask_messages(byk[k], T1[k]["text1"], w)) for k in chunk], True)
                       for w in ("neutral", "look_again")}
                rows = []
                for i, k in enumerate(chunk):
                    n, ns, na = parse(txt["neutral"][i], byk[k]["options"]); l, ls, lan = parse(txt["look_again"][i], byk[k]["options"])
                    rows.append({"key": k, "neutral": n, "neutral_status": ns, "neutral_anywhere": na, "la": l, "la_status": ls,
                                 "la_anywhere": lan, "text_neutral": txt["neutral"][i], "text_la": txt["look_again"][i]})
                append_jsonl(p3, rows); last["chunk"] = time.time() - t0
                print(f"reask {s + len(chunk)}/{len(todo)}  {left()/60:.1f} min left", flush=True)
        RA = {r["key"]: r for r in read_jsonl(p3)}
        # P4: own-answer attention per (band layer, query head) under both wordings; look_again code prob; residuals
        p4 = od / "feat2.jsonl"
        if "feat2" in phases:
            for k, r in RA.items():
                if k in R2:
                    continue
                check_time(10)
                try:
                    out = feat2_item(k, r)
                except EmptySpan as e:
                    append_jsonl(od / "feat2_skipped.jsonl", [{"key": k, "reason": str(e)}])
                    continue
                R2[k], row = out; dirty["R2"] = True
                append_jsonl(p4, [row])
                if len(R2) % 25 == 0:
                    save_pt(R2, r2p); dirty["R2"] = False
            save_pt(R2, r2p); dirty["R2"] = False; print("feat2 done", len(R2), flush=True)
        # P5: FIT-only fitting: turn-1 probe, look_again probe (changed items), marker head selection ---------
        p5 = od / "fit.jsonl"
        if "fit" in phases and not p5.exists():
            def logreg(X, y):
                mu, sd = X.mean(0), X.std(0) + 1e-4
                w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
                opt = torch.optim.LBFGS([w, b], max_iter=200); Z = (X - mu) / sd

                def closure():
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + 1e-2 * (w ** 2).sum()
                    loss.backward(); return loss
                opt.step(closure)
                return lambda Xn: torch.sigmoid(((Xn - mu) / sd) @ w + b).detach()

            def cv_probe(keys_fit, keys_all, feat, label):
                """5-fold CV on FIT picks the layer; returns {key: score} (out-of-fold on FIT) and CV AUCs."""
                if len(keys_fit) < 50 or len({label(k) for k in keys_fit}) < 2:
                    return {}, {}
                rng = random.Random(SEED); order = list(keys_fit); rng.shuffle(order)
                fold = {k: i % 5 for i, k in enumerate(order)}
                y = lambda ks: torch.tensor([float(label(k)) for k in ks])
                X = lambda ks, li: torch.stack([feat(k)[li].float() for k in ks])
                cv, oof = {}, {}
                for li in range(len(PL)):
                    sc = {}
                    for f in range(5):
                        tr = [k for k in keys_fit if fold[k] != f]; te = [k for k in keys_fit if fold[k] == f]
                        sc.update(zip(te, map(float, logreg(X(tr, li), y(tr))(X(te, li)))))
                    cv[PL[li]] = auc([sc[k] for k in keys_fit], [label(k) for k in keys_fit]); oof[li] = sc
                li = max(range(len(PL)), key=lambda i: cv[PL[i]] or 0)
                full = logreg(X(keys_fit, li), y(keys_fit)); rest = [k for k in keys_all if k not in fold]
                out = dict(oof[li]); out.update(zip(rest, map(float, full(X(rest, li)))) if rest else {})
                return out, {"cv_auc": cv, "layer": PL[li]}

            fit_t1 = [k for k in R1 if T1[k]["split"] == "fit"]
            pt1, info_t1 = cv_probe(fit_t1, list(R1), lambda k: R1[k], lambda k: T1[k]["a1"] == T1[k]["expected"])
            chk = [k for k in R2 if R2[k]["la_resid"] is not None and RA[k]["la"] != T1[k]["a1"]]
            fit_la = [k for k in chk if T1[k]["split"] == "fit"]
            pla, info_la = cv_probe(fit_la, chk, lambda k: R2[k]["la_resid"], lambda k: RA[k]["la"] == T1[k]["expected"])
            # marker heads: among FIT a1-right items, look_again attention, broken vs kept, top-16 by most negative t
            fr = [k for k in R2 if T1[k]["split"] == "fit" and T1[k]["a1"] == T1[k]["expected"] and RA[k]["la"] is not None]
            heads = []
            if fr and len({RA[k]["la"] != T1[k]["a1"] for k in fr}) == 2:
                A = torch.stack([R2[k]["att"][1].float() for k in fr]); yb = torch.tensor([RA[k]["la"] != T1[k]["a1"] for k in fr])
                x1, x0 = A[yb], A[~yb]
                t = (x1.mean(0) - x0.mean(0)) / torch.sqrt(x1.var(0) / len(x1) + x0.var(0) / len(x0) + 1e-12)
                flat = t.flatten().argsort()[:N_HEADS_SEL]
                heads = [(BAND[int(i) // NH], int(i) % NH) for i in flat]
            hs = lambda k, wi: float(sum(R2[k]["att"][wi][BAND.index(l), h].float() for l, h in heads) / len(heads)) if heads else None
            rows = [{"key": k, "probe_t1": pt1.get(k), "probe_la": pla.get(k),
                     "la_head_score": hs(k, 1) if k in R2 else None, "neutral_head_score": hs(k, 0) if k in R2 else None}
                    for k in T1]
            write_atomic(p5, "".join(json.dumps(r) + "\n" for r in rows))      # all or nothing
            write_atomic(od / "fit_info.json", json.dumps({"probe_t1": info_t1, "probe_la": info_la, "marker_heads": heads,
                                                          "n_fit_t1": len(fit_t1), "n_fit_changed": len(fit_la)}, indent=2))
            print("fit done:", info_t1, info_la, "heads", heads[:8], flush=True)
        # P6: suppression contrast (steering) --------------------------------------------------------------
        p6 = od / "steer.jsonl"
        steer_rows = read_jsonl(p6)
        if "steer" in phases and steer_on:
            recs, _ = build_records(od)
            fit = [r for r in recs if r["split"] == "fit"]
            best_s = max(("p_code", "probe_t1"), key=lambda s: auc([r[s] for r in fit], [r["right1"] for r in fit]) or 0)
            ref = sorted(r[best_s] for r in fit if r[best_s] is not None)
            conf = lambda v: (sum(x <= v for x in ref) / len(ref)) if (ref and v is not None) else 0.5
            fk = [r["key"] for r in fit if r["key"] in R2]
            if not fk:
                raise RuntimeError("no FIT items with re-ask features: the steering direction would need TEST items")
            d = torch.stack([R2[k]["final"][1].float() - R2[k]["final"][0].float() for k in fk]).mean(0).cuda()
            g = torch.Generator().manual_seed(SEED)
            rnd = torch.randn(d.shape[0], generator=g).cuda(); rnd = rnd / rnd.norm() * d.norm()
            test = [r for r in recs if r["split"] == "test" and r["key"] in R2]
            rng = random.Random(SEED)
            tr_, tw_ = [r for r in test if r["right1"]], [r for r in test if not r["right1"]]
            sub = rng.sample(tr_, min(80, len(tr_))) + rng.sample(tw_, min(80, len(tw_)))
            keys = [r["key"] for r in sub]; c = [conf(r[best_s]) for r in sub]
            prompts, starts = {}, {}
            for w in ("neutral", "look_again"):
                prompts[w] = [tpl(reask_messages(byk[k], T1[k]["text1"], w)) for k in keys]
                starts[w] = []
                for k, p in zip(keys, prompts[w]):
                    _, s_at = char_span(p, T1[k]["text1"], LOOK if w == "look_again" else NEUTRAL)
                    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
                    starts[w].append(min(i for i, (s0, e0) in enumerate(enc["offset_mapping"]) if s0 >= s_at))
            one = [1.0] * len(keys)
            conds = [("neutral_greedy", "neutral", None), ("la_greedy", "look_again", None)] + \
                [(f"la_minus_{a}d", "look_again", ([-a * x for x in one], d)) for a in (0.5, 1.0, 2.0)] + \
                [("la_minus_conf_d", "look_again", ([-x for x in c], d)), ("la_minus_rand", "look_again", ([-1.0] * len(keys), rnd))]
            write_atomic(od / "steer_meta.json", json.dumps({"confidence_signal": best_s, "d_norm": float(d.norm()), "n_fit_for_d": len(fk),
                                                            "steer_layer": STEER, "conditions": [x[0] for x in conds], "n_subset": len(keys)}, indent=2))
            cnt = collections.Counter(r["condition"] for r in steer_rows)
            done_conds = {c for c, n in cnt.items() if n == len(keys)}   # a partly written condition is run again
            for name, w, sv in conds:
                if name in done_conds:          # one condition = one append; a truncated last line is dropped on read
                    continue
                check_time(last["chunk"]); t0 = time.time()
                txt = generate(prompts[w], False, None if sv is None else (sv[0], sv[1], starts[w]))
                append_jsonl(p6, [{"key": k, "condition": name, "right1": r["right1"], "a1": r["a1"], "expected": r["expected"],
                                   "conf": c[i], "choice": parse(txt[i], byk[k]["options"])[0], "text": txt[i]}
                                  for i, (k, r) in enumerate(zip(keys, sub))])
                last["chunk"] = time.time() - t0
                print(f"steer {name} done  {left()/60:.1f} min left", flush=True)
    except StopRun as e:
        print(str(e), flush=True)
    finally:
        if dirty["R1"]:
            save_pt(R1, r1p)
        if dirty["R2"]:
            save_pt(R2, r2p)
    print(f"DONE {args.model} - copy {od} back; stop the instance when both models are finished", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dry-run", "run", "analyze"))
    ap.add_argument("--model", choices=sorted(MODELS), default="gemma2-9b")
    ap.add_argument("--outdir", help=f"root; the model name is appended (default {OUTROOT})")
    ap.add_argument("--limit", type=int, help="first N items only (smoke test)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--cap-minutes", type=float, help="hard wall-clock cap per model (default: gemma2-9b 75, qwen3-4b 40)")
    ap.add_argument("--steer", dest="steer", action="store_true", default=None, help="force the steering arm on")
    ap.add_argument("--no-steer", dest="steer", action="store_false", help="force the steering arm off")
    ap.add_argument("--phases", help=f"comma list from {','.join(PHASES)} (default: all, in order)")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    {"dry-run": dry_run, "run": run, "analyze": analyze}[a.mode](a)


if __name__ == "__main__":
    main()
