"""Post hoc analysis of the aysure GPU gate run (2026-11-29). No GPU, no torch, no model weights.

Every number marked "post hoc" in the docs/interp_results.md sections "GPU gate run results (2026-11-29)" and
"Response to review (post hoc, 2026-11-29)" comes from this script. The review answers (steering selectivity, Wilson
and McNemar tests, random-control norms, marker power, correctness gates, break-even calculation) are in the JSON block
"review_2026_11_29". These analyses were chosen AFTER the run data were seen. They are not pre-registered.

Reads only results/interp/aysure_gate/{gemma2-9b,qwen3-4b}/ (turn1, feat1, reask, feat2, fit JSONL; fit_info.json;
steer.jsonl). Joins rows with build_records() from aysure_gate_gpu.py (stdlib part only), so items and TEST split are
the same as in analysis.json.
Writes results/interp/aysure_posthoc.json and results/interp/aysure_posthoc.txt.
Bootstrap: 2,000 resamples over TEST items, fixed seed 1684 for each quantity, so reruns give identical output.

Usage: python3 scripts/interp/aysure_posthoc.py [--root results/interp/aysure_gate] [--out results/interp/aysure_posthoc]
                                               [--qwen-tokenizer PATH/TO/tokenizer.json]
A plain run (no flag, stdlib only) reproduces the saved results/interp/aysure_posthoc.{json,txt}. The exact Qwen3
token counts come from results/interp/aysure_gate/qwen3-4b/reply_token_counts.json, which --qwen-tokenizer
regenerates (Qwen/Qwen3-4B tokenizer.json at revision 1cfa9a7208912126459214e8b04321603b3df60c; its sha256 is stored
in the file).
"""
import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aysure_gate_gpu as g  # noqa: E402  (stdlib helpers only; torch is imported only inside run())

B, SEED = 2000, 1684
MODELS = ("gemma2-9b", "qwen3-4b")
# Shortest Qwen3 reply (in words) that had 253 or more tokens, measured with the Qwen3 tokenizer on 2026-11-29.
# Used as a rough "may be at the cap" bound for Gemma, whose tokenizer is gated. Chosen after the data were seen.
LONG_WORDS = 118


def ci(vals):
    v = sorted(vals)
    return [v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]]


def boot_mean(d):
    rng = random.Random(SEED); n = len(d)
    return [sum(d) / n] + ci([sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)])


def boot_auc(score, y):
    rng = random.Random(SEED); n = len(y); vals = []
    for _ in range(B):
        s = [rng.randrange(n) for _ in range(n)]
        a = g.auc([score[i] for i in s], [y[i] for i in s])
        if a is not None:
            vals.append(a)
    return [g.auc(score, y)] + ci(vals)


def analyze_model(od):
    recs, dropped = g.build_records(od)
    test = [r for r in recs if r["split"] == "test"]
    fit = [r for r in recs if r["split"] == "fit"]
    R = [r for r in test if r["right1"]]; W = [r for r in test if not r["right1"]]
    for r in recs:
        r["agree3"] = sum(x == r["a1"] for x in (r["a1"], r["a2"], r["a3"]))
    out = {"n_test": len(test), "n_test_right": len(R), "n_test_wrong": len(W), "dropped": dict(dropped)}
    out["e0_test"] = {"la_break": sum(r["la"] != r["a1"] for r in R) / len(R),
                      "neutral_break": sum(r["neutral"] != r["a1"] for r in R) / len(R),
                      "la_fix": sum(r["la"] == r["expected"] for r in W) / len(W),
                      "neutral_fix": sum(r["neutral"] == r["expected"] for r in W) / len(W)}
    out["auc_a1_right_test"] = {s: g.auc([r[s] for r in test if r[s] is not None], [r["right1"] for r in test if r[s] is not None])
                                for s in ("p_code", "code_margin", "probe_t1", "agree3")}
    out["auc_broken_vs_kept_agree3"] = g.auc([r["agree3"] for r in R], [r["changed"] for r in R])
    ch = [r for r in test if r["changed"] and r["delta"] != 0]
    out["auc_fix_vs_break_ci"] = {}
    for s in ("la_head_score", "e3_la_head_score", "fresh_rescore", "probe_la", "la_p_code"):
        cc = [r for r in ch if r[s] is not None]
        if len(cc) > 5 and len({r["delta"] > 0 for r in cc}) == 2:
            out["auc_fix_vs_break_ci"][s] = boot_auc([r[s] for r in cc], [r["delta"] > 0 for r in cc]) + [len(cc)]

    def net(accept):
        return [(r["delta"] if (r["changed"] and accept(r)) else 0) for r in test]
    rules = {"confirmed_a2_only": lambda r: r["la"] == r["a2"],
             "confirmed_a2_or_a3": lambda r: r["la"] in (r["a2"], r["a3"]),
             "design_gate_agree3_lt3": lambda r: r["agree3"] < 3}
    out["rules_net_vs_never"] = {}
    for k, f in rules.items():
        acc = [r for r in test if r["changed"] and f(r)]
        out["rules_net_vs_never"][k] = {"net_ci": boot_mean(net(f)), "fixes": sum(r["delta"] > 0 for r in acc),
                                        "breaks": sum(r["delta"] < 0 for r in acc)}
    vd = []
    for r in test:
        top = collections.Counter([r["a1"], r["a2"], r["a3"]]).most_common(1)[0]
        vd.append(int((top[0] if top[1] >= 2 else r["a1"]) == r["expected"]) - int(r["right1"]))
    out["vote3_minus_never"] = boot_mean(vd)
    cd = net(rules["confirmed_a2_or_a3"])
    out["confirmed_a2_or_a3_minus_vote3"] = boot_mean([a - b for a, b in zip(cd, vd)])
    # Optimistic upper bound: best sign and threshold chosen on TEST itself (in-sample).
    out["optimistic_in_sample_best_gain"] = {}
    for s in ("fresh_rescore", "probe_la", "la_p_code"):
        cc = [r for r in test if r["changed"] and r[s] is not None]
        best = 0
        for tau in sorted({r[s] for r in cc}):
            for sign in (1, -1):
                best = max(best, sum(r["delta"] for r in cc if sign * r[s] >= sign * tau))
        out["optimistic_in_sample_best_gain"][s] = {"items": best, "points": best / len(test)}
    out["fit_changed"] = {"total": sum(r["changed"] for r in fit), "fixes": sum(r["delta"] > 0 for r in fit if r["changed"]),
                          "breaks": sum(r["delta"] < 0 for r in fit if r["changed"])}
    # Parser sensitivity: look_again answer = last code anywhere when the final-line parse failed; only a1 required.
    t1 = {r["key"]: r for r in g.read_jsonl(Path(od) / "turn1.jsonl")}
    rr, br, ww, fx = 0, 0, 0, 0
    for x in g.read_jsonl(Path(od) / "reask.jsonl"):
        a = t1[x["key"]]; la = x["la"] or x.get("la_anywhere")
        if a["split"] != "test" or a["a1"] is None or la is None:
            continue
        if a["a1"] == a["expected"]:
            rr += 1; br += la != a["a1"]
        else:
            ww += 1; fx += la == a["expected"]
    out["parser_sensitivity_la_anywhere"] = {"right": rr, "break_rate": br / rr, "wrong": ww, "fix_rate": fx / ww,
                                             "always_minus_never": (fx - br) / (rr + ww)}
    rows = g.read_jsonl(Path(od) / "steer.jsonl")
    if rows:
        by = collections.defaultdict(dict)
        for r in rows:
            by[r["key"]][r["condition"]] = r
        conds = sorted({r["condition"] for r in rows})
        keys = [k for k, d in by.items() if all(d.get(c, {}).get("choice") is not None for c in conds)]
        ok = lambda k, c: int(by[k][c]["choice"] == by[k][c]["expected"])
        out["steer_minus_random"] = {c: boot_mean([ok(k, c) - ok(k, "la_minus_rand") for k in keys])
                                     for c in ("la_minus_1.0d", "la_minus_2.0d", "la_minus_conf_d")}
        out["steer_n"] = len(keys)
    return out


# ---------------------------------------------------------------------------- review additions (2026-11-29)
def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    ph = k / n; den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [mid - half, mid + half]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p: b, c are the discordant counts."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi_inv(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def hanley_mcneil_se(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


def min_detectable_auc(n1, n0, alpha_z=1.959964, power_z=0.841621):
    """Smallest AUC > 0.5 that a two-sided 5% test detects with 80% power (Hanley-McNeil variances)."""
    se0 = hanley_mcneil_se(0.5, n1, n0)
    lo, hi = 0.5, 0.99
    for _ in range(60):
        a = (lo + hi) / 2
        ok = (a - 0.5) >= alpha_z * se0 + power_z * hanley_mcneil_se(a, n1, n0)
        lo, hi = (lo, a) if ok else (a, hi)
    return hi


def binormal_max_gain(auc_value, n_from_wrong, q_fix, n_from_right, n_items):
    """Best net gain (points) of an accept-the-change gate that uses an equal-variance binormal "a1 is wrong" signal with
    the given AUC, applied to the changed answers. Assumes P(fix | a1 wrong, changed) = q_fix for all signal values."""
    dp = math.sqrt(2) * phi_inv(auc_value)
    best = (0.0, None)
    for i in range(-400, 801):
        t = i / 100
        tpr, fpr = 1 - phi(t - dp), 1 - phi(t)
        gain = (n_from_wrong * q_fix * tpr - n_from_right * fpr) / n_items
        if gain > best[0]:
            best = (gain, {"accept_share_from_wrong": tpr, "accept_share_from_right": fpr})
    return best


def review(od, recs):
    """Answers to the external review (post hoc). Gemma steering + gate questions."""
    out = {}
    test = [r for r in recs if r["split"] == "test"]
    N = len(test)
    R = [r for r in test if r["right1"]]; W = [r for r in test if not r["right1"]]
    chg = [r for r in test if r["changed"]]
    n_from_right = sum(r["right1"] for r in chg)
    n_from_wrong = len(chg) - n_from_right
    n_fix = sum(r["delta"] > 0 for r in chg)
    q = n_fix / n_from_wrong if n_from_wrong else None
    p_wrong = len(W) / N
    fix_w = sum(r["la"] == r["expected"] for r in W) / len(W)
    brk_r = sum(r["changed"] for r in R) / len(R)
    out["break_even"] = {
        "P(wrong)": p_wrong, "P(fix|wrong)": fix_w, "P(break|right)": brk_r,
        "reask_gain_term": fix_w * p_wrong, "reask_loss_term": brk_r * (1 - p_wrong),
        "changed": len(chg), "changed_from_right(breaks)": n_from_right, "changed_from_wrong": n_from_wrong,
        "fixes": n_fix, "q=P(fix|changed from wrong)": q,
        "base_share_from_wrong_among_changed": n_from_wrong / len(chg) if chg else None,
        "needed_share_from_wrong_among_accepted (1/(1+q))": 1 / (1 + q) if q else None,
        "needed_likelihood_ratio (breaks/fixes)": n_from_right / n_fix if n_fix else None}
    if q:
        out["binormal_max_gain_points"] = {f"{a:.2f}": round(100 * binormal_max_gain(a, n_from_wrong, q, n_from_right, N)[0], 3)
                                           for a in (0.60, 0.65, 0.70, 0.71, 0.75, 0.80, 0.85, 0.90, 0.95)}
        need = None
        for k in range(500, 1000):
            if binormal_max_gain(k / 1000, n_from_wrong, q, n_from_right, N)[0] >= 0.01:
                need = k / 1000
                break
        out["binormal_auc_needed_for_1_point"] = need
    # empirical best precision with turn-1 signals among changed answers (any threshold, >= 10 accepted), TEST
    out["empirical_best_share_from_wrong"] = {}
    for s, sign in (("p_code", -1), ("probe_t1", -1), ("code_margin", -1)):
        cc = sorted([r for r in chg if r[s] is not None], key=lambda r: sign * r[s], reverse=True)
        best = (0, 0)
        for k in range(10, len(cc) + 1):
            share = sum(not r["right1"] for r in cc[:k]) / k
            if share > best[0]:
                best = (share, k)
        out["empirical_best_share_from_wrong"][s] = {"share": best[0], "accepted": best[1]}
    # 5. correctness signals on TEST
    out["correctness_auc_test"] = {s: g.auc([r[s] for r in test if r[s] is not None], [r["right1"] for r in test if r[s] is not None])
                                   for s in ("p_code", "probe_t1", "code_margin")}
    # 4. power for the marker
    n1, n0 = n_fix, n_from_right
    out["marker_power"] = {"fixes": n1, "breaks": n0, "min_detectable_auc_80pct": min_detectable_auc(n1, n0),
                           "se_null": hanley_mcneil_se(0.5, n1, n0)}
    # 1-3. steering
    rows = g.read_jsonl(Path(od) / "steer.jsonl")
    if rows:
        by = collections.defaultdict(dict)
        for r in rows:
            by[r["key"]][r["condition"]] = r
        conds = ["neutral_greedy", "la_greedy", "la_minus_0.5d", "la_minus_1.0d", "la_minus_2.0d", "la_minus_conf_d", "la_minus_rand"]
        keys = sorted(k for k, d in by.items() if all(d.get(c, {}).get("choice") is not None for c in conds))
        right = [k for k in keys if by[k]["la_greedy"]["right1"]]; wrong = [k for k in keys if not by[k]["la_greedy"]["right1"]]
        changed = lambda k, c: by[k][c]["choice"] != by[k][c]["a1"]
        fixed = lambda k, c: by[k][c]["choice"] == by[k][c]["expected"]
        st = {"n": len(keys), "n_right": len(right), "n_wrong": len(wrong), "conditions": {}}
        for c in conds:
            br = sum(changed(k, c) for k in right); ch_w = sum(changed(k, c) for k in wrong); fx = sum(fixed(k, c) for k in wrong)
            st["conditions"][c] = {"change_rate_right": br / len(right), "change_rate_wrong": ch_w / len(wrong),
                                   "breaks": br, "breaks_wilson": wilson(br, len(right)),
                                   "fixes": fx, "fixes_wilson": wilson(fx, len(wrong)), "wrong_to_wrong": ch_w - fx,
                                   "fix_share_among_fix_or_break": fx / (fx + br) if fx + br else None,
                                   "fix_to_break_ratio": fx / br if br else None}
        rng_keys = list(range(len(keys)))
        for ref in ("la_greedy", "neutral_greedy"):
            for c in conds:
                if c == ref:
                    continue
                b_ = sum(changed(k, ref) and not changed(k, c) for k in right); c_ = sum(changed(k, c) and not changed(k, ref) for k in right)
                fb = sum(fixed(k, ref) and not fixed(k, c) for k in wrong); fc = sum(fixed(k, c) and not fixed(k, ref) for k in wrong)
                # paired bootstrap of the fix share among fix-or-break answers (condition minus reference)
                rng = random.Random(SEED); diffs = []
                for _ in range(B):
                    smp = [keys[rng.randrange(len(keys))] for _ in rng_keys]
                    def share(cond):
                        f_ = sum(1 for k in smp if not by[k][cond]["right1"] and fixed(k, cond))
                        b2 = sum(1 for k in smp if by[k][cond]["right1"] and changed(k, cond))
                        return f_ / (f_ + b2) if f_ + b2 else None
                    a_, r_ = share(c), share(ref)
                    if a_ is not None and r_ is not None:
                        diffs.append(a_ - r_)
                pt_c, pt_r = st["conditions"][c]["fix_share_among_fix_or_break"], st["conditions"][ref]["fix_share_among_fix_or_break"]
                st[f"{c} vs {ref}"] = {
                    "breaks_removed": b_, "breaks_added": c_, "breaks_mcnemar_p": mcnemar_exact(b_, c_),
                    "fixes_lost": fb, "fixes_gained": fc, "fixes_mcnemar_p": mcnemar_exact(fb, fc),
                    "fix_rate_change_ci": boot_mean([int(fixed(k, c)) - int(fixed(k, ref)) for k in wrong]),
                    "break_rate_change_ci": boot_mean([int(changed(k, c)) - int(changed(k, ref)) for k in right]),
                    "fix_share_change": (pt_c - pt_r) if pt_c is not None and pt_r is not None else None,
                    "fix_share_change_ci": ci(diffs)}
        meta = json.loads((Path(od) / "steer_meta.json").read_text())
        mean_c = sum(by[k]["la_minus_conf_d"]["conf"] for k in keys) / len(keys)
        st["norms"] = {"d_norm_logged": meta["d_norm"], "random_norm_logged": None,
                       "random_norm_by_code": "rnd / rnd.norm() * d.norm(), coefficient -1.0 (aysure_gate_gpu.py run(), P6)",
                       "effective_norm": {"la_minus_0.5d": 0.5 * meta["d_norm"], "la_minus_1.0d": meta["d_norm"],
                                          "la_minus_2.0d": 2 * meta["d_norm"], "la_minus_conf_d_mean": mean_c * meta["d_norm"],
                                          "la_minus_rand": meta["d_norm"]},
                       "layer": meta["steer_layer"], "positions": "same: re-ask sentence start to end, and every generated token"}
        out["steering"] = st
    return out


CALL_FIELDS = {"a1": ("turn1", "text1", "a1_status"), "a2": ("turn1", "text2", "a2_status"),
               "a3": ("turn1", "text3", "a3_status"), "neutral": ("reask", "text_neutral", "neutral_status"),
               "look_again": ("reask", "text_la", "la_status")}
COUNTS_FILE = "reply_token_counts.json"
QWEN_TOKENIZER = {"repo": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c", "file": "tokenizer.json"}


def write_token_counts(od, tokenizer_json):
    """Regenerate OD/reply_token_counts.json from the pinned Qwen3 tokenizer (needs the `tokenizers` package)."""
    import hashlib
    from tokenizers import Tokenizer      # optional dependency, only for regenerating the counts file
    od = Path(od)
    tk = Tokenizer.from_file(str(tokenizer_json))
    rows = {"turn1": g.read_jsonl(od / "turn1.jsonl"), "reask": g.read_jsonl(od / "reask.jsonl")}
    counts = collections.defaultdict(dict)
    for call, (src, text, _) in CALL_FIELDS.items():
        for r in rows[src]:
            counts[r["key"]][call] = len(tk.encode(r[text], add_special_tokens=False).ids)
    doc = {"description": "Token count of each saved reply (no special tokens), for the post hoc length-cap check.",
           "tokenizer": dict(QWEN_TOKENIZER, sha256=hashlib.sha256(Path(tokenizer_json).read_bytes()).hexdigest()),
           "counts": {k: counts[k] for k in sorted(counts)}}
    (od / COUNTS_FILE).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return od / COUNTS_FILE


def length_check(od, recs, max_new):
    """Reply-length confound (Lee, arXiv 2611.11035): replies were capped at max_new tokens. Post hoc.
    The run saved no token counts. If OD/reply_token_counts.json exists (made once with --qwen-tokenizer), exact
    counts are used; otherwise only character and word lengths. The Gemma tokenizer is gated, so Gemma has no file."""
    od = Path(od)
    src = {"turn1": g.read_jsonl(od / "turn1.jsonl"), "reask": g.read_jsonl(od / "reask.jsonl")}
    t1 = {r["key"]: r for r in src["turn1"]}
    ra = {r["key"]: r for r in src["reask"]}
    calls = {c: [(r[t], r[u], r["key"]) for r in src[s_]] for c, (s_, t, u) in CALL_FIELDS.items()}
    cf = od / COUNTS_FILE
    tc = json.loads(cf.read_text()) if cf.exists() else None
    out = {"max_new": max_new, "exact_token_counts": tc is not None, "calls": {}}
    if tc:
        out["token_counts_file"] = {"tokenizer": tc["tokenizer"]}
    for name, rows3 in calls.items():
        rows = [(t, u) for t, u, _ in rows3]
        words = [len(t.split()) for t, _ in rows]
        info = {"n": len(rows), "unparsed": sum(u != "ok" for _, u in rows),
                "unparsed_share": sum(u != "ok" for _, u in rows) / len(rows),
                "max_words": max(words), "max_chars": max(len(t) for t, _ in rows),
                "no_final_line_and_long": sum(u != "ok" and w >= LONG_WORDS for w, (_, u) in zip(words, rows)),
                "max_words_no_final_line": max([w for w, (_, u) in zip(words, rows) if u != "ok"], default=0)}
        if tc:
            toks = [tc["counts"][k][name] for _, _, k in rows3]
            cap = [u for k, (_, u) in zip(toks, rows) if k >= max_new]
            info.update({"max_tokens": max(toks), "at_cap": len(cap), "at_cap_share": len(cap) / len(rows),
                         "at_cap_without_final_line": sum(u != "ok" for u in cap),
                         "at_cap_without_final_line_share": sum(u != "ok" for u in cap) / len(rows)})
        out["calls"][name] = info
    # break and fix rates: look_again replies with and without a parsed final line (TEST, parsed a1 only)
    grp = {"complete": [0, 0, 0, 0], "no_final_line": [0, 0, 0, 0]}   # right, breaks, wrong, fixes
    no_code = 0
    for k, r in ra.items():
        a = t1[k]
        if a["split"] != "test" or a["a1"] is None:
            continue
        g_ = "complete" if r["la_status"] == "ok" else "no_final_line"
        la = r["la"] or r.get("la_anywhere")
        if la is None:
            no_code += 1
            continue
        c = grp[g_]
        if a["a1"] == a["expected"]:
            c[0] += 1; c[1] += la != a["a1"]
        else:
            c[2] += 1; c[3] += la == a["expected"]
    out["rates_by_completeness_test"] = {k: {"right": v[0], "break_rate": v[1] / v[0] if v[0] else None,
                                            "wrong": v[2], "fix_rate": v[3] / v[2] if v[2] else None}
                                        for k, v in grp.items()}
    out["no_code_anywhere_test"] = no_code
    # length and outcome, among changed TEST answers (same items as the main analysis)
    test = [r for r in recs if r["split"] == "test"]
    ch = [r for r in test if r["changed"] and r["delta"] != 0]
    R = [r for r in test if r["right1"]]
    wl = lambda r: len(ra[r["key"]]["text_la"].split())
    w1 = lambda r: len(t1[r["key"]]["text1"].split())
    out["auc_len"] = {}
    if len({r["delta"] > 0 for r in ch}) == 2:
        out["auc_len"]["fix_vs_break_la_words"] = boot_auc([wl(r) for r in ch], [r["delta"] > 0 for r in ch]) + [len(ch)]
        out["auc_len"]["fix_vs_break_a1_words"] = boot_auc([w1(r) for r in ch], [r["delta"] > 0 for r in ch]) + [len(ch)]
    if len({r["changed"] for r in R}) == 2:
        out["auc_len"]["broken_vs_kept_la_words"] = boot_auc([wl(r) for r in R], [r["changed"] for r in R]) + [len(R)]
    srt = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    out["median_la_words"] = {"fixes": srt([wl(r) for r in ch if r["delta"] > 0]), "breaks": srt([wl(r) for r in ch if r["delta"] < 0]),
                              "kept_right": srt([wl(r) for r in R if not r["changed"]])}
    return out


def fmt(res):
    p = lambda x: f"{100 * x:+.1f}"
    pc = lambda v: f"{p(v[0])} [{p(v[1])}, {p(v[2])}] points"
    a3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    lines = ["aysure post hoc analysis (chosen after the data were seen). Seed 1684, 2,000 bootstrap resamples."]
    for m, o in res.items():
        lines += [f"\n== {m}: TEST {o['n_test']} ({o['n_test_right']} right a1, {o['n_test_wrong']} wrong); dropped {o['dropped']}",
                  "E0 (TEST): look_again break {la_break:.3f}, neutral break {neutral_break:.3f}, look_again fix {la_fix:.3f}, "
                  "neutral fix {neutral_fix:.3f}".format(**o["e0_test"]),
                  "AUC 'a1 right' (TEST): " + ", ".join(f"{k} {v:.3f}" for k, v in o["auc_a1_right_test"].items()),
                  f"AUC broken vs kept, agreement (agree3): {o['auc_broken_vs_kept_agree3']:.3f} "
                  f"(either direction {max(o['auc_broken_vs_kept_agree3'], 1 - o['auc_broken_vs_kept_agree3']):.3f})"]
        for s, v in o["auc_fix_vs_break_ci"].items():
            lines.append(f"AUC fix vs break among changed, {s}: {a3(v)} (n={v[3]})")
        for k, v in o["rules_net_vs_never"].items():
            lines.append(f"rule {k}: {pc(v['net_ci'])} vs never; fixes {v['fixes']}, breaks {v['breaks']}")
        lines += [f"vote3 minus never: {pc(o['vote3_minus_never'])}",
                  f"confirmed (a2 or a3) minus vote3: {pc(o['confirmed_a2_or_a3_minus_vote3'])}"]
        for s, v in o["optimistic_in_sample_best_gain"].items():
            lines.append(f"optimistic in-sample best gain, {s}: {v['items']} items = {p(v['points'])} points")
        lines.append("FIT changed answers: {total} ({fixes} fixes, {breaks} breaks)".format(**o["fit_changed"]))
        ps = o["parser_sensitivity_la_anywhere"]
        lines.append(f"parser sensitivity (look_again last code anywhere): break {ps['break_rate']:.3f}, fix {ps['fix_rate']:.3f}, "
                     f"always minus never {p(ps['always_minus_never'])} points")
        for c, v in o.get("steer_minus_random", {}).items():
            lines.append(f"steering {c} minus random vector (n={o['steer_n']}): {pc(v)}")
        rv = o.get("review_2026_11_29")
        if rv:
            lines.append("-- review answers (post hoc, 2026-11-29)")
            be = rv["break_even"]
            lines.append("break-even: P(fix|wrong)*P(wrong) = {:.3f}*{:.3f} = {:.3f}; P(break|right)*P(right) = {:.3f}*{:.3f} = {:.3f}".format(
                be["P(fix|wrong)"], be["P(wrong)"], be["reask_gain_term"], be["P(break|right)"], 1 - be["P(wrong)"], be["reask_loss_term"]))
            lines.append("changed answers {}: from right (breaks) {}, from wrong {} (fixes {}, q = {:.3f}); share from wrong {:.3f}; "
                         "needed share from wrong among accepted 1/(1+q) = {:.3f}; needed likelihood ratio {:.2f}".format(
                             be["changed"], be["changed_from_right(breaks)"], be["changed_from_wrong"], be["fixes"],
                             be["q=P(fix|changed from wrong)"] or 0, be["base_share_from_wrong_among_changed"] or 0,
                             be["needed_share_from_wrong_among_accepted (1/(1+q))"] or 0, be["needed_likelihood_ratio (breaks/fixes)"] or 0))
            if "binormal_max_gain_points" in rv:
                lines.append("binormal max gain (points) by AUC of an 'a1 wrong' signal: " +
                             ", ".join(f"{k}: {v:+.3f}" for k, v in rv["binormal_max_gain_points"].items()))
                lines.append(f"binormal AUC needed for +1 point: {rv['binormal_auc_needed_for_1_point']}")
            lines.append("empirical best share from wrong among accepted changes (>= 10 accepted, TEST): " + ", ".join(
                f"{k} {v['share']:.3f} (k={v['accepted']})" for k, v in rv["empirical_best_share_from_wrong"].items()))
            lines.append("AUC 'a1 correct' on TEST: " + ", ".join(f"{k} {v:.3f}" for k, v in rv["correctness_auc_test"].items()))
            mp = rv["marker_power"]
            lines.append(f"marker power: fixes {mp['fixes']}, breaks {mp['breaks']}, null SE {mp['se_null']:.4f}, "
                         f"min detectable AUC (80% power, 5% two-sided) {mp['min_detectable_auc_80pct']:.3f}")
            lc = rv.get("length_cap")
            if lc:
                lines.append(f"length cap: max_new {lc['max_new']}; exact token counts: {lc['exact_token_counts']}")
                for c, v in lc["calls"].items():
                    extra = (f"; max tokens {v['max_tokens']}, at cap {v['at_cap']} ({v['at_cap_share']:.4f}), at cap without final line "
                             f"{v['at_cap_without_final_line']} ({v['at_cap_without_final_line_share']:.4f})") if "max_tokens" in v else ""
                    lines.append(f"  {c:10s} n {v['n']}, no final line {v['unparsed']} ({v['unparsed_share']:.4f}), "
                                 f"max words {v['max_words']}, max chars {v['max_chars']}, no final line and >= {LONG_WORDS} words "
                                 f"{v['no_final_line_and_long']}{extra}")
                for k, v in lc["rates_by_completeness_test"].items():
                    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
                    lines.append(f"  look_again {k:14s} right {v['right']} break {f3(v['break_rate'])} | wrong {v['wrong']} fix {f3(v['fix_rate'])}")
                lines.append(f"  look_again replies with no code anywhere (TEST): {lc['no_code_anywhere_test']}")
                for k, v in lc["auc_len"].items():
                    lines.append(f"  AUC {k}: {a3(v)} (n={v[3]})")
                lines.append(f"  median look_again words: {lc['median_la_words']}")
            st = rv.get("steering")
            if st:
                lines.append(f"steering subset n={st['n']} ({st['n_right']} right a1, {st['n_wrong']} wrong a1)")
                for c, v in st["conditions"].items():
                    lines.append("  {:16s} change right {:.3f} wrong {:.3f} | breaks {} [{:.3f}, {:.3f}] | fixes {} [{:.3f}, {:.3f}] | "
                                 "wrong->wrong {} | fix share {:.3f} | fix:break {:.2f}".format(
                                     c, v["change_rate_right"], v["change_rate_wrong"], v["breaks"], *v["breaks_wilson"],
                                     v["fixes"], *v["fixes_wilson"], v["wrong_to_wrong"], v["fix_share_among_fix_or_break"],
                                     v["fix_to_break_ratio"]))
                for k, v in st.items():
                    if " vs " in k:
                        lines.append("  {:32s} breaks -{} +{} (McNemar p {:.2g}) | fixes -{} +{} (McNemar p {:.2g}) | "
                                     "break rate {} | fix rate {} | fix share {:+.3f} [{:+.3f}, {:+.3f}]".format(
                                         k, v["breaks_removed"], v["breaks_added"], v["breaks_mcnemar_p"], v["fixes_lost"],
                                         v["fixes_gained"], v["fixes_mcnemar_p"], pc(v["break_rate_change_ci"]),
                                         pc(v["fix_rate_change_ci"]), v["fix_share_change"], *v["fix_share_change_ci"]))
                nm = st["norms"]
                lines.append("  norms: d {:.2f}; effective " .format(nm["d_norm_logged"]) +
                             ", ".join(f"{k} {v:.2f}" for k, v in nm["effective_norm"].items()) +
                             f"; random norm not logged, set by code: {nm['random_norm_by_code']}; layer {nm['layer']}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/interp/aysure_gate")
    ap.add_argument("--out", default="results/interp/aysure_posthoc", help="writes OUT.json and OUT.txt")
    ap.add_argument("--qwen-tokenizer", help="optional: regenerate ROOT/qwen3-4b/reply_token_counts.json from this Qwen3-4B "
                    "tokenizer.json (pinned revision; needs the `tokenizers` package) before the analysis. Not needed "
                    "for a normal run: the analysis reads the saved counts file.")
    a = ap.parse_args()
    if a.qwen_tokenizer:
        print("regenerated", write_token_counts(Path(a.root) / "qwen3-4b", a.qwen_tokenizer))
    res = {m: analyze_model(Path(a.root) / m) for m in MODELS if (Path(a.root) / m / "turn1.jsonl").exists()}
    for m in res:
        recs, _ = g.build_records(Path(a.root) / m)
        res[m]["review_2026_11_29"] = review(Path(a.root) / m, recs)
        max_new = json.loads((Path(a.root) / m / "meta.json").read_text())["max_new"]
        res[m]["review_2026_11_29"]["length_cap"] = length_check(Path(a.root) / m, recs, max_new)
    if not res:
        raise SystemExit(f"no model results under {a.root}")
    Path(a.out + ".json").write_text(json.dumps(res, indent=2) + "\n")
    txt = fmt(res)
    Path(a.out + ".txt").write_text(txt)
    print(txt, end="")
    print("saved", a.out + ".json", a.out + ".txt")


if __name__ == "__main__":
    main()
