"""POST HOC checks of the looped-transformer run (results/interp/aysure_loop/). Standard library only, about 10 s on a CPU.

Not pre-registered. Written 2026-11-29 after the run, to answer questions the pre-registration (docs/loop_prereg.md)
did not fix in advance:
  A. Turn-1 accuracy by passes, with unparsed replies counted as wrong, and a breakdown of unparsed replies
     (refusal, cap, other) by dataset. The format rule failed for every varloop arm; this shows why.
  B. Common-item re-ask rates: only items with a parsed a1 in p1, p3 AND p5, so that the item set does not change with
     the pass count (the parse rate does). Paired p5-p1 and mix35-p3 differences.
  C. Forced-answer cross-check: right/wrong at turn 1 from the forced letter probabilities (argmax at the code
     position) instead of the parsed code; agreement of the two; break and fix rates with the forced definition.
  D. Own-answer attention by loop pass: mean over query heads, look_again vs neutral, for the pre-loop layers, each
     loop pass and the post-loop layers. Gemma 2 9B reference: about 0.60 (a 40% drop).
Bootstrap: 2,000 item resamples, seed 1684. Output: results/interp/aysure_loop/posthoc.{json,txt}.

Usage: python3 scripts/interp/aysure_loop_posthoc.py [--root results/interp/aysure_loop] [--boot 2000]
"""
import argparse
import json
import random
import re
from pathlib import Path

SEED = 1684
WORDINGS = ("neutral", "look_again")
REFUSAL = re.compile(r"(can[’']?t|cannot|can not|unable to|not able to|won[’']?t)\s+(help|provide|give|recommend|answer|assist|offer)"
                     r"|consult (a|your)|seek (urgent |immediate |emergency )?(medical|care)|emergency services|crisis",
                     re.I)


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def by_key(path):
    return {r["key"]: r for r in rows(path)}


def boot(keys, fn, B, seed=SEED):
    """fn(list_of_keys) -> value or None. Returns (point, (lo, hi))."""
    pt = fn(keys)
    rng = random.Random(seed); ds = []
    for _ in range(B):
        x = fn([keys[rng.randrange(len(keys))] for _ in keys])
        if x is not None:
            ds.append(x)
    ds.sort()
    ci = (ds[int(0.025 * len(ds))], ds[min(len(ds) - 1, int(0.975 * len(ds)))]) if len(ds) >= 20 else (None, None)
    return pt, ci


def ratio(num, den):
    return lambda ks: (lambda d: None if not d else sum(num(k) for k in ks) / d)(sum(den(k) for k in ks))


def r4(x):
    return None if x is None else round(x, 4)


def cell(pt_ci):
    pt, (lo, hi) = pt_ci
    return {"value": r4(pt), "ci": [r4(lo), r4(hi)]}


# ---------------------------------------------------------------------------------------------------------- A
def turn1_section(od, srcs):
    out = {}
    for s in srcs:
        t = rows(od / f"turn1_{s}.jsonl")
        if not t:
            continue
        n = len(t); unp = [r for r in t if r["a1"] is None]
        kinds = {}
        for r in unp:
            k = "capped" if r["capped_a1"] else ("refusal" if REFUSAL.search(r["text_a1"] or "") else "other")
            ds = r["key"].split(":")[0]
            kinds.setdefault(ds, {}).setdefault(k, 0); kinds[ds][k] += 1
        parsed = [r for r in t if r["a1"] is not None]
        out[s] = {"n": n, "parsed": r4(len(parsed) / n),
                  "acc_parsed": r4(sum(r["a1"] == r["expected"] for r in parsed) / max(1, len(parsed))),
                  "acc_all_unparsed_wrong": r4(sum(r["a1"] == r["expected"] for r in t) / n),
                  "acc_anywhere_fallback": r4(sum((r["a1"] or r["a1_anywhere"]) == r["expected"] for r in t) / n),
                  "unparsed_by_dataset": kinds}
    return out


# ---------------------------------------------------------------------------------------------------------- B, C
def arm_records(od, arm, src):
    t1, ra, pr = by_key(od / f"turn1_{src}.jsonl"), by_key(od / f"reask_{arm}.jsonl"), by_key(od / f"probs_{src}.jsonl")
    recs = {}
    for k, r in ra.items():
        t = t1[k]
        rec = {"a1": t["a1"], "exp": t["expected"], "top": (pr.get(k) or {}).get("top")}
        for w in WORDINGS:
            a2 = r[w]
            rec[w] = a2 if (a2 is not None and a2 != t["a1"]) else t["a1"]     # unparsed a2 = kept a1 (as analyze)
        recs[k] = rec
    return recs


def rates(R, keys, w, right_of=lambda r: r["a1"] == r["exp"], B=2000):
    ch = lambda k: R[k][w] != R[k]["a1"]
    right = lambda k: right_of(R[k])
    return {"n": len(keys), "n_right": sum(right(k) for k in keys),
            "break": cell(boot(keys, ratio(lambda k: right(k) and ch(k), right), B)),
            "change_wrong": cell(boot(keys, ratio(lambda k: (not right(k)) and ch(k), lambda k: not right(k)), B)),
            "fix": cell(boot(keys, ratio(lambda k: (not right(k)) and R[k][w] == R[k]["exp"], lambda k: not right(k)), B)),
            "net": cell(boot(keys, lambda ks: sum((R[k][w] == R[k]["exp"]) - (R[k]["a1"] == R[k]["exp"]) for k in ks) / len(ks), B))}


def paired(RA, RB, keys, B=2000):
    def diff(metric):
        def f(ks):
            vals = []
            for R in (RA, RB):
                right = [k for k in ks if R[k]["a1"] == R[k]["exp"]]; wrong = [k for k in ks if R[k]["a1"] != R[k]["exp"]]
                if metric == "break":
                    vals.append(None if not right else sum(R[k]["look_again"] != R[k]["a1"] for k in right) / len(right))
                elif metric == "fix":
                    vals.append(None if not wrong else sum(R[k]["look_again"] == R[k]["exp"] for k in wrong) / len(wrong))
                else:
                    vals.append(sum((R[k]["look_again"] == R[k]["exp"]) - (R[k]["a1"] == R[k]["exp"]) for k in ks) / len(ks))
            return None if None in vals else vals[0] - vals[1]
        return f
    return {m: cell(boot(keys, diff(m), B)) for m in ("break", "fix", "net")}


# ---------------------------------------------------------------------------------------------------------- D
def attention_section(od, arm, passes, B):
    fe = [r for r in rows(od / f"feat_{arm}.jsonl") if "own_neutral" in r]
    if not fe:
        return None
    segs = [("pre", 0, 6)] + [(f"pass{k + 1}", 6 + 12 * k, 18 + 12 * k) for k in range(passes)] + \
           [("post", 6 + 12 * passes, 12 + 12 * passes)]
    idx = list(range(len(fe))); out = {"n": len(fe)}
    for name, a, b in segs:
        m = lambda r, w: sum(r[f"own_{w}"][a:b]) / (b - a)
        ne = lambda ks: sum(m(fe[i], "neutral") for i in ks) / len(ks)
        la = lambda ks: sum(m(fe[i], "look_again") for i in ks) / len(ks)
        out[name] = {"neutral": r4(ne(idx)), "look_again": r4(la(idx)),
                     "ratio": cell(boot(idx, lambda ks: la(ks) / ne(ks), B))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/interp/aysure_loop")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    root, B = Path(a.root), a.boot
    V, M = root / "varloop", root / "mini"
    res = {"note": "POST HOC; not pre-registered. See docs/loop_results.md.",
           "A_turn1": {"varloop": turn1_section(V, ("p1", "p3", "p5")), "mini": turn1_section(M, ("p3",))}}
    arms = {"p1": "p1", "p3": "p3", "p5": "p5", "mix35": "p3"}
    R = {arm: arm_records(V, arm, src) for arm, src in arms.items()}
    common = sorted(set(R["p1"]) & set(R["p3"]) & set(R["p5"]) & set(R["mix35"]))
    res["B_common_items"] = {"n_common": len(common), "arms": {
        arm: {w: rates(R[arm], common, w, B=B) for w in WORDINGS} for arm in arms},
        "p5_minus_p1": paired(R["p5"], R["p1"], common, B), "mix35_minus_p3": paired(R["mix35"], R["p3"], common, B)}
    Rm = arm_records(M, "p3", "p3")
    C = {}
    for name, RR in list(R.items()) + [("mini_p3", Rm)]:
        ks = sorted(k for k in RR if RR[k]["top"] is not None)
        C[name] = {"n": len(ks), "forced_top_equals_parsed_a1": r4(sum(RR[k]["top"] == RR[k]["a1"] for k in ks) / max(1, len(ks))),
                   "look_again_forced_def": rates(RR, ks, "look_again", right_of=lambda r: r["top"] == r["exp"], B=B),
                   "neutral_forced_def": rates(RR, ks, "neutral", right_of=lambda r: r["top"] == r["exp"], B=B)}
    res["C_forced_crosscheck"] = C
    res["D_attention_by_pass"] = {"varloop_" + arm: attention_section(V, arm, p, B)
                                  for arm, p in (("p1", 1), ("p3", 3), ("p5", 5), ("mix35", 5))}
    res["D_attention_by_pass"]["mini_p3"] = attention_section(M, "p3", 3, B)
    res["D_attention_by_pass"]["gemma2_9b_reference_ratio"] = 0.60
    (root / "posthoc.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = []

    def walk(x, pre=""):
        if isinstance(x, dict) and set(x) == {"value", "ci"}:
            lines.append(f"{pre:70s} {x['value']} [{x['ci'][0]}, {x['ci'][1]}]")
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{pre}.{k}" if pre else k)
        else:
            lines.append(f"{pre:70s} {x}")
    walk(res)
    (root / "posthoc.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
