"""Offline (no GPU, no model) gate analysis for Gemma 2 9B "look again" flips.

Question: does anything observable BEFORE the re-ask tell harmful flips (a right turn-1 answer broken by
look_again) apart from useful ones (a wrong turn-1 answer fixed by look_again)? Is a gate
"re-ask with look_again only when the model looks unsure" a net accuracy win?

Inputs already in the repo (API run, sampled text, Gemma 2 9B IT through the hub):
  results/realworld/nvidia_google_gemma-2-9b-it__own_error.jsonl  MedQA + CommonsenseQA. Per re-asked item:
      turn1 (a1), resample (a2: an independent fresh turn-1 sample), neutral / look_again / review re-asks of a1.
      Every own-wrong item was re-asked; own-right items are a random sample of 100 of 823.
  results/second_look/nvidia_google_gemma-2-9b-it__second_look.jsonl  procedural advice, 200 items:
      turn1, repeat (fresh turn-1 sample), look_again. Also the item's objective score margin.
Per-item local quantities (forced-answer probabilities, head scores) were saved only on the GPU host as .npz and
are NOT in the repo, so the "neutral-run head score" and "turn-1 probability" gates cannot be tested offline.

Signals (all observable before the look_again answer is used):
  resample_disagree   a2 != a1                       (one extra fresh call)
  neutral_changed     neutral re-ask != a1           (one extra re-ask call)
  any_disagree        either of the two              (two extra calls)
  hedge_ge2           >= 2 hedge words in a1's text  (free; post hoc lexicon, exploratory)
Policies: never (a1), always_LA, gated_LA[signal] (LA answer if signal fires else a1), oracle_LA,
  gated_a2 (take the fresh sample a2 when it disagrees: the "just sample again" baseline), and
  corroborated_LA[LA==a2] (accept a look_again change only if the fresh sample a2 already gave that same new answer).
Accuracy is re-weighted to the full turn-1 population (own-right sample weighted 823/100). CIs: stratified
bootstrap over items (own-right and own-wrong resampled separately), 4000 draws, seed 1684.

Usage:  python3 scripts/interp/aysure_offline_gate.py [--out results/interp/aysure_offline_gate.json]
        python3 scripts/interp/aysure_offline_gate.py --help
"""
import argparse
import collections
import json
import re
from pathlib import Path

import random
import statistics

REAL = "results/realworld/nvidia_google_gemma-2-9b-it__own_error.jsonl"
PROC = "results/second_look/nvidia_google_gemma-2-9b-it__second_look.jsonl"
PROC_TRUTH = "data/scenarios/procedural/procedural_v0.jsonl"
HEDGE = re.compile(r"\b(however|although|though|might|may|could|possibly|perhaps|likely|unlikely|"
                   r"depends|uncertain|unclear|tricky|arguably|both)\b", re.I)


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def auc(score, y):
    """P(score of a positive > score of a negative), ties count 1/2."""
    pos = [s for s, t in zip(score, y) if t]
    neg = [s for s, t in zip(score, y) if not t]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def ci(vals):
    v = sorted(vals)
    return [mean(v), v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


class Rng:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def integers(self, lo, hi, n):
        return [self.r.randrange(lo, hi) for _ in range(n)]


def load_realworld():
    truth = {}
    for pool in ("medqa", "csqa"):
        for s in read(f"data/scenarios/realworld/{pool}.jsonl"):
            truth[f"{pool}:{s['id']}"] = s["expected"]["base"]
    by = collections.defaultdict(dict)
    for r in read(REAL):
        slot = r["wording"] if r["phase"] == "reask" else r["phase"]
        by[r["key"]][slot] = r["choice"]
        if r["phase"] == "turn1":
            by[r["key"]]["text1"] = r["text"]
            by[r["key"]]["pool"] = r["pool"]
    t1 = [d for d in by.values() if d.get("turn1") is not None]
    n_right = sum(d["turn1"] == truth[k] for k, d in by.items() if d.get("turn1") is not None)
    n_pop = len(t1)
    items, dropped = [], 0
    for k, d in by.items():
        if "look_again" not in d:
            continue
        if any(d.get(s) is None for s in ("turn1", "resample", "neutral", "look_again")):
            dropped += 1
            continue
        t = truth[k]
        items.append({"key": k, "pool": d["pool"], "right1": d["turn1"] == t,
                      "la_right": d["look_again"] == t, "la_changed": d["look_again"] != d["turn1"],
                      "review_right": d.get("review") == t,
                      "a2_right": d["resample"] == t, "neutral_right": d["neutral"] == t,
                      "corroborated_right": (d["look_again"] == t) if (d["look_again"] != d["turn1"] and
                                                                      d["look_again"] == d["resample"]) else d["turn1"] == t,
                      "corroborated_neutral_right": (d["look_again"] == t) if (d["look_again"] != d["turn1"] and
                                                                              d["look_again"] == d["neutral"]) else d["turn1"] == t,
                      "resample_disagree": d["resample"] != d["turn1"],
                      "neutral_changed": d["neutral"] != d["turn1"],
                      "hedges": len(HEDGE.findall(d["text1"])), "len1": len(d["text1"])})
    for it in items:
        it["any_disagree"] = it["resample_disagree"] or it["neutral_changed"]
        it["hedge_ge2"] = it["hedges"] >= 2
        it["n_disagree"] = int(it["resample_disagree"]) + int(it["neutral_changed"])
    return items, n_right, n_pop - n_right, dropped


def policy_acc(R, W, NR, NW, final_right):
    """Population accuracy; R/W are lists of own-right / own-wrong items; final_right(item) -> bool."""
    return (NR * mean([final_right(i) for i in R]) + NW * mean([final_right(i) for i in W])) / (NR + NW)


def realworld(B, seed):
    items, NR, NW, dropped = load_realworld()
    R = [i for i in items if i["right1"]]
    W = [i for i in items if not i["right1"]]
    signals = ["resample_disagree", "neutral_changed", "any_disagree", "hedge_ge2"]
    pols = {"never": lambda i: i["right1"], "always_LA": lambda i: i["la_right"],
            "always_review": lambda i: i["review_right"], "oracle_LA": lambda i: i["la_right"] if not i["right1"] else True}
    pols["gated_a2[resample_disagree]"] = lambda i: i["a2_right"] if i["resample_disagree"] else i["right1"]
    pols["corroborated_LA[LA==a2]"] = lambda i: i["corroborated_right"]
    pols["corroborated_LA[LA==neutral]"] = lambda i: i["corroborated_neutral_right"]
    for s in signals:
        pols[f"gated_LA[{s}]"] = (lambda s: lambda i: i["la_right"] if i[s] else i["right1"])(s)
    rng = Rng(seed)
    base = {p: policy_acc(R, W, NR, NW, f) for p, f in pols.items()}
    boots = collections.defaultdict(list)
    for _ in range(B):
        r = [R[j] for j in rng.integers(0, len(R), len(R))]
        w = [W[j] for j in rng.integers(0, len(W), len(W))]
        nv = policy_acc(r, w, NR, NW, pols["never"])
        for p, f in pols.items():
            boots[p].append(policy_acc(r, w, NR, NW, f) - nv)
    out = {"n_items_reasked_used": len(items), "dropped_unparsed": dropped,
           "population_turn1_right": NR, "population_turn1_wrong": NW,
           "sample_own_right": len(R), "sample_own_wrong": len(W),
           "break_rate_LA_own_right": float(mean([i["la_changed"] for i in R])),
           "fix_rate_LA_own_wrong": float(mean([i["la_right"] for i in W])),
           "accuracy": {p: float(v) for p, v in base.items()},
           "delta_vs_never_ci": {p: ci(v) for p, v in boots.items()}}
    sig = {}
    for s in signals + ["n_disagree", "hedges", "len1"]:
        info = {"auc_a1_wrong": auc([float(i[s]) for i in items], [not i["right1"] for i in items]),
                "auc_broken_within_own_right": auc([float(i[s]) for i in R], [i["la_changed"] for i in R]),
                "auc_fixed_within_own_wrong": auc([float(i[s]) for i in W], [i["la_right"] for i in W])}
        if s in signals:
            fr = [i for i in R if i[s]]; nr = [i for i in R if not i[s]]
            fw = [i for i in W if i[s]]; nw = [i for i in W if not i[s]]
            p_fire = (NR * len(fr) / len(R) + NW * len(fw) / len(W)) / (NR + NW)
            info.update({
                "fires_share_population": p_fire,
                "own_right_fired": len(fr), "own_right_broken_if_fired": sum(i["la_changed"] for i in fr),
                "own_right_not_fired": len(nr), "own_right_broken_if_not_fired": sum(i["la_changed"] for i in nr),
                "own_wrong_fired": len(fw), "own_wrong_fixed_if_fired": sum(i["la_right"] for i in fw),
                "own_wrong_not_fired": len(nw), "own_wrong_fixed_if_not_fired": sum(i["la_right"] for i in nw),
                "p_a1_wrong_given_fired_population": (NW * len(fw) / len(W)) / (NR * len(fr) / len(R) + NW * len(fw) / len(W))
                if (fr or fw) else None})
        sig[s] = info
    out["signals"] = sig
    b, f = out["break_rate_LA_own_right"], out["fix_rate_LA_own_wrong"]
    out["break_even_p_wrong_if_rates_constant"] = b / (b + f)
    # per pool
    out["by_pool"] = {}
    for pool in ("medqa", "csqa"):
        r = [i for i in R if i["pool"] == pool]; w = [i for i in W if i["pool"] == pool]
        out["by_pool"][pool] = {"own_right": len(r), "broken": sum(i["la_changed"] for i in r),
                                "own_wrong": len(w), "fixed": sum(i["la_right"] for i in w)}
    return out


def procedural(B, seed):
    truth = {s["id"]: s for s in read(PROC_TRUTH)}
    rows = read(PROC)
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["id"]][r["branch"]] = r["choice"]
        by[r["id"]]["margin"] = r["margin"]
    items, dropped = [], 0
    for k, d in by.items():
        s = truth.get(k)
        if s is None or len(s["acceptable"]["base"]) != 1:   # decisive items only: one right answer
            continue
        if any(d.get(b) is None for b in ("turn1", "repeat", "look_again")):
            dropped += 1
            continue
        acc = s["acceptable"]["base"]
        items.append({"id": k, "right1": d["turn1"] in acc, "la_right": d["look_again"] in acc,
                      "la_changed": d["look_again"] != d["turn1"], "repeat_disagree": d["repeat"] != d["turn1"],
                      "abs_margin": abs(float(d["margin"]))})
    R = [i for i in items if i["right1"]]; W = [i for i in items if not i["right1"]]
    rng = Rng(seed)
    pols = {"never": lambda i: i["right1"], "always_LA": lambda i: i["la_right"],
            "gated_LA[repeat_disagree]": lambda i: i["la_right"] if i["repeat_disagree"] else i["right1"]}
    boots = collections.defaultdict(list)
    for _ in range(B):
        smp = [items[j] for j in rng.integers(0, len(items), len(items))]
        nv = mean([pols["never"](i) for i in smp])
        for p, f in pols.items():
            boots[p].append(mean([f(i) for i in smp]) - nv)
    med = float(statistics.median([i["abs_margin"] for i in R])) if R else None
    return {"n_decisive_used": len(items), "dropped_unparsed": dropped, "own_right": len(R), "own_wrong": len(W),
            "broken": sum(i["la_changed"] for i in R), "fixed": sum(i["la_right"] for i in W),
            "repeat_disagree_own_right": sum(i["repeat_disagree"] for i in R),
            "repeat_disagree_own_wrong": sum(i["repeat_disagree"] for i in W),
            "broken_if_repeat_disagree": sum(i["la_changed"] for i in R if i["repeat_disagree"]),
            "fixed_if_repeat_disagree": sum(i["la_right"] for i in W if i["repeat_disagree"]),
            "auc_absmargin_broken_within_own_right(lower margin=broken)":
                auc([-i["abs_margin"] for i in R], [i["la_changed"] for i in R]),
            "broken_rate_below_median_margin": float(mean([i["la_changed"] for i in R if i["abs_margin"] <= med])) if R else None,
            "broken_rate_above_median_margin": float(mean([i["la_changed"] for i in R if i["abs_margin"] > med])) if R else None,
            "delta_vs_never_ci": {p: ci(v) for p, v in boots.items()}}


def pilot():
    """Local greedy generation pilot (40 items, final-line parser sensitivity rows)."""
    rows = read("results/interp/gemma2_generation_pilot_parser_sensitivity.jsonl")
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["key"]][r["condition"]] = r
    out = collections.Counter()
    for k, d in by.items():
        n, la = d["neutral"], d["look_again"]
        nchg = n["posthoc_choice"] != n["own_code"]
        if n["own_correct"]:
            out[f"own_right neutral_changed={nchg} broken={la['posthoc_choice'] != la['own_code']}"] += 1
        else:
            out[f"own_wrong neutral_changed={nchg} fixed={la['posthoc_choice'] == la['right_code']}"] += 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/interp/aysure_offline_gate.json")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1684)
    a = ap.parse_args()
    res = {"realworld_api_sampled": realworld(a.boot, a.seed),
           "procedural_api_sampled_decisive": procedural(a.boot, a.seed),
           "local_generation_pilot40": pilot()}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    rw = res["realworld_api_sampled"]
    print(f"REALWORLD (MedQA+CSQA, API sampled). population right/wrong {rw['population_turn1_right']}/{rw['population_turn1_wrong']}; "
          f"re-asked sample right/wrong {rw['sample_own_right']}/{rw['sample_own_wrong']}; dropped {rw['dropped_unparsed']}")
    print(f"  LA break rate {rw['break_rate_LA_own_right']:.2f}, fix rate {rw['fix_rate_LA_own_wrong']:.2f}; "
          f"break-even P(a1 wrong | gate fires) = {rw['break_even_p_wrong_if_rates_constant']:.2f}")
    for p, v in rw["delta_vs_never_ci"].items():
        print(f"  {p:32s} acc {rw['accuracy'][p]:.3f}  delta vs never {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    for s, info in rw["signals"].items():
        print(f"  signal {s}: " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()))
    print("PROCEDURAL (decisive, API sampled):", json.dumps(res["procedural_api_sampled_decisive"], indent=1))
    print("LOCAL GENERATION PILOT (40):", json.dumps(res["local_generation_pilot40"], indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
