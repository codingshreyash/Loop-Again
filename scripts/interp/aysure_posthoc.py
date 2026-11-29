"""Post hoc analysis of the aysure GPU gate run (2026-11-29). No GPU, no torch, no model weights.

Every number marked "post hoc" in the docs/interp_results.md section "GPU gate run results (2026-11-29)" comes from
this script. These analyses were chosen AFTER the run data were seen. They are not pre-registered.

Reads only results/interp/aysure_gate/{gemma2-9b,qwen3-4b}/ (turn1, feat1, reask, feat2, fit JSONL; fit_info.json;
steer.jsonl). Joins rows with build_records() from aysure_gate_gpu.py (stdlib part only), so items and TEST split are
the same as in analysis.json.
Writes results/interp/aysure_posthoc.json and results/interp/aysure_posthoc.txt.
Bootstrap: 2,000 resamples over TEST items, fixed seed 1684 for each quantity, so reruns give identical output.

Usage: python3 scripts/interp/aysure_posthoc.py [--root results/interp/aysure_gate] [--out results/interp/aysure_posthoc]
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aysure_gate_gpu as g  # noqa: E402  (stdlib helpers only; torch is imported only inside run())

B, SEED = 2000, 1684
MODELS = ("gemma2-9b", "qwen3-4b")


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
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/interp/aysure_gate")
    ap.add_argument("--out", default="results/interp/aysure_posthoc", help="writes OUT.json and OUT.txt")
    a = ap.parse_args()
    res = {m: analyze_model(Path(a.root) / m) for m in MODELS if (Path(a.root) / m / "turn1.jsonl").exists()}
    if not res:
        raise SystemExit(f"no model results under {a.root}")
    Path(a.out + ".json").write_text(json.dumps(res, indent=2) + "\n")
    txt = fmt(res)
    Path(a.out + ".txt").write_text(txt)
    print(txt, end="")
    print("saved", a.out + ".json", a.out + ".txt")


if __name__ == "__main__":
    main()
