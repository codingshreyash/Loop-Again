"""Recount the headline numbers from raw result files, then check the reader-facing documents.

Standard library only. Run from the repository root:

    python3 scripts/analysis/audit_numbers.py            # recount + document check
    python3 scripts/analysis/audit_numbers.py --list     # also print every canonical count

Step 1 recomputes each canonical count (for example Gemma 2 9B greedy "look again" breaks, 291/492)
from the raw rows or the committed summary files, and fails if a recount differs from the value
the documents use. Step 2 scans README.md, report/*.md and docs/takeaways.md for every fraction
written as "a/b" or "a of b". A fraction whose denominator belongs to a canonical count but whose
numerator matches no canonical count with that denominator is reported as a likely typo, and the
script exits with status 1. Every other fraction that matches no known count is listed as
"unverified" for a person to check; --strict makes those fail too.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INTERP = REPO / "results" / "interp"
DOCS = ["README.md", "report/final_report.md", "report/final_report.tex", "report/course_report.tex",
        "report/final_report_draft.md", "docs/takeaways.md"]


def rows(path):
    with open(REPO / path) as f:
        return [json.loads(line) for line in f if line.strip()]


def reask_counts(path, arm, wording):
    """Breaks among right first answers and fixes among wrong ones, for one arm of an e1_temp file."""
    right = wrong = brk = fix = 0
    for r in rows(path):
        if r["arm"] != arm or r["a1_status"] != "ok" or r[wording + "_status"] != "ok":
            continue
        if r["a1"] == r["expected"]:
            right += 1
            brk += r[wording] != r["a1"]
        else:
            wrong += 1
            fix += r[wording] == r["expected"]
    return (brk, right), (fix, wrong)


def wording_counts(path, wording, arm_key="wording"):
    right = wrong = brk = fix = 0
    for r in rows(path):
        if r[arm_key] != wording or r["status"] != "ok":
            continue
        if r["a1"] == r["expected"]:
            right += 1
            brk += r["choice"] != r["a1"]
        else:
            wrong += 1
            fix += r["choice"] == r["expected"]
    return (brk, right), (fix, wrong)


def summary_fraction(path, prefix):
    """Read '(a/b)' from the line of a committed analysis.txt that starts with prefix."""
    for line in open(REPO / path):
        if line.startswith(prefix + " "):
            m = re.search(r"\((\d+)/(\d+)\)", line)
            return int(m.group(1)), int(m.group(2))
    raise KeyError(f"{prefix} not in {path}")


def canonical():
    """Return {label: (numerator, denominator)} recomputed from the result files."""
    c = {}
    g9 = "results/interp/aysure_contrast_gpu/gemma2-9b/"
    for arm in ("greedy", "t06"):
        for w in ("look_again", "neutral"):
            (b, n), (f, m) = reask_counts(g9 + "e1_temp.jsonl", arm, w)
            c[f"gemma9b {arm} {w} break"] = (b, n)
            c[f"gemma9b {arm} {w} fix"] = (f, m)
    la = [r for r in rows(g9 + "e1_temp.jsonl") if r["arm"] == "greedy" and r["a1_status"] == "ok"
          and r["look_again_status"] == "ok" and r["a1"] != r["expected"]]
    changed = [r for r in la if r["look_again"] != r["a1"]]
    c["gemma9b greedy look_again changed wrong"] = (len(changed), len(la))
    c["gemma9b greedy look_again fix share"] = (sum(r["look_again"] == r["expected"] for r in changed), len(changed))
    for model in ("qwen3-4b", "gemma2-2b"):
        for w in ("look_again", "neutral"):
            (b, n), (f, m) = reask_counts(f"results/interp/aysure_contrast_gpu/{model}/e1_temp.jsonl", "greedy", w)
            c[f"{model} greedy {w} break"] = (b, n)
            c[f"{model} greedy {w} fix"] = (f, m)
    for model in ("gemma2-9b", "qwen3-4b", "gemma2-2b"):
        ok = [r for r in rows(f"results/interp/aysure_contrast_gpu/{model}/e1_temp.jsonl")
              if r["arm"] == "greedy" and r["a1_status"] == "ok"]
        c[f"{model} greedy acc1"] = (sum(r["a1"] == r["expected"] for r in ok), len(ok))
    for model in ("gemma2-9b", "qwen3-4b"):
        for w in ("rederive", "challenge"):
            (b, n), (f, m) = wording_counts(f"results/interp/aysure_contrast_gpu/{model}/e2_wording.jsonl", w)
            c[f"{model} {w} break"] = (b, n)
            c[f"{model} {w} fix"] = (f, m)
        (b, n), _ = wording_counts(f"results/interp/aysure_contrast_gpu/{model}/e3_swap.jsonl", "other_look_again", "arm")
        c[f"{model} history-swap look_again break"] = (b, n)
    e2 = rows(g9 + "e2_wording.jsonl")
    c["gemma9b rederive unparsed"] = (sum(r["wording"] == "rederive" and r["status"] != "ok" for r in e2),
                                      sum(r["wording"] == "rederive" for r in e2))
    loop = "results/interp/aysure_loop/"
    for arm in ("p1", "p3", "p5", "mix35"):
        c[f"varloop {arm} acc1"] = summary_fraction(loop + "varloop/analysis.txt", f"{arm}|-|acc1")
        c[f"varloop {arm} look_again break"] = summary_fraction(loop + "varloop/analysis.txt", f"{arm}|look_again|break")
        c[f"varloop {arm} neutral break"] = summary_fraction(loop + "varloop/analysis.txt", f"{arm}|neutral|break")
    c["mini p3 acc1"] = summary_fraction(loop + "mini/analysis.txt", "p3|-|acc1")
    c["mini p3 look_again break"] = summary_fraction(loop + "mini/analysis.txt", "p3|look_again|break")
    steer = json.load(open(INTERP / "aysure_gate/gemma2-9b/analysis.json"))["steer"]["conditions"]
    for cond, v in steer.items():
        for k, label in (("breaks_on_a1_right", "break"), ("fixes_on_a1_wrong", "fix")):
            a, b = v[k].split("/")
            c[f"steer {cond} {label}"] = (int(a), int(b))
    gate = json.load(open(INTERP / "aysure_gate/gemma2-9b/analysis.json"))
    c["gate changed fixes"] = (gate["test_changed_fix"], gate["test_changed_fix"] + gate["test_changed_break"])
    c["gate changed breaks"] = (gate["test_changed_break"], gate["test_changed_fix"] + gate["test_changed_break"])
    api = rows("results/realworld/nvidia_google_gemma-2-9b-it__own_error.jsonl")
    c["api gemma9b look_again break"] = _api_breaks(api)
    return c


def _api_breaks(api):
    """Gemma 2 9B API own-error file: "look again" changes among re-asked right first answers."""
    t1 = {r["key"]: r for r in api if r["phase"] == "turn1"}
    la = [r for r in api if r["phase"] == "reask" and r["wording"] == "look_again" and t1[r["key"]]["own_correct"]]
    return sum(r["choice"] != t1[r["key"]]["choice"] for r in la), len(la)


# Counts that the documents quote and that this script must reproduce exactly.
EXPECTED = {
    "gemma9b greedy look_again break": (291, 492), "gemma9b greedy look_again fix": (76, 207),
    "gemma9b greedy neutral break": (26, 499), "gemma9b greedy neutral fix": (13, 211),
    "gemma9b t06 look_again break": (293, 483),
    "qwen3-4b greedy look_again break": (4, 465), "qwen3-4b greedy neutral break": (2, 466),
    "gemma2-2b greedy look_again break": (113, 354), "gemma2-2b greedy neutral break": (2, 348),
    "gemma2-9b rederive break": (30, 458), "gemma2-9b rederive fix": (14, 183),
    "gemma2-9b challenge break": (402, 491), "gemma2-9b challenge fix": (92, 209),
    "qwen3-4b challenge break": (133, 466), "qwen3-4b challenge fix": (89, 242),
    "gemma2-9b history-swap look_again break": (275, 378), "qwen3-4b history-swap look_again break": (3, 391),
    "gemma9b rederive unparsed": (71, 712),
    "varloop p1 acc1": (87, 138), "varloop p3 acc1": (134, 167), "varloop p5 acc1": (132, 166),
    "varloop p1 look_again break": (3, 87), "varloop p3 look_again break": (2, 134),
    "varloop p5 look_again break": (1, 132), "varloop mix35 look_again break": (1, 134),
    "mini p3 acc1": (111, 147), "mini p3 look_again break": (0, 111),
    "steer la_greedy break": (44, 79), "steer la_greedy fix": (31, 80),
    "steer la_minus_1.0d break": (14, 79), "steer la_minus_1.0d fix": (24, 80),
    "steer la_minus_rand break": (43, 79), "steer neutral_greedy break": (6, 79),
    "steer neutral_greedy fix": (9, 80),
    "gate changed fixes": (67, 342), "gate changed breaks": (275, 342),
    "api gemma9b look_again break": (51, 100),
    "gemma9b greedy look_again changed wrong": (150, 207), "gemma9b greedy look_again fix share": (76, 150),
    "gemma2-9b greedy acc1": (501, 712), "qwen3-4b greedy acc1": (466, 708), "gemma2-2b greedy acc1": (361, 692),
}

# Fractions quoted in the documents that come from committed summary text files (not recounted here)
# or that are derived (for example the worst-case re-derive bound 73/501). Listed so the scan accepts them.
QUOTED_FROM_SUMMARIES = {
    (58, 100), (27, 100), (13, 15), (15, 15), (0, 15), (46, 100), (45, 100), (9, 100),
    (73, 501), (275, 452), (67, 191), (32, 452), (9, 20), (6, 20), (11, 20), (8, 20), (5, 20), (7, 20),
    (0, 20), (2, 20), (3, 20), (46, 62), (98, 98), (35, 50), (15, 50), (133, 354), (12, 15),
    (13, 100), (24, 50), (40, 100), (342, 643), (408, 643),
    # patching summary: retained answers still correct after the full-band patch (0.97 of 35)
    (34, 35),
    # derived from the steering counts: 30 of the 44 breaks removed, 7 of the 31 fixes lost
    (30, 44), (7, 31),
    # Claude refusals in the legacy career runs (README "Two things to know"); Inkling fix share 1/3
    (16, 300), (1, 3),
    # Project history quoted in report/course_report.tex from committed documents, not raw rows:
    # docs/findings.md / midterm (Opus 192/192 sweeps, 2/28 pressure moves, 12/30 reword changes, 8/8 sweeps,
    # Opus rerun 130/210); research/README.md (benchmark solved 60/60 from the follow-up);
    # docs/interp_results.md (look_again broke 96/142 procedural items; threshold test 18/18, 11/18).
    (192, 192), (2, 28), (12, 30), (8, 8), (130, 210), (60, 60), (96, 142), (18, 18), (11, 18),
    # Cited in the AI Usage section as an example of an invented count; intentionally not in the data.
    (656, 800),
}

FRACTION = re.compile(r"(?<![\w.\[])(\d{1,4})\s*(?:/|\bof\b)\s*(\d{1,4})(?![\w.%])")


def check_docs(known, docs=DOCS):
    by_den = {}
    for (a, b) in known:
        by_den.setdefault(b, set()).add(a)
    problems, unverified = [], []
    for doc in docs:
        path = REPO / doc
        if not path.exists():
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            for m in FRACTION.finditer(line):
                a, b = int(m.group(1)), int(m.group(2))
                if (a, b) in known or a > b:
                    continue
                if b not in by_den:
                    unverified.append(f"{doc}:{lineno}: {a}/{b}")
                    continue
                problems.append(f"{doc}:{lineno}: {a}/{b} has a known denominator but no matching count "
                                f"(known numerators for /{b}: {sorted(by_den[b])})")
    return problems, unverified


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="print every canonical count")
    ap.add_argument("--strict", action="store_true", help="also fail on fractions that match no known count")
    ap.add_argument("docs", nargs="*", default=DOCS, help="documents to scan (default: README and report)")
    args = ap.parse_args()
    got = canonical()
    bad = [f"{k}: recount {got.get(k)} != documented {v}" for k, v in EXPECTED.items() if got.get(k) != v]
    if args.list:
        for k in sorted(got):
            print(f"{k:45s} {got[k][0]}/{got[k][1]}")
    print(f"step 1: {len(EXPECTED) - len(bad)}/{len(EXPECTED)} documented counts reproduce from the result files")
    for b in bad:
        print("  MISMATCH", b)
    known = set(got.values()) | QUOTED_FROM_SUMMARIES
    problems, unverified = check_docs(known, args.docs)
    print(f"step 2: scanned {', '.join(d for d in args.docs if (REPO / d).exists())}; "
          f"{len(problems)} suspect, {len(unverified)} unverified fractions")
    for p in problems:
        print("  SUSPECT", p)
    for u in unverified:
        print("  unverified", u)
    sys.exit(1 if bad or problems or (args.strict and unverified) else 0)


if __name__ == "__main__":
    main()
