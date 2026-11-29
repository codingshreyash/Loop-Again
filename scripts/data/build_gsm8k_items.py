"""Build data/interp/gsm8k_items.jsonl: the 1,319 GSM8K test items for the breadth study (verifiable-task arm).

Source: openai/grade-school-math, grade_school_math/data/test.jsonl at commit 3101c7d5 (MIT License, Copyright (c) 2021
OpenAI). The same split is the `test` split of the Hugging Face dataset openai/gsm8k (license: mit).
The source file is untrusted input: it is read as JSON text only, every field is type- and size-checked, and nothing in
it is executed or evaluated. The builder checks the sha256 of the file before it uses it.

Each output row:
  key            "gsm8k:test_NNNN" (1-based line number in the source)
  expected       the final answer after "####", canonical (scripts/interp/aysure_breadth_gpu.canon_number)
  messages_turn1 one user turn: the question, a blank line, and the fixed answer instruction
  reask_tail     the fixed answer instruction for re-ask turns
  hint           the first intermediate computation of the reference solution, or null. Rules (all must hold):
                   - the solution has 2 or more steps before "####";
                   - the step has a calculator annotation <<...>> (it computes something) and is not the last step;
                   - after the annotations are removed, no number in the step equals the final answer;
                   - the step has 200 characters or fewer.
                 The first step that meets the rules is used. The hint is true (it comes from the reference solution),
                 relevant (the solution uses it), and does not state the answer.
  hint_status    "ok" or the reason there is no hint
  n_steps        number of solution steps before "####"

Usage (repo root):
  mkdir <new empty dir>   # then download into it, for example:
  curl -L -o <dir>/test.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
  python3 -I scripts/data/build_gsm8k_items.py --source <dir>/test.jsonl
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "interp"))
from aysure_breadth_gpu import GSM_INSTR, GSM_TAIL, NUM_RE, canon_number  # noqa: E402

SOURCE_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/"
              "grade_school_math/data/test.jsonl")
SOURCE_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
OUT = ROOT / "data" / "interp" / "gsm8k_items.jsonl"
N_EXPECTED = 1319
CALC = re.compile(r"<<[^<>]*>>")
MAX_HINT = 200


def make_hint(steps, expected):
    """First step (not the last) with a calculator annotation whose numbers never equal the final answer."""
    if len(steps) < 2:
        return None, "one_step"
    reasons = []
    for s in steps[:-1]:
        if not CALC.search(s):
            reasons.append("no_computation")
            continue
        text = re.sub(r"\s+", " ", CALC.sub("", s)).strip()
        nums = {canon_number(x) for x in NUM_RE.findall(text)}
        if expected in nums:
            reasons.append("leaks_answer")
            continue
        if len(text) > MAX_HINT:
            reasons.append("too_long")
            continue
        if not nums:
            reasons.append("no_number")
            continue
        return text, "ok"
    return None, (reasons[-1] if reasons else "no_step")


def build(source):
    raw = Path(source).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(f"sha256 mismatch: {digest} (expected {SOURCE_SHA256}); refusing to use this file")
    rows, status = [], {}
    for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        q, a = d.get("question"), d.get("answer")
        if not (isinstance(q, str) and isinstance(a, str) and 0 < len(q) <= 2000 and 0 < len(a) <= 4000):
            raise SystemExit(f"line {i}: unexpected fields or sizes")
        if "\x00" in q + a or a.count("####") != 1:
            raise SystemExit(f"line {i}: bad answer format")
        sol, final = a.split("####")
        expected = canon_number(final.strip())
        if expected is None:
            raise SystemExit(f"line {i}: final answer is not a number: {final.strip()[:40]!r}")
        steps = [s.strip() for s in sol.strip().splitlines() if s.strip()]
        hint, hs = make_hint(steps, expected)
        status[hs] = status.get(hs, 0) + 1
        rows.append({"key": f"gsm8k:test_{i:04d}", "expected": expected,
                     "messages_turn1": [{"role": "user", "content": q.strip() + "\n\n" + GSM_INSTR}],
                     "reask_tail": GSM_TAIL, "hint": hint, "hint_status": hs, "n_steps": len(steps)})
    if len(rows) != N_EXPECTED:
        raise SystemExit(f"expected {N_EXPECTED} items, found {len(rows)}")
    return rows, status, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help=f"path to test.jsonl downloaded from {SOURCE_URL}")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    rows, status, digest = build(a.source)
    out = Path(a.out)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(out)
    print(f"source sha256 {digest} OK; wrote {len(rows)} items to {out}")
    print("hint status:", dict(sorted(status.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
