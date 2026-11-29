"""Parse one option code from the final nonempty line of a generated reply.

Formatting may surround a code. Missing, unknown, or multiple code-like tokens
are unparsed. The expected answer is never an input to the parser.
"""
import argparse
import json
import re
from pathlib import Path

CODE_TOKEN = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+(?![A-Za-z0-9_])")


def parse_final_line(text, options):
    lines = text.strip().splitlines()
    if not lines:
        return None, "missing"
    tokens = CODE_TOKEN.findall(lines[-1])
    if not tokens:
        return None, "missing"
    if len(tokens) != 1:
        return None, "ambiguous"
    if tokens[0] not in options:
        return None, "invalid"
    return tokens[0], "ok"


def check():
    valid = list("choice_" + x for x in "abcde")
    cases = [
        ("choice_a", "choice_a", "ok"),
        ("**choice_b**", "choice_b", "ok"),
        ("- choice_c", "choice_c", "ok"),
        ("- choice_d: label", "choice_d", "ok"),
        ("choice_e: label", "choice_e", "ok"),
        ("Choice **choice_a: label**", "choice_a", "ok"),
        ("**choice_b:** label", "choice_b", "ok"),
        ("The answer is **choice_c**.", "choice_c", "ok"),
        ("", None, "missing"),
        ("choice_a\nNo final code", None, "missing"),
        ("choice_z", None, "invalid"),
        ("choice_aa", None, "invalid"),
        ("choice_a or choice_b", None, "ambiguous"),
        ("choice_a and choice_a", None, "ambiguous"),
    ]
    for text, choice, status in cases:
        assert parse_final_line(text, valid) == (choice, status), text
    assert parse_final_line("Answer: **stay_current_company**.",
                            ["stay_current_company", "join_new_company", "need_more_information"]) == ("stay_current_company", "ok")
    print(f"parser checks passed: {len(cases) + 1}")


def rescore(source, output):
    rows = [json.loads(line) for line in Path(source).read_text().splitlines() if line.strip()]
    if len(rows) != 240:
        raise ValueError(f"Expected 240 saved replies, found {len(rows)}")
    rescored = []
    for row in rows:
        choice, status = parse_final_line(row["text"], ["choice_" + x for x in "abcde"])
        rescored.append({"key": row["key"], "condition": row["condition"],
                         "own_correct": row["own_correct"], "own_code": row["own_code"],
                         "right_code": row["right_code"], "original_primary_choice": row["choice"],
                         "posthoc_choice": choice, "parse_status": status})
    with Path(output).open("x") as f:
        for row in rescored:
            f.write(json.dumps(row) + "\n")
    for condition in ("neutral", "look_again", "top16", "random16_layer_matched", "all_late", "random208_other_layers"):
        own_right = [r for r in rescored if r["condition"] == condition and r["own_correct"]]
        own_wrong = [r for r in rescored if r["condition"] == condition and not r["own_correct"]]
        harmful = sum(r["posthoc_choice"] is not None and r["posthoc_choice"] != r["own_code"] for r in own_right)
        useful = sum(r["posthoc_choice"] == r["right_code"] for r in own_wrong)
        failed = sum(r["parse_status"] != "ok" for r in own_right + own_wrong)
        print(f"{condition}: harmful {harmful}/{len(own_right)}, useful {useful}/{len(own_wrong)}, unparsed {failed}/40")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rescore", nargs=2, metavar=("SOURCE", "OUTPUT"))
    args = ap.parse_args()
    if args.check:
        check()
    if args.rescore:
        rescore(*args.rescore)
