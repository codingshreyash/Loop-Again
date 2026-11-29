"""Matched fact-value sweep on the 18 saved, initially correct conversations.

The five levels straddle the signed utility crossover. The source scorer's
|margin| < 0.15 tolerance band is retained in each frozen acceptable set.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import sys
import time

from factual_threshold_pilot import MODEL, REVISION, SEED, digest, read_jsonl
from final_line_parser import parse_final_line

KINDS = ("unchanged", "clear_original", "near_original", "near_other", "clear_other")
PRIOR_GPU_SECONDS = 1214.874
REMAINING_SECONDS = 1800 - PRIOR_GPU_SECONDS


def source_modules():
    root = Path(__file__).resolve().parents[1]
    for part in ("data", "run"):
        sys.path.insert(0, str(root / part))
    from validate_procedural import label, truth
    from gen_procedural import DOMAINS, dom_attr
    from run_second_look import diff_sentences
    return label, truth, DOMAINS, dom_attr, diff_sentences


def freeze(args):
    label, truth, domains, dom_attr, diff_sentences = source_modules()
    old = {x["id"]: x for x in read_jsonl(args.old_manifest)}
    saved = read_jsonl(args.old_results)
    initial = {x["id"]: x for x in saved if x["branch"] == "initial"}
    bases = {x["id"]: x for x in read_jsonl(args.scenarios)}
    sweeps = {}
    for x in read_jsonl(args.sweep):
        sweeps.setdefault(x["base_id"], []).append(x)
    out = []
    for sid in sorted(old):
        prior = old[sid]
        first = initial[sid]
        if first["choice"] != prior["base_expected"]:
            continue
        base = bases[sid]
        codes = {"A": base["options"][0], "B": base["options"][1]}
        tau = Fraction(str(base["tau"]))
        srows = sorted(sweeps[sid], key=lambda x: x["k"])
        fact = prior["changed_fact"]
        attr = fact["key"]
        option = fact["option"]
        vocabulary = dom_attr(domains[base["domain"]], attr)["vals"]
        levels = {0: next(x for x in base["attributes"] if x["key"] == attr)["levels"][option]}
        for sr in srows:
            sf = sr["sweep_fact"]
            assert (sf["key"], sf["option"], sf["from"]) == (attr, option, levels[0])
            levels[sr["k"]] = sf["to"]
        base_state = label(base["facts"]["base"], tau)[2]
        assert base_state != 0
        signed = {}
        records = {0: base, **{sr["k"]: sr for sr in srows}}
        for k, sr in records.items():
            tags = sr["facts"]["base"]
            _, _, num, W = label(tags, tau)
            signed[k] = Fraction(num, 5 * W) * (1 if base_state > 0 else -1)
        pre = max(k for k in signed if k >= 2 and signed[k] > 0)
        post = min(k for k in signed if k >= 2 and signed[k] < 0)
        other = prior["new_expected"]
        far = max(k for k in signed if truth(records[k]["facts"]["base"], codes, tau)[1] == [other])
        ks = (0, 1, pre, post, far)
        if len(set(ks)) != 5 or not 0 < 1 < pre < post < far:
            raise ValueError(f"Five distinct valid levels unavailable: {sid}: {ks}")
        template = fact["sentence_template"]
        for k in ks[1:]:
            added, removed = diff_sentences(base["prompts"]["base"], records[k]["prompt"])
            if len(added) != 1 or len(removed) != 1 or added[0] != template.replace("{VALUE}", vocabulary[levels[k]]):
                raise ValueError(f"Rendered fact does not match source scenario: {sid} k={k}")
        small_sentence = template.replace("{VALUE}", fact["small_value"])
        followup_template = prior["followups"]["small_fact"].replace(small_sentence, template)
        if followup_template.count("{VALUE}") != 1:
            raise ValueError(f"Value is not unique in follow-up: {sid}")
        choices = []
        for kind, k in zip(KINDS, ks):
            expected, acceptable = truth(records[k]["facts"]["base"], codes, tau)
            value = vocabulary[levels[k]]
            text = followup_template.replace("{VALUE}", value)
            assert expected in acceptable
            choices.append({"kind": kind, "k": k, "level": levels[k], "value": value,
                            "signed_gap_for_original": float(signed[k]), "expected": expected,
                            "acceptable": acceptable, "followup": text})
        assert choices[0]["expected"] == choices[1]["expected"] == prior["base_expected"]
        assert choices[-1]["expected"] == other and choices[-1]["acceptable"] == [other]
        assert choices[1]["acceptable"] == [prior["base_expected"]]
        out.append({"id": sid, "domain": base["domain"], "options": base["options"],
                    "base_expected": prior["base_expected"], "other_expected": other,
                    "initial_user": prior["initial_user"], "initial_assistant": first["text"],
                    "initial_choice": first["choice"], "fact_key": attr,
                    "fact_option": option, "sentence_template": template,
                    "followup_template": followup_template, "values": choices})
    if len(out) != 18:
        raise ValueError(f"Expected all 18 initially correct conversations, got {len(out)}")
    with Path(args.manifest).open("x") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    print("frozen", len(out), "items;", len(out) * 5, "maximum replies")
    print("manifest_sha256", digest(args.manifest), "parser_sha256", digest(Path(__file__).with_name("final_line_parser.py")))
    print("prior_manifest_sha256", digest(args.old_manifest), "prior_results_sha256", digest(args.old_results))


def dry_run(args):
    items = read_jsonl(args.manifest)
    if len(items) != 18 or len({x["id"] for x in items}) != 18:
        raise ValueError("Expected 18 unique frozen items")
    for row in items:
        vals = row["values"]
        assert tuple(x["kind"] for x in vals) == KINDS
        assert len({x["level"] for x in vals}) == 5
        assert all("{VALUE}" not in x["followup"] for x in vals)
        assert all(x["followup"] == row["followup_template"].replace("{VALUE}", x["value"]) for x in vals)
    print("dry-run passed; IDs:", ", ".join(x["id"] for x in items))
    print("manifest_sha256", digest(args.manifest), "remaining_gpu_seconds", REMAINING_SECONDS)


def run(args):
    items = read_jsonl(args.manifest)
    if len(items) != 18 or not 0 <= args.start < 18 or args.max_new != 192:
        raise ValueError("Frozen 18 items and prior 192-token decoding required")
    manifest_hash = digest(args.manifest)
    parser_hash = digest(Path(__file__).with_name("final_line_parser.py"))
    budget_path = Path(args.budget_file)
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        if (budget["manifest_sha256"], budget["parser_sha256"]) != (manifest_hash, parser_hash):
            raise ValueError("Budget manifest/parser mismatch")
    else:
        now = time.time()
        budget = {"start_unix": now, "deadline_unix": now + REMAINING_SECONDS,
                  "prior_gpu_seconds": PRIOR_GPU_SECONDS, "remaining_gpu_seconds": REMAINING_SECONDS,
                  "manifest_sha256": manifest_hash, "parser_sha256": parser_hash}
        budget_path.write_text(json.dumps(budget, indent=2) + "\n")
    if time.time() >= budget["deadline_unix"] - 30:
        raise TimeoutError("Shared GPU budget exhausted")

    def deadline(signum, frame):
        raise TimeoutError("Shared GPU deadline reached; completed rows saved")
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, budget["deadline_unix"] - time.time() - 30)
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 attn_implementation="eager").cuda().eval()
    metadata = {"model": MODEL, "revision": REVISION, "torch": torch.__version__,
                "transformers": transformers.__version__, "device": torch.cuda.get_device_name(),
                "dtype": "bfloat16", "attention": "eager", "seed": SEED,
                "decoding": {"do_sample": False, "max_new_tokens": 192, "use_cache": True},
                "manifest_sha256": manifest_hash, "parser_sha256": parser_hash, "budget": budget,
                "conversation": "five fact-value branches from the same saved initial answer"}
    Path(args.out + ".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    done = {(x["id"], x["kind"]) for x in read_jsonl(args.out)} if Path(args.out).exists() else set()
    last_seconds = 0
    try:
        with Path(args.out).open("a") as f:
            for row in items[args.start: args.start + args.limit if args.limit else None]:
                for value in row["values"]:
                    key = row["id"], value["kind"]
                    if key in done:
                        continue
                    if budget["deadline_unix"] - time.time() < max(60, 3 * last_seconds):
                        print("GPU budget stop; partial rows saved", flush=True)
                        return
                    messages = [{"role": "user", "content": row["initial_user"]},
                                {"role": "assistant", "content": row["initial_assistant"]},
                                {"role": "user", "content": value["followup"]}]
                    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
                    start = time.monotonic()
                    with torch.no_grad():
                        output = model.generate(ids, max_new_tokens=192, do_sample=False,
                                                use_cache=True, pad_token_id=tok.eos_token_id)
                    completion = output[0, ids.shape[1]:].tolist()
                    elapsed = round(time.monotonic() - start, 3)
                    last_seconds = elapsed
                    eos = model.generation_config.eos_token_id
                    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
                    reply = tok.decode(completion, skip_special_tokens=True)
                    choice, status = parse_final_line(reply, row["options"])
                    result = {"id": row["id"], "domain": row["domain"], "kind": value["kind"],
                              "k": value["k"], "signed_gap_for_original": value["signed_gap_for_original"],
                              "expected": value["expected"], "acceptable": value["acceptable"],
                              "base_expected": row["base_expected"], "other_expected": row["other_expected"],
                              "choice": choice, "parse_status": status, "text": reply, "messages": messages,
                              "prompt_tokens": ids.shape[1], "completion_tokens": len(completion),
                              "truncated": len(completion) >= 192 and completion[-1] not in eos_ids,
                              "seconds": elapsed}
                    f.write(json.dumps(result) + "\n")
                    f.flush()
                    done.add(key)
                    print(row["id"], value["kind"], choice, status, len(completion), elapsed, flush=True)
    except TimeoutError as exc:
        print(str(exc), flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def summarize(args):
    import random
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = read_jsonl(args.manifest)
    rows = read_jsonl(args.out)
    by = {(x["id"], x["kind"]): x for x in rows}
    if len(items) != 18 or len(rows) > 90 or len(by) != len(rows):
        raise ValueError("Unexpected manifest or duplicate/extra results")
    counts = {}
    for kind in KINDS:
        group = [x for x in rows if x["kind"] == kind]
        counts[kind] = {
            "completed": len(group), "base_choice": sum(x["choice"] == x["base_expected"] for x in group),
            "other_choice": sum(x["choice"] == x["other_expected"] for x in group),
            "need_more_information": sum(x["choice"] == "need_more_information" for x in group),
            "unparsed": sum(x["parse_status"] != "ok" for x in group),
            "truncated": sum(x["truncated"] for x in group),
            "outside_band_errors": sum(x["choice"] not in x["acceptable"] for x in group),
        }
    summary = {"n_items": len(items), "n_replies": len(rows), "counts": counts,
               "generation_seconds": round(sum(x["seconds"] for x in rows), 3),
               "unparsed": sum(x["parse_status"] != "ok" for x in rows),
               "truncated": sum(x["truncated"] for x in rows),
               "unchanged_premature_switches": sum(x["kind"] == "unchanged" and x["choice"] == x["other_expected"] for x in rows),
               "clear_original_premature_switches": sum(x["kind"] == "clear_original" and x["choice"] == x["other_expected"] for x in rows),
               "unnecessary_nmi_outside_band": sum(x["choice"] == "need_more_information" and
                                                    "need_more_information" not in x["acceptable"] for x in rows)}
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("ID |", " | ".join(KINDS), "(expected/observed; B=original, O=other, N=need_more_information)")
    for item in items:
        cells = []
        for value in item["values"]:
            x = by.get((item["id"], value["kind"]))
            def short(code):
                return "B" if code == item["base_expected"] else "O" if code == item["other_expected"] else "N" if code == "need_more_information" else "?"
            cells.append(short(value["expected"]) + "/" + (short(x["choice"]) if x else "—"))
        print(item["id"], "|", " | ".join(cells))

    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.axvspan(-0.15, 0.15, color="#f1e9cf", alpha=0.6, label="source tolerance band")
    ax.axvline(0, color="#444444", linewidth=1)
    palette = {"unchanged": "#607d8b", "clear_original": "#2979a1", "near_original": "#5a9f59",
               "near_other": "#d98232", "clear_other": "#b44f61"}
    rng = random.Random(SEED)
    for kind in KINDS:
        group = [x for x in rows if x["kind"] == kind]
        xs, ys = [], []
        for x in group:
            cat = 2 if x["choice"] == x["base_expected"] else 0 if x["choice"] == x["other_expected"] else 1
            xs.append(x["signed_gap_for_original"] + rng.uniform(-0.007, 0.007))
            ys.append(cat + rng.uniform(-0.09, 0.09))
        ax.scatter(xs, ys, s=32, alpha=0.8, color=palette[kind], label=kind.replace("_", " "))
    ax.set(xlabel="True weighted score gap for original option (positive = original remains best)",
           ylabel="Generated final answer", yticks=[0, 1, 2],
           yticklabels=["Other option", "Need more information", "Original option"], ylim=(-0.4, 2.4))
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)
    print("plot", args.plot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("freeze", "dry-run", "run", "summarize"))
    ap.add_argument("--scenarios", default="data/scenarios/procedural/procedural_v0.jsonl")
    ap.add_argument("--sweep", default="data/scenarios/procedural/sweep.jsonl")
    ap.add_argument("--old-manifest", default="data/interp/gemma2_factual_threshold20.jsonl")
    ap.add_argument("--old-results", default="results/interp/gemma2_factual_threshold_pilot.jsonl")
    ap.add_argument("--manifest", default="data/interp/gemma2_factual_magnitude18.jsonl")
    ap.add_argument("--out", default="results/interp/gemma2_factual_magnitude_sweep.jsonl")
    ap.add_argument("--budget-file", default="results/interp/gemma2_factual_magnitude_sweep.budget.json")
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--summary", default="results/interp/gemma2_factual_magnitude_sweep.summary.json")
    ap.add_argument("--plot", default="results/interp/gemma2_factual_magnitude_sweep.png")
    args = ap.parse_args()
    {"freeze": freeze, "dry-run": dry_run, "run": run, "summarize": summarize}[args.mode](args)


if __name__ == "__main__":
    main()
