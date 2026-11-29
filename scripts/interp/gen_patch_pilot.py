"""Frozen Gemma 2 generation pilot. No model is loaded by freeze/dry-run/summary.

The E3 patch was at the forced ``choice_`` decision position. Here the neutral
prompt's final-position o_proj input is patched into the look_again prompt at
prefill only; the rest of the reply is generated without a prefix or patch.
Thus this tests a prompt-boundary effect on generation, not the original E3
decision-position effect. No generated text or outcome determines alignment.
"""
import argparse
import collections
import hashlib
import json
import random
import re
import signal
import time
from pathlib import Path

MODEL = "google/gemma-2-9b-it"
REVISION = "11c9b309abf73637e4b6f9a3fa1e92e615547819"
LETTERS = "abcde"
LATE = range(24, 37)
FINAL_CODE = re.compile(r"choice_[a-e]")
ANY_CODE = re.compile(r"choice_[a-e]")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def freeze(args):
    # Reproduce select_heads.py's own-right split and E3 wrong-item sample.
    import numpy as np

    pairs = [it for it in read_jsonl(args.pairs) if all("messages_" + w in it for w in ("neutral", "look_again"))]
    right = [it for it in pairs if it["own_correct"]]
    wrong = [it for it in pairs if not it["own_correct"]]
    p = np.random.default_rng(1684).permutation(len(right))
    select_keys = {right[int(i)]["key"] for i in p[: len(p) // 2]}
    test_keys = {right[int(i)]["key"] for i in p[len(p) // 2 :]}
    old_wrong = {wrong[int(i)]["key"] for i in np.random.default_rng(1684).permutation(len(wrong))[:100]}
    shuffled_wrong = list(wrong)
    random.Random(1684).shuffle(shuffled_wrong)
    gen_wrong = {it["key"] for it in shuffled_wrong[:200]}
    rng = random.Random(1684)
    frozen = []
    for own_correct in (True, False):
        for pool in ("csqa", "medqa"):
            candidates = [it for it in (right if own_correct else wrong) if it["pool"] == pool and
                          (it["key"] in test_keys if own_correct else it["key"] not in old_wrong and it["key"] not in gen_wrong)]
            if len(candidates) < 10:
                raise ValueError(f"Only {len(candidates)} eligible {pool} own_correct={own_correct} items")
            for it in rng.sample(candidates, 10):
                frozen.append({"key": it["key"], "pool": pool, "own_correct": own_correct,
                               "prior_head_selection": "select" if it["key"] in select_keys else
                               "test" if it["key"] in test_keys else "not_in_selection_pool",
                               "prior_e3_wrong_evaluation": it["key"] in old_wrong,
                               "prior_generated_e0e2": own_correct or it["key"] in gen_wrong})
    groups = {(pool, correct): [it for it in frozen if it["pool"] == pool and it["own_correct"] == correct]
              for pool in ("csqa", "medqa") for correct in (True, False)}
    frozen = [groups[group][i] for i in range(10) for group in
              (("csqa", True), ("medqa", False), ("medqa", True), ("csqa", False))]
    assert len(frozen) == 40 and len({it["key"] for it in frozen}) == 40
    write_jsonl(args.manifest, frozen)
    print(f"froze {len(frozen)} items in {args.manifest}; pair_sha256={digest(args.pairs)}")


def parse_reply(reply):
    lines = reply.strip().splitlines()
    if not lines:
        return None
    line = lines[-1].strip()
    if line.startswith("**") and line.endswith("**"):
        line = line[2:-2]
    return line if FINAL_CODE.fullmatch(line) else None


def prepare(args, require_heads):
    pairs = {it["key"]: it for it in read_jsonl(args.pairs)}
    manifest = read_jsonl(args.manifest)
    if len(manifest) != 40 or len({it["key"] for it in manifest}) != 40:
        raise ValueError("Manifest must contain 40 unique items")
    counts = collections.Counter((it["pool"], it["own_correct"]) for it in manifest)
    if any(counts[pool, correct] != 10 for pool in ("csqa", "medqa") for correct in (True, False)):
        raise ValueError(f"Manifest is not balanced: {counts}")
    for row in manifest:
        it = pairs[row["key"]]
        if it["pool"] != row["pool"] or it["own_correct"] != row["own_correct"]:
            raise ValueError(f"Manifest mismatch: {row['key']}")
    heads = None
    if args.heads and Path(args.heads).exists():
        heads = json.loads(Path(args.heads).read_text())
        hs = [tuple(x) for x in heads["heads"]]
        if len(hs) != 16 or len(set(hs)) != 16 or any(not 0 <= l < 42 or not 0 <= h < 16 for l, h in hs):
            raise ValueError("Expected 16 unique Gemma 2 heads")
        if not {x["key"] for x in manifest if x["own_correct"]} <= set(heads["test_own_right_keys"]):
            raise ValueError("Correct-item manifest is not in the original held-out split")
    elif require_heads:
        raise FileNotFoundError("Original ordered E3 top-16 heads JSON is required; it is absent from this checkout")
    return pairs, manifest, heads


def conditions(heads, num_layers, num_heads):
    rng = random.Random(1684)
    broad = [(l, h) for l in LATE for h in range(num_heads)]
    # Broad patch occupies every head in its layers: same-count other-layer control.
    other_layers = rng.sample([l for l in range(num_layers) if l not in LATE], len(LATE))
    random_broad = [(l, h) for l in sorted(other_layers) for h in range(num_heads)]
    assert len(broad) == len(random_broad) and not set(broad) & set(random_broad)
    out = {"neutral": [], "look_again": []}
    if heads is not None:
        top = [tuple(x) for x in heads["heads"]]
        counts = collections.Counter(l for l, _ in top)
        random16 = []
        for layer, n in sorted(counts.items()):
            pool = [(layer, h) for h in range(num_heads) if (layer, h) not in top]
            if len(pool) < n:
                raise ValueError(f"Cannot make a disjoint layer-matched control at layer {layer}")
            random16 += rng.sample(pool, n)
        out.update(top16=top, random16_layer_matched=random16)
    out.update(all_late=broad, random208_other_layers=random_broad)
    return out


def dry_run(args):
    pairs, manifest, heads = prepare(args, False)
    print(f"manifest: 40 items, 10 per pool/correctness cell; sha256={digest(args.manifest)}")
    print("prior head selection:", dict(collections.Counter(x["prior_head_selection"] for x in manifest)))
    print("prior generated E0/E2:", sum(x["prior_generated_e0e2"] for x in manifest), "of 40")
    print("prior E3 wrong evaluation:", sum(x["prior_e3_wrong_evaluation"] for x in manifest), "of 40")
    print("model:", MODEL, REVISION, "greedy, seed 1684, max_new_tokens", args.max_new)
    print("intervention: neutral final prompt position -> look_again final prompt position, prefill only")
    print("conditions:", ", ".join(conditions(heads, 42, 16)))
    print("sample keys:", ", ".join(x["key"] for x in manifest[:5]))
    print("heads:", "valid" if heads else "MISSING exact E3 heads JSON; top16 and random16 unavailable")
    assert all(all("messages_" + w in pairs[x["key"]] for w in ("neutral", "look_again")) for x in manifest)


def run(args):
    if args.max_new < 1 or args.start < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("max-new and limit must be positive; start must be nonnegative")
    pairs, manifest, heads = prepare(args, False)
    if Path(args.out).exists():
        done = {(r["key"], r["condition"]) for r in read_jsonl(args.out)}
    else:
        done = set()
    budget_path = Path(args.budget_file)
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        if budget["manifest_sha256"] != digest(args.manifest):
            raise ValueError("GPU budget belongs to a different manifest")
    else:
        budget = {"start_unix": time.time(), "deadline_unix": time.time() + 1800,
                  "manifest_sha256": digest(args.manifest)}
        budget_path.write_text(json.dumps(budget, indent=2) + "\n")
    if time.time() >= budget["deadline_unix"]:
        raise TimeoutError("30-minute pilot GPU budget exhausted")
    def stop_at_deadline(signum, frame):
        raise TimeoutError("Pilot GPU deadline reached; completed rows are saved")
    signal.signal(signal.SIGALRM, stop_at_deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, budget["deadline_unix"] - time.time() - 30))

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(1684)
    torch.cuda.manual_seed_all(1684)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 attn_implementation="eager").cuda().eval()
    cfg = model.config
    nh = cfg.num_attention_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    conds = conditions(heads, cfg.num_hidden_layers, nh)
    state = {"mode": None, "src": {}, "patch": {}, "prompt_len": 0, "stats": {}}

    def hook(layer):
        def apply(module, inputs):
            x = inputs[0]
            if x.shape[1] != state["prompt_len"]:
                return None  # decode tokens are unpatched
            if state["mode"] == "cache":
                state["src"][layer] = x[0, -1].reshape(nh, hd).clone()
                state["stats"]["cached_layers"].add(layer)
            elif state["mode"] == "patch" and layer in state["patch"]:
                y = x.clone()
                v = y[0, -1].reshape(nh, hd)
                for h in state["patch"][layer]:
                    v[h] = state["src"][layer][h]
                y[0, -1] = v.reshape(-1)
                state["stats"]["patched_layers"].add(layer)
                state["stats"]["patched_positions"].add(x.shape[1] - 1)
                return (y,)
            return None
        return apply

    handles = [layer.self_attn.o_proj.register_forward_pre_hook(hook(l)) for l, layer in enumerate(model.model.layers)]
    meta = {"model": MODEL, "revision_requested": REVISION, "revision_resolved": getattr(cfg, "_commit_hash", None),
            "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "bfloat16",
            "attention": "eager", "device": torch.cuda.get_device_name(), "seed": 1684,
            "decoding": {"do_sample": False, "max_new_tokens": args.max_new, "use_cache": True},
            "patch_timing": "prompt prefill final token only; no patch on subsequent decode tokens",
            "donor_alignment": "same item, neutral prompt final token to look_again prompt final token",
            "parse_rule": "exact choice_a..e on final nonempty line, allowing a surrounding ** pair; last code anywhere is diagnostic only",
            "manifest_sha256": digest(args.manifest), "pairs_sha256": digest(args.pairs),
            "heads_sha256": digest(args.heads) if heads is not None else None,
            "unavailable_conditions": [] if heads is not None else ["top16", "random16_layer_matched"],
            "conditions": {k: v for k, v in conds.items()}, "budget": budget,
            "control_note": "random208 matches component count but uses other layers; a distinct same-layer control is impossible"}
    Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    def generate(it, wording, condition):
        prompt = tok.apply_chat_template(it["messages_" + wording], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        state["prompt_len"] = ids.shape[1]
        state["mode"] = "cache" if condition == "neutral" else "patch" if conds[condition] else None
        state["stats"] = {"cached_layers": set(), "patched_layers": set(), "patched_positions": set()}
        patch = collections.defaultdict(list)
        for layer, head in conds[condition]:
            patch[layer].append(head)
        state["patch"] = patch
        started = time.monotonic()
        try:
            with torch.no_grad():
                output = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                                        use_cache=True, pad_token_id=tok.eos_token_id)
        finally:
            state["mode"] = None
        completion = output[0, ids.shape[1]:].tolist()
        eos = tok.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        more_eos = model.generation_config.eos_token_id
        eos_ids.update({more_eos} if isinstance(more_eos, int) else (more_eos or []))
        reply = tok.decode(completion, skip_special_tokens=True)
        codes_anywhere = ANY_CODE.findall(reply)
        stats = state["stats"]
        if condition == "neutral" and len(stats["cached_layers"]) != cfg.num_hidden_layers:
            raise RuntimeError("Neutral donor hook did not cache every layer at prompt final position")
        if conds[condition] and (stats["patched_layers"] != {l for l, _ in conds[condition]} or
                                 stats["patched_positions"] != {ids.shape[1] - 1}):
            raise RuntimeError(f"Patch hook missed prompt final position: {condition}")
        return {"text": reply, "choice": parse_reply(reply), "completion_tokens": len(completion),
                "last_code_anywhere": codes_anywhere[-1] if codes_anywhere else None,
                "prompt_tokens": ids.shape[1], "cached_layers": len(stats["cached_layers"]),
                "patched_layers": sorted(stats["patched_layers"]),
                "patched_token_positions": sorted(stats["patched_positions"]),
                "truncated": len(completion) >= args.max_new and completion[-1] not in eos_ids,
                "seconds": round(time.monotonic() - started, 3)}

    last_seconds = 0
    try:
        with Path(args.out).open("a") as f:
            for row in manifest[args.start : args.start + args.limit if args.limit else None]:
                it = pairs[row["key"]]
                if all((row["key"], condition) in done for condition in conds):
                    continue
                state["src"] = {}
                for condition in conds:
                    if (row["key"], condition) in done:
                        # Donor must be recomputed if a partial item is resumed.
                        if condition != "neutral":
                            continue
                    remaining = budget["deadline_unix"] - time.time()
                    if remaining < max(60, 3 * last_seconds):
                        print("GPU budget stop; partial results saved", flush=True)
                        return
                    wording = "neutral" if condition == "neutral" else "look_again"
                    result = generate(it, wording, condition)
                    last_seconds = result["seconds"]
                    if condition != "neutral" and not state["src"]:
                        raise RuntimeError("Neutral donor cache is empty")
                    record = {"key": row["key"], "pool": row["pool"], "own_correct": row["own_correct"],
                              "own_code": it["own_code"], "right_code": it["right_code"],
                              "condition": condition, **result}
                    if (row["key"], condition) not in done:
                        f.write(json.dumps(record) + "\n")
                        f.flush()
                    print(row["key"], condition, result["choice"], result["completion_tokens"],
                          result["seconds"], flush=True)
    except TimeoutError as exc:
        print(str(exc), flush=True)
    finally:
        for handle in handles:
            handle.remove()
        signal.setitimer(signal.ITIMER_REAL, 0)


def summarize(args):
    rows = read_jsonl(args.out)
    by = collections.defaultdict(list)
    for row in rows:
        by[row["condition"], row["own_correct"]].append(row)
    print("condition | harmful revisions / own-right | useful corrections / own-wrong | parse failures | truncations")
    for condition in ("neutral", "look_again", "top16", "random16_layer_matched", "all_late", "random208_other_layers"):
        right, wrong = by[condition, True], by[condition, False]
        harm = sum(r["choice"] is not None and r["choice"] != r["own_code"] for r in right)
        useful = sum(r["choice"] == r["right_code"] for r in wrong)
        fail = sum(r["choice"] is None for r in right + wrong)
        trunc = sum(r["truncated"] for r in right + wrong)
        print(f"{condition} | {harm}/{len(right)} | {useful}/{len(wrong)} | {fail}/{len(right)+len(wrong)} | {trunc}/{len(right)+len(wrong)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("freeze", "dry-run", "run", "summarize"))
    ap.add_argument("--pairs", default="data/interp/gemma2_9b_pairs.jsonl")
    ap.add_argument("--manifest", default="data/interp/gemma2_generation_pilot40.jsonl")
    ap.add_argument("--heads", default="data/interp/gemma2_e3_heads.json")
    ap.add_argument("--out", default="results/interp/gemma2_generation_pilot.jsonl")
    ap.add_argument("--budget-file", default="results/interp/gemma2_generation_pilot.budget.json")
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    {"freeze": freeze, "dry-run": dry_run, "run": run, "summarize": summarize}[args.mode](args)


if __name__ == "__main__":
    main()
