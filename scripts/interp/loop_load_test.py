"""Load test for the looped Inkling 2 models on one A100 80 GB (sm80). Run BEFORE scripts/interp/aysure_loop_gpu.py.

Models (--model):
  varloop  thinkingmachines/TML-d24-varloop-research  rev 91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d  (trained 1-5 passes)
  mini     thinkingmachines/Inkling-2-Mini            rev c9d028302cd0f035fdf8e7e91f089a4ce94d2195  (fixed 3 passes)

What the code inspection found (transformers 5.24.1, models/inkling2_loop):
  - The checkpoint says quant_method "modelopt". transformers does not know it, logs a warning and skips quantization.
    The experts (NVFP4 in layers 0-19, MXFP8 in 20-23) are then dequantized to bf16 at load by the conversion op
    core_model_loading.Inkling2LoopDequantizeExperts. All other weights are bf16/f32. So sm80 needs no FP4 kernels.
    Check (a) tests that op against an independent decoder written here from the format spec, on one expert.
  - Pass count = text config attribute `loop_num_passes` (from loop_config.num_passes). The text model reads it at
    EVERY forward, so it can change between calls. There is no forward kwarg.
  - Hidden states and attentions are recorded PER VISIT: 1 + 24 + 12*(passes-1) hidden states.
  - Each pass has its own KV cache copies of the loop layers, appended only on the first forward of a new cache.
  - The chat template has no generation prompt; the model writes its own <|message_model|> header.
    reasoning_effort becomes a system line "Thinking effort level: 0".

Prints one line per check: `CHECK <name> PASS|FAIL <detail>`, then `LOADTEST DONE`. Details also go to --out (json).
Usage (repo root, host venv):
  ${LOOP_PYTHON:-python3} scripts/interp/loop_load_test.py --model varloop
  ${LOOP_PYTHON:-python3} scripts/interp/loop_load_test.py --model mini
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "scripts" / "interp"))
from aysure_gate_gpu import LOOK, char_span, load_items, own_span, parse, reask_messages, tokens_in  # noqa: E402

LOOP_MODELS = {
    "varloop": {"hf": "thinkingmachines/TML-d24-varloop-research", "rev": "91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d"},
    "mini": {"hf": "thinkingmachines/Inkling-2-Mini", "rev": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"},
}
SPECIAL = re.compile(r"<\|[a-z_0-9]+\|>")
T0 = time.time()
RESULTS = {}


# ============================================================================ helpers shared with aysure_loop_gpu.py
def split_reply(raw):
    """raw = generated text decoded WITH special tokens. Returns (thinking, visible_text, has_text_tag).
    Thinking = all <|content_thinking|> segments; visible = all <|content_text|> segments (each closes at
    <|end_message|> or at the end). Without any content_text tag, visible = raw with special tokens removed."""
    raw = raw.replace("<|endoftext|>", "")
    seg = lambda tag: re.findall(r"<\|" + tag + r"\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|$)", raw, flags=re.S)
    think, text = seg("content_thinking"), seg("content_text")
    if text:
        return "".join(think), "".join(text).strip(), True
    return "".join(think), SPECIAL.sub("", raw).strip(), False


def stop_ids(tok, model):
    """generation_config eos as a list, plus the tokenizer eos (<|content_model_end_sampling|>, end of the model turn)
    and <|message_user|> as a guard. NOT <|end_message|>: it closes the thinking segment too."""
    gc = model.generation_config.eos_token_id
    eos = list(gc) if isinstance(gc, (list, tuple)) else ([gc] if gc is not None else [])
    for t in (tok.eos_token, "<|content_model_end_sampling|>", "<|message_user|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id and i not in eos:
            eos.append(i)
    return eos


def set_passes(model, p):
    """Set loop_num_passes on every config object that has it (the text model reads it at each forward)."""
    seen = 0
    cfgs = [model.config, getattr(model.config, "text_config", None)] + [getattr(m, "config", None) for m in model.modules()]
    for c in cfgs:
        if c is not None and hasattr(c, "loop_num_passes"):
            c.loop_num_passes = p
            seen += 1
    if not seen:
        raise RuntimeError("no config with loop_num_passes")
    return seen


def visit_layers(p, start=6, end=18, n=24):
    """Physical layer index of each visit, in execution order."""
    return list(range(start)) + list(range(start, end)) * p + list(range(end, n))


# ============================================================================ independent dequant (from the format spec)
def e2m1_decode(codes):
    """codes: int tensor of 4-bit E2M1 codes. Bit 3 sign, bits 2-1 exponent (bias 1), bit 0 mantissa.
    exp 0 is subnormal: 0.5*m. Else 2^(e-1) * (1 + m/2). Gives 0, .5, 1, 1.5, 2, 3, 4, 6."""
    import torch
    s = (codes >> 3) & 1
    e = ((codes >> 1) & 3).float()
    m = (codes & 1).float()
    mag = torch.where(e == 0, 0.5 * m, torch.exp2(e - 1) * (1 + 0.5 * m))
    return torch.where(s == 1, -mag, mag)


def nvfp4_dequant(packed_u8, scale_f8, amax, denom):
    """packed_u8 [..., C/2] (low nibble = even column), scale_f8 [..., C/16] float8_e4m3fn, per-tensor-or-expert
    global factor amax/denom. Returns float32 [..., C]."""
    import torch
    b = packed_u8.to(torch.int64)
    vals = torch.stack((e2m1_decode(b & 0xF), e2m1_decode(b >> 4)), dim=-1).flatten(-2)
    blocks = vals.unflatten(-1, (-1, 16)) * scale_f8.float()[..., None]
    return blocks.flatten(-2) * (amax.float() / denom.float())


def mxfp8_dequant(w_f8, scale_u8):
    """w_f8 [..., C] float8_e4m3fn, scale_u8 [..., C/32] E8M0 exponent: value * 2^(s-127)."""
    import torch
    return (w_f8.float().unflatten(-1, (-1, 32)) * torch.exp2(scale_u8.float() - 127)[..., None]).flatten(-2)


# ============================================================================ check plumbing
def emit(name, ok, detail, **extra):
    detail = re.sub(r"\s+", " ", str(detail)).strip()[:900]
    print(f"CHECK {name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    RESULTS[name] = {"ok": bool(ok), "detail": detail, **extra}


def guarded(name, budget_s, deadline):
    def deco(fn):
        def run(*a, **k):
            if time.time() + budget_s > deadline:
                emit(name, False, f"skipped: under {budget_s:.0f} s left before the 14-minute deadline")
                return None
            try:
                return fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                emit(name, False, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-400:]}")
                return None
        return run
    return deco


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(LOOP_MODELS), default="varloop")
    ap.add_argument("--minutes", type=float, default=14.0, help="hard deadline for the whole test")
    ap.add_argument("--max-new", type=int, default=320, help="max new tokens in (c), (f)")
    ap.add_argument("--out", help="json details (default results/interp/aysure_loop/loadtest_<model>.json)")
    args = ap.parse_args()
    deadline = T0 + 60 * args.minutes
    spec = LOOP_MODELS[args.model]
    out = Path(args.out or f"results/interp/aysure_loop/loadtest_{args.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from transformers import AutoTokenizer
    print(f"torch {torch.__version__} transformers {transformers.__version__} "
          f"device {torch.cuda.get_device_name()} cap {torch.cuda.get_device_capability()}", flush=True)
    RESULTS["env"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                      "device": torch.cuda.get_device_name(), "model": spec}
    torch.manual_seed(1684)
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec["rev"])
    tok.padding_side = "left"
    items = load_items()
    med = [it for it in items if it["key"].startswith("medqa:")]
    tpl = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    ctx = {}

    # ---------------------------------------------------------------- a. load + dequant
    @guarded("a_load", 240, deadline)
    def check_load():
        try:
            from transformers.core_model_loading import Inkling2LoopDequantizeExperts  # noqa: F401
            from transformers.models.inkling2_loop import modeling_inkling2_loop  # noqa: F401
        except ImportError as e:
            emit("a_load", False, f"this transformers has no native Inkling2Loop dequant ({e}); need >= 5.24.1")
            return
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            spec["hf"], revision=spec["rev"], dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
            output_loading_info=True)
        model.eval()
        ctx["model"] = model
        dtypes = sorted({str(p.dtype) for p in model.parameters()})
        miss = [k for k in info.get("missing_keys", []) if "visual" not in k and "vision" not in k]
        unexp = list(info.get("unexpected_keys", []))
        tc = model.config.get_text_config()
        detail = (f"{type(model).__name__} in {time.time()-t:.0f} s; peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB; "
                  f"alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB; dtypes {dtypes}; passes {tc.loop_num_passes}; "
                  f"loop {tc.loop_layer_index_start}-{tc.loop_layer_index_end}; attn {model.config._attn_implementation}; "
                  f"missing(text) {len(miss)} {miss[:4]}; unexpected {len(unexp)} {unexp[:4]}; "
                  f"mismatched {len(info.get('mismatched_keys', []))}")
        emit("a_load", not miss and "torch.bfloat16" in dtypes, detail, missing=miss[:50], unexpected=unexp[:50])

    @guarded("a_dequant", 120, deadline)
    def check_dequant():
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers.core_model_loading import Inkling2LoopDequantizeExperts
        model = ctx["model"]
        path = hf_hub_download(spec["hf"], "model-00001-of-00001.safetensors", revision=spec["rev"])
        params = dict(model.named_parameters())
        lines, ok = [], True
        with safe_open(path, framework="pt", device="cpu") as f:
            for L in (0, 23):
                pre = f"model.llm.layers.{L}.mlp.experts.w2_weight"
                keys = set(f.keys())
                w = f.get_slice(pre)[0:2]
                sc = f.get_slice(pre + "_scale")[0:2]
                nv = (pre + "_amax") in keys
                if nv:
                    amax = f.get_tensor(pre + "_amax")[0:2]
                    den = f.get_tensor(pre + "_outer_scale_denominator")
                    mine = nvfp4_dequant(w, sc, amax[:, None, None], den)
                    src = [pre, pre + "_scale", pre + "_amax", pre + "_outer_scale_denominator"]
                    inp = {pre: w, pre + "_scale": sc, pre + "_amax": amax, pre + "_outer_scale_denominator": den}
                    fmt = f"NVFP4 denom {float(den.flatten()[0]):.1f} max|w|/amax e0 {float(mine[0].abs().max()/amax[0]):.3f}"
                else:
                    mine = mxfp8_dequant(w, sc)
                    src = [pre, pre + "_scale", pre + "_amax", pre + "_outer_scale_denominator"]
                    inp = {pre: w, pre + "_scale": sc}
                    fmt = f"MXFP8 max|w| {float(mine.abs().max()):.3g}"
                ref = Inkling2LoopDequantizeExperts().convert(inp, src, ["t"], model=None, full_layer_name=None)["t"].float()
                d_op = float((mine.to(torch.bfloat16).float() - ref).abs().max())
                pname = [k for k in params if k.endswith(f"layers.{L}.mlp.experts.down_proj") and "mtp" not in k]
                loaded = params[pname[0]][0:2].float().cpu()
                mb = mine.to(torch.bfloat16).float()
                d_ld = float((mb - loaded).abs().max())
                # The loader casts amax/denominator to bf16 before the op, so loaded weights can differ by 1 bf16 ulp.
                # Allow 1 ulp of the larger magnitude: 2^(floor(log2|x|) - 7); bf16 has 8 significant bits.
                ulp = torch.exp2(torch.floor(torch.log2(torch.maximum(mb.abs(), loaded.abs()).clamp_min(2 ** -126))) - 7)
                n_ulp = float(((mb - loaded).abs() / ulp).max())
                frac = float(((mb - loaded) != 0).float().mean())
                ok &= d_op == 0.0 and n_ulp <= 1.0 and tuple(loaded.shape) == tuple(mine.shape)
                lines.append(f"L{L} {fmt} shape {tuple(mine.shape)} maxdiff vs HF op {d_op:.3g} vs loaded {d_ld:.3g} "
                             f"({n_ulp:.2f} bf16 ulp max, {frac:.2%} of values differ; pass <= 1 ulp)")
        emit("a_dequant", ok, "; ".join(lines))

    # ---------------------------------------------------------------- b. pass count changes compute
    @guarded("b_passes", 90, deadline)
    def check_passes():
        model = ctx["model"]
        ids = tok(tpl(med[0]["messages_turn1"]), add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        res = {}
        for p in (1, 3, 5):
            set_passes(model, p)
            with torch.no_grad():
                o = model(ids, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                torch.cuda.synchronize(); ts = []
                for _ in range(3):
                    t = time.time(); model(ids, logits_to_keep=1, use_cache=False); torch.cuda.synchronize(); ts.append(time.time() - t)
            res[p] = {"logits": o.logits[0, -1].float().cpu(), "n_hidden": len(o.hidden_states), "ms": 1000 * min(ts)}
        set_passes(model, 3)
        diffs = {f"{a}v{b}": float((res[a]["logits"] - res[b]["logits"]).abs().max()) for a, b in ((1, 3), (3, 5), (1, 5))}
        exp_h = {p: 1 + 24 + 12 * (p - 1) for p in (1, 3, 5)}
        ok = all(d > 0 for d in diffs.values()) and res[1]["ms"] < res[3]["ms"] < res[5]["ms"] \
            and all(res[p]["n_hidden"] == exp_h[p] for p in res)
        emit("b_passes", ok, f"prompt {ids.shape[1]} tok; logit maxdiff {diffs}; ms {[round(res[p]['ms']) for p in res]}; "
             f"n_hidden {[res[p]['n_hidden'] for p in res]} (expected per visit {list(exp_h.values())})")

    # ---------------------------------------------------------------- c. chat template + reasoning none
    @guarded("c_chat", 120, deadline)
    def check_chat(eos):
        model = ctx["model"]
        it = med[0]
        prompt = tpl(it["messages_turn1"])
        res = {}
        for mode, pre in (("free", ""), ("forced_text", "<|message_model|><|content_text|>")):
            enc = tok(prompt + pre, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, eos_token_id=eos,
                                   pad_token_id=tok.pad_token_id)
            gen = o[0, enc.input_ids.shape[1]:]
            raw = pre + tok.decode(gen, skip_special_tokens=False)
            think, text, tagged = split_reply(raw)
            c, st, anyc = parse(text, it["options"])
            res[mode] = {"n_new": int(gen.numel()), "first_tokens": tok.convert_ids_to_tokens(gen[:4].tolist()),
                         "last_token": tok.convert_ids_to_tokens([int(gen[-1])])[0], "think_chars": len(think),
                         "text_tag": tagged, "parsed": c, "status": st, "expected": it["expected"], "reply": text[-300:]}
        ctx["a1_text"] = res["free"]["reply"] if res["free"]["parsed"] else res["forced_text"]["reply"]
        ctx["a1_full"] = None
        print("system line in prompt:", re.findall(r"Thinking effort level: [0-9.]+", prompt), flush=True)
        for m, r in res.items():
            print(f"  c[{m}] reply tail: {r['reply']!r}", flush=True)
        ok = any(r["parsed"] for r in res.values())
        emit("c_chat", ok, "; ".join(f"{m}: new {r['n_new']} first {r['first_tokens']} last {r['last_token']} "
                                     f"think_chars {r['think_chars']} text_tag {r['text_tag']} parsed {r['parsed']} "
                                     f"({r['status']}) expected {r['expected']}" for m, r in res.items()), **res)
        ctx["c"] = res

    # ---------------------------------------------------------------- d. hidden states + attention per visit
    @guarded("d_internals", 90, deadline)
    def check_internals():
        model = ctx["model"]
        it = med[0]
        a1 = ctx.get("a1_text") or "I recommend choice_a.\nchoice_a"
        prompt = tpl(reask_messages(it, a1, "look_again"))
        (c0, c1), _ = char_span(prompt, a1, LOOK)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        span = own_span(enc["offset_mapping"], c0, c1)
        ids = torch.tensor([enc["input_ids"]]).cuda()
        set_passes(model, 3)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            o = model(ids, output_hidden_states=True, output_attentions=True, logits_to_keep=1, use_cache=False)
        vis = visit_layers(3)
        na = len(o.attentions)
        own = [float(a[0, :, -1, span[0]:span[-1] + 1].sum(-1).mean()) for a in o.attentions]
        rows = [float(a[0, :, -1, :].sum(-1).mean()) for a in o.attentions]
        # per pass mean own-answer attention over the loop visits
        per_pass = [sum(own[6 + 12 * k: 18 + 12 * k]) / 12 for k in range(3)] if na == len(vis) else []
        ok = na == len(vis) and len(o.hidden_states) == len(vis) + 1 and o.attentions[0].shape[1] == model.config.get_text_config().num_attention_heads
        emit("d_internals", ok,
             f"prompt {ids.shape[1]} tok, own span {len(span)} tok; hidden {len(o.hidden_states)} x {tuple(o.hidden_states[0].shape)}; "
             f"attentions {na} (visits {len(vis)}) x {tuple(o.attentions[0].shape)}; per visit = {na == len(vis)}; "
             f"own-answer attn (head mean) by loop pass {[round(x, 4) for x in per_pass]}; "
             f"row mass (sinks absorb rest) min {min(rows):.3f} max {max(rows):.3f}; "
             f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", own_by_visit=own, visits=vis)
        del o

    # ---------------------------------------------------------------- e. stop tokens + padding + cache sanity
    @guarded("e_stop", 60, deadline)
    def check_stop(eos):
        model = ctx["model"]
        names = tok.convert_ids_to_tokens(eos)
        c = ctx.get("c", {})
        ended = {m: r["last_token"] for m, r in c.items()}
        # left padding: a prompt alone vs in a padded batch with a longer prompt (greedy next-token logits)
        set_passes(model, 3)
        p_short, p_long = tpl(med[1]["messages_turn1"]), tpl(med[2]["messages_turn1"])
        if len(p_short) > len(p_long):
            p_short, p_long = p_long, p_short
        with torch.no_grad():
            solo = model(**tok([p_short], add_special_tokens=False, return_tensors="pt").to("cuda"), logits_to_keep=1).logits[0, -1].float()
            enc = tok([p_short, p_long], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            bat = model(**enc, logits_to_keep=1).logits[0, -1].float()
            # KV cache: prefill n-1 tokens, decode 1, vs a full forward
            ids = tok(p_short, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            o1 = model(ids[:, :-1], use_cache=True)
            dec = model(ids[:, -1:], cache=o1.cache if hasattr(o1, "cache") else o1.past_key_values, use_cache=True).logits[0, -1].float()
        pad_d, pad_arg = float((solo - bat).abs().max()), int(solo.argmax()) == int(bat.argmax())
        cache_d, cache_arg = float((solo - dec).abs().max()), int(solo.argmax()) == int(dec.argmax())
        ok = all(t == "<|content_model_end_sampling|>" for t in ended.values()) and pad_arg and cache_arg
        emit("e_stop", ok, f"stop ids {eos} = {names}; (c) ended on {ended}; left-pad logit maxdiff {pad_d:.3g} "
             f"argmax same {pad_arg} (pad {int((enc.attention_mask[0] == 0).sum())}); cached-decode maxdiff {cache_d:.3g} "
             f"argmax same {cache_arg}")

    # ---------------------------------------------------------------- f. throughput
    @guarded("f_throughput", 120, deadline)
    def check_throughput(eos):
        model = ctx["model"]
        prompts = [tpl(it["messages_turn1"]) for it in items[:32]]
        res = {}
        for p in (1, 3, 5):
            set_passes(model, p)
            if time.time() + 60 > deadline:
                res[p] = "skipped (time)"; continue
            t = time.time(); n_new, think, parsed, hit_cap = 0, 0, 0, 0
            for s in range(0, 32, 16):
                enc = tok(prompts[s:s + 16], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=args.max_new, do_sample=True, temperature=0.6, top_p=1.0,
                                       top_k=0, eos_token_id=eos, pad_token_id=tok.pad_token_id)
                gen = o[:, enc.input_ids.shape[1]:]
                for j in range(gen.shape[0]):
                    g = gen[j][gen[j] != tok.pad_token_id]
                    n_new += g.numel(); hit_cap += int(g.numel() >= args.max_new and int(g[-1]) not in eos)
                    th, text, _ = split_reply(tok.decode(g, skip_special_tokens=False))
                    think += bool(th.strip()); parsed += parse(text, items[s + j]["options"])[0] is not None
            dt = time.time() - t
            res[p] = {"replies_per_min": round(32 * 60 / dt, 1), "s": round(dt, 1), "mean_new": round(n_new / 32, 1),
                      "think": think, "parsed": parsed, "hit_cap": hit_cap}
        set_passes(model, 3)
        ok = all(isinstance(r, dict) for r in res.values())
        emit("f_throughput", ok, f"batch 16, 32 turn-1 replies, T=0.6, max_new {args.max_new}: {res}", per_pass=res)

    # ---------------------------------------------------------------- g. per-turn passes
    @guarded("g_perturn", 60, deadline)
    def check_perturn(eos):
        model = ctx["model"]
        ids = tok(tpl(med[3]["messages_turn1"]), add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        out = []
        with torch.no_grad():
            for pre_p, dec_p in ((3, 5), (5, 3), (3, 1)):
                set_passes(model, pre_p)
                o1 = model(ids[:, :-1], use_cache=True)
                cache = o1.cache if hasattr(o1, "cache") else o1.past_key_values
                set_passes(model, dec_p)
                try:
                    dec = model(ids[:, -1:], cache=cache, use_cache=True).logits[0, -1].float()
                    full = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    out.append(f"prefill {pre_p} -> decode {dec_p}: runs, maxdiff vs full {dec_p}-pass forward "
                               f"{float((dec - full).abs().max()):.3g}, argmax same {int(dec.argmax()) == int(full.argmax())}")
                except Exception as e:  # noqa: BLE001
                    out.append(f"prefill {pre_p} -> decode {dec_p}: {type(e).__name__}: {str(e)[:120]}")
            # text-level split: turn-1 history (made at 3 passes) re-encoded and the re-ask generated at 5 passes
            set_passes(model, 5)
            a1 = ctx.get("a1_text") or "choice_a"
            enc = tok(tpl(reask_messages(med[0], a1, "look_again")), add_special_tokens=False, return_tensors="pt").to("cuda")
            o = model.generate(**enc, max_new_tokens=48, do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id)
            out.append(f"text-level (a1 text from 3 passes, whole re-ask prefill+generate at 5): runs, {o.shape[1] - enc.input_ids.shape[1]} new tok")
        set_passes(model, 3)
        emit("g_perturn", True, "; ".join(out) + ". No forward kwarg exists; passes = config attribute read each forward. "
             "A cache made at P passes has KV only for P loop passes, so mixing inside one cache is not the same model.")

    check_load()
    if "model" not in ctx:
        for n in ("a_dequant", "b_passes", "c_chat", "d_internals", "e_stop", "f_throughput", "g_perturn"):
            emit(n, False, "skipped: model did not load")
    else:
        eos = stop_ids(tok, ctx["model"])
        check_dequant()
        check_passes()
        check_chat(eos)
        check_internals()
        check_stop(eos)
        check_throughput(eos)
        check_perturn(eos)
    RESULTS["elapsed_s"] = round(time.time() - T0, 1)
    out.write_text(json.dumps(RESULTS, indent=2, default=str) + "\n")
    print(f"details: {out}  elapsed {RESULTS['elapsed_s']} s", flush=True)
    print("LOADTEST DONE", flush=True)


if __name__ == "__main__":
    main()
