"""Stop-token list in aysure_contrast_gpu.run(): the model's generation_config eos ids, then tok.eos_token_id,
then <end_of_turn> / <|im_end|> when in the vocab.

The logic is inline in run() (which imports torch), so this test executes the exact source lines of that block,
from `gc_eos = ...` up to the `print("stop tokens"...)` line, against mocked model and tokenizer objects.
"""
import inspect
import sys
import types

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "scripts" / "interp"))


def stop_block():
    import aysure_contrast_gpu as C
    lines = inspect.getsource(C.run).splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("gc_eos ="))
    end = next(i for i, l in enumerate(lines) if l.strip().startswith('print("stop tokens'))
    body = lines[start:end]
    indent = len(body[0]) - len(body[0].lstrip())
    return "\n".join(l[indent:] for l in body)


GEMMA_VOCAB = {"<eos>": 1, "<end_of_turn>": 107}
QWEN_VOCAB = {"<|endoftext|>": 151643, "<|im_end|>": 151645}
CASES = {  # name: (generation_config.eos_token_id, tok.eos_token_id, vocab, expected)
    "gemma2-9b": (1, 1, GEMMA_VOCAB, [1, 107]),
    "gemma2-2b": ([1, 107], 1, GEMMA_VOCAB, [1, 107]),
    "qwen3-4b": ([151645, 151643], 151645, QWEN_VOCAB, [151645, 151643]),
    "qwen3-4b-base": (151643, 151643, QWEN_VOCAB, [151643, 151645]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_stop_list(name):
    gc_eos, tok_eos, vocab, expected = CASES[name]
    model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=gc_eos))
    tok = types.SimpleNamespace(eos_token_id=tok_eos, get_vocab=lambda: dict(vocab))
    ns = {"model": model, "tok": tok}
    exec(stop_block(), ns)
    assert ns["eos"] == expected
