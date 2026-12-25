"""A Whisper that somebody has trained further (Hugging Face: .safetensors or .bin, in one or several files) as a GGUF file for transcribe.cpp.

The base is the engine maker's file of large v3 turbo: the engine's settings, the sound filters and OpenAI's word pieces come from it, the weights from the new model. A large v3 is a turbo with 32 instead of 4 layers in the decoder.
"""
import json
import re

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFReader, GGUFValueType, GGUFWriter

import weights
from rounding import rounded

NAMES = [(r"\.conv1\.", ".conv.0."), (r"\.conv2\.", ".conv.1."), (r"\.embed_positions\.", ".pos_emb."), (r"\.embed_tokens\.", ".token_embd."), (r"^(enc|dec)\.layer_norm\.", r"\1.final_norm."), (r"\.layers\.", ".blocks."),
         (r"\.encoder_attn_layer_norm\.", ".norm_cross."), (r"^(dec\..*)\.self_attn_layer_norm\.", r"\1.norm_self."), (r"\.self_attn_layer_norm\.", ".norm_attn."), (r"\.final_layer_norm\.", ".norm_ffn."), (r"\.encoder_attn\.", ".cross_attn."),
         (r"^(enc\..*)\.self_attn\.", r"\1.attn."), (r"\.q_proj\.", ".q."), (r"\.k_proj\.", ".k."), (r"\.v_proj\.", ".v."), (r"\.out_proj\.", ".out."), (r"\.fc1\.", ".ffn.fc1."), (r"\.fc2\.", ".ffn.fc2.")]

KINDS = {4: (Q.Q4_K, 14), 5: (Q.Q5_K, 16), 8: (Q.Q8_0, 7)}  # bits: the kind of number, and what the file calls the whole


def engine_name(n):
    n = n.removeprefix("model.").replace("encoder.", "enc.", 1).replace("decoder.", "dec.", 1)
    for a, b in NAMES:
        n = re.sub(a, b, n)
    return n


def word_pieces(g, vocab, added, others):
    """What each number stands for. It must be what the base brings along, OpenAI's, or the recipe says how many pieces the maker has put in the place of rare ones ("other_words")."""
    table = list(g.fields["tokenizer.ggml.tokens"].contents())
    theirs = {**vocab, **added}
    new = {v: k for k, v in theirs.items() if v < len(table) and table[v] != k}
    if len(new) != others or len(theirs) < 51_865 or len(set(theirs.values())) != len(theirs) or any(v >= 50_257 for v in new):
        raise SystemExit(f"other word pieces than OpenAI's: {len(new)} of {len(theirs)} differ, {others} were expected, {list(new.items())[:5]}")
    never = set(g.fields["stt.whisper.suppress_tokens"].contents()) & set(new)
    if never:
        raise SystemExit(f"pieces that the engine never writes stand for something else here: {sorted(never)[:9]}")
    for v, k in new.items():
        table[v] = k
    return table


def write(sources, head, out, recipe, card, beside):
    w = weights.opened(sources)
    g = GGUFReader(head)
    others = recipe.get("other_words", 0)
    table = word_pieces(g, json.loads(beside("vocab.json")), json.loads(beside("added_tokens.json")), others)
    where = {engine_name(n): n for n in w.names()}
    where.pop("proj_out.weight", None)  # the same numbers as the table of word pieces
    layer = re.compile(r"dec\.blocks\.(\d+)\.")
    has = 1 + max(int(m[1]) for n in where if (m := layer.match(n)))
    had = 1 + max(int(m[1]) for t in g.tensors if (m := layer.match(t.name)))
    plan = [(t.name, [int(v) for v in t.shape][::-1], t.tensor_type, t) for t in g.tensors if not (m := layer.match(t.name)) or int(m[1]) < has]
    for i in range(had, has):
        plan += [(t.name.replace("dec.blocks.0.", f"dec.blocks.{i}."), [int(v) for v in t.shape][::-1], t.tensor_type, None) for t in g.tensors if t.name.startswith("dec.blocks.0.")]

    wr = GGUFWriter(out, "whisper")
    card(wr)
    new = {"stt.whisper.decoder.n_layers": has, "stt.variant": recipe["name"], "general.file_type": KINDS[recipe["bits"]][1]}
    if others:
        new["tokenizer.ggml.tokens"] = table
        new["tokenizer.ggml.merges"] = [x for x in beside("merges.txt").decode().splitlines() if x and not x.startswith("#version")]
    for f in g.fields.values():
        if f.name.startswith("GGUF.") or (f.name.startswith("general.") and f.name != "general.file_type"):
            continue
        wr.add_key_value(f.name, new.get(f.name, f.contents()), f.types[0], sub_type=f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    for name, shape, kind, t in plan:
        if name.startswith("frontend."):
            wr.add_tensor(name, np.array(t.data))
            continue
        x = w.get(where.pop(name))
        if list(x.shape) != shape:
            raise SystemExit(f"{name}: {shape} wanted, {list(x.shape)} there")
        if kind in (Q.F32, Q.F16):
            wr.add_tensor(name, x)
        else:
            kind = KINDS[recipe["bits"]][0]
            wr.add_tensor(name, rounded(x, kind), raw_dtype=kind)
    if where:
        raise SystemExit(f"these tensors have found no place: {sorted(where)[:9]}")
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return len(plan)
