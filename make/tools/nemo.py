"""A Parakeet, FastConformer, Conformer or Nemotron model (.nemo, NVIDIA NeMo) as a GGUF file for transcribe.cpp.

The base is a ready file of the engine's maker with the same shape. The names and the order of the tensors, how finely each of them is rounded, and the settings that belong to the engine come from it; the weights, the word pieces and
everything the model's own settings say come from the .nemo.
"""
import json
import re

import numpy as np
import yaml
from gguf import GGMLQuantizationType as Q
from gguf import GGUFReader, GGUFValueType, GGUFWriter

import weights
from rounding import rounded

# how the tensors are called in NeMo, and in the engine
NAMES = [(r"^encoder\.pre_encode\.", "enc.pre_encode."), (r"^encoder\.layers\.", "enc.blocks."), (r"\.norm_feed_forward(\d)\.", r".norm_ff\1."), (r"\.feed_forward(\d)\.", r".ff\1."), (r"\.norm_self_att\.", ".norm_attn."),
         (r"\.self_attn\.", ".attn."), (r"\.conv\.pointwise_conv(\d)\.", r".conv.pointwise\1."), (r"\.conv\.depthwise_conv\.", ".conv.depthwise."), (r"\.conv\.batch_norm\.", ".conv.bn."), (r"^decoder\.prediction\.embed\.", "pred.embed."),
         (r"^decoder\.prediction\.dec_rnn\.lstm\.weight_ih_l(\d)$", r"pred.lstm.\1.Wx"), (r"^decoder\.prediction\.dec_rnn\.lstm\.weight_hh_l(\d)$", r"pred.lstm.\1.Wh"), (r"^joint\.joint_net\.2\.", "joint.out."), (r"^prompt_kernel\.", "prompt.mlp.")]
SIMPLE = r"^decoder\.decoder_layers\.0\."  # the only head of a CTC model
# in a .nemo, but not needed to write down speech: the sound front end is computed, the second (CTC) head and what only training needs are left out
NOT_NEEDED = r"^preprocessor|num_batches_tracked|^ctc_decoder|^aux_|^loss|^spec_augment|^wer|lstm\.(weight|bias)_"
E = "stt.parakeet.encoder."


def engine_name(n):
    for a, b in NAMES:
        n = re.sub(a, b, n)
    return n


def write(source, head, out, recipe, card):
    w = weights.Nemo(source)
    cfg = yaml.safe_load(w.text("model_config.yaml"))
    words = weights.pieces(next(w.text(n) for n in w.files if n.endswith("tokenizer.model")))
    enc, pre = cfg["encoder"], cfg["preprocessor"]
    ctx = enc.get("att_context_size") or [-1, -1]
    ctx = ctx if isinstance(ctx[0], list) else [ctx]
    style, kernel, factor, front = enc.get("att_context_style", "regular"), enc["conv_kernel_size"], enc["subsampling_factor"], enc.get("subsampling", "dw_striding")
    classic = (front, factor) == ("striding", 4)  # a classic Conformer: only an engine with the change in striding-for-0.6.0.patch opens the file
    if (front, factor) != ("dw_striding", 8) and not classic:
        raise SystemExit(f"the engine does not know this front end: {front}, {factor} times")

    g = GGUFReader(head)
    old = {f.name: f.contents() for f in g.fields.values() if not f.name.startswith("GGUF.")}
    where = {engine_name(n): n for n in w.names()}
    prompt = "prompt.mlp.0.weight" in where  # a model that is told the language
    n = len(words)
    simple = "joint.out.weight" not in where  # a CTC model has one small head: every step says a piece or nothing
    if simple:
        where = {re.sub(SIMPLE, "head.ctc.", k): v for k, v in where.items()}
    extra = 0 if simple else w.shape(where["joint.out.weight"])[0] - n - 1  # a TDT says with each piece how many steps to skip, a plain transducer does not

    new = {"stt.variant": recipe["name"], "general.file_type": 15 if recipe["bits"] == 4 else 7,
           "tokenizer.ggml.tokens": [p for p, _, _ in words] + ["<blank>"], "tokenizer.ggml.scores": [float(s) for _, s, _ in words] + [0.0], "tokenizer.ggml.token_type": [int(k) for _, _, k in words] + [3], "tokenizer.ggml.blank_token_id": n,
           "stt.parakeet.predictor.vocab": n + 1, "stt.parakeet.joint.num_extra_outputs": extra, "stt.parakeet.head_kind": "ctc" if simple else "tdt" if extra else "rnnt",
           E + "n_layers": enc["n_layers"], E + "d_model": enc["d_model"], E + "n_heads": enc["n_heads"], E + "d_ff": enc["d_model"] * enc.get("ff_expansion_factor", 4), E + "conv_kernel": kernel, E + "subsampling_factor": factor,
           E + "subsampling_channels": enc["d_model"] if enc["subsampling_conv_channels"] == -1 else enc["subsampling_conv_channels"], E + "use_bias": bool(enc.get("use_bias", True)), E + "xscaling": bool(enc.get("xscaling", True)),
           E + "conv_norm_type": enc.get("conv_norm_type", "batch_norm"), E + "att_context_style": style, E + "att_context_left": ctx[0][0], E + "att_context_right": ctx[0][1],
           "stt.frontend.num_mels": pre["features"], "stt.frontend.normalize": {"NA": "none", None: "none"}.get(pre.get("normalize"), pre.get("normalize"))}
    live = style == "chunked_limited"  # it writes while somebody speaks
    if live:
        new.update({"stt.capability.streaming": True, E + "conv_context_left": kernel - 1, E + "conv_context_right": 0, E + "att_context_size_choices": [v for c in ctx for v in c]})
    else:
        new.update({E + "conv_context_left": (kernel - 1) // 2, E + "conv_context_right": (kernel - 1) // 2})
    if prompt:  # which number stands for which language: the engine's own list lacks those that the maker of the model has added
        numbers = next(iter(dictionaries(cfg)), {})
        names, at = list(old["stt.parakeet.prompt.dictionary.locales"]), list(old["stt.parakeet.prompt.dictionary.indices"])
        for lang in recipe["languages"]:
            for k, v in numbers.items():
                if k == lang or k.startswith(lang + "-"):
                    for name in (k, lang):
                        if name not in names:
                            names.append(name)
                            at.append(v)
        new["stt.parakeet.prompt.dictionary.locales"], new["stt.parakeet.prompt.dictionary.indices"] = names, at

    wr = GGUFWriter(out, "parakeet")
    card(wr)
    for f in g.fields.values():
        k = f.name
        if k.startswith("GGUF.") or (k.startswith("general.") and k != "general.file_type") or (k.startswith("stt.parakeet.tdt.") and not extra) or (k.startswith("stt.parakeet.prompt.") and not prompt):
            continue
        if k.startswith(("stt.parakeet.vad.", "stt.parakeet.segmenter.", E + "length_masking", "stt.parakeet.tdt.symbol_budget")) and "vad.proj.weight" not in where:
            continue
        if (k == E + "att_context_size_choices" or k == "stt.capability.streaming" or k.startswith(E + "streaming.")) and not live:
            continue
        wr.add_key_value(k, new.get(k, old[k]), f.types[0], sub_type=f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    if live and E + "att_context_size_choices" not in old:
        # the base is no live model: the numbers of NVIDIA's own live front end, as they stand in the engine's file of Nemotron 3.5
        wr.add_key_value(E + "att_context_size_choices", new[E + "att_context_size_choices"], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
        for k, v in (("pre_encode_cache_size", 9), ("drop_extra_pre_encoded", 2), ("sampling_frames_first", 1)):
            wr.add_key_value(f"{E}streaming.{k}", v, GGUFValueType.INT32)
    if classic:
        wr.add_key_value(E + "subsampling", "striding", GGUFValueType.STRING)

    plan = tensors(g, where, new, classic, prompt)
    if simple:
        plan = [(k, v) for k, v in plan if not k.startswith(("pred.", "joint."))] + [("head.ctc.weight", Q.F32), ("head.ctc.bias", Q.F32)]
    for name, kind in plan:
        m = re.match(r"pred\.lstm\.(\d)\.bias$", name)
        # NeMo keeps two biases of the LSTM, the engine their sum
        x = w.get(f"decoder.prediction.dec_rnn.lstm.bias_ih_l{m[1]}") + w.get(f"decoder.prediction.dec_rnn.lstm.bias_hh_l{m[1]}") if m else w.get(where.pop(name))
        if kind == Q.F32:
            wr.add_tensor(name, x)
        elif kind == Q.F16:
            wr.add_tensor(name, x.astype("float16"))
        else:
            kind = kind if recipe["bits"] == 4 else Q.Q8_0
            wr.add_tensor(name, rounded(x, kind), raw_dtype=kind)
    rest = sorted(v for v in where.values() if not re.search(NOT_NEEDED + "|" + recipe.get("left_out", "^$"), v))
    if rest:
        raise SystemExit(f"these tensors have found no place: {rest[:9]}")
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return len(plan)


def dictionaries(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "prompt_dictionary":
                yield v
            else:
                yield from dictionaries(v)


def tensors(g, where, new, classic, prompt):
    """[(name, how finely)] as the base has them, with as many layers as this model"""
    given = [(t.name, t.tensor_type) for t in g.tensors if (prompt or not t.name.startswith("prompt.")) and (not t.name.startswith("vad.") or t.name in where)]
    if new[E + "conv_norm_type"] == "layer_norm":  # such a model keeps no running averages
        given = [(n, k) for n, k in given if ".conv.bn.running_" not in n]
    layer = [(n, k) for n, k in given if ".blocks.0." in n]
    plan = []
    for n, k in given:
        if ".blocks." not in n:
            plan.append((n, k))
        elif n == layer[0][0]:
            plan += [(m.replace(".blocks.0.", f".blocks.{i}."), kind) for i in range(new[E + "n_layers"]) for m, kind in layer]
    if classic:  # two steps of halving instead of three
        plan = [(n, k) for n, k in plan if not re.match(r"enc\.pre_encode\.conv\.[356]\.", n)]
    if not new[E + "use_bias"]:
        plan = [(n, k) for n, k in plan if not (n.endswith(".bias") and ".blocks." in n and n not in where)]
    return plan
