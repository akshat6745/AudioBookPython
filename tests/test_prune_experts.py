"""Reversible expert pruning (scripts/ai_eval/kaggle/prune_experts.py)."""
import glob
import json
import os
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ai_eval", "kaggle"))
import prune_experts as pe  # noqa: E402

LAYERS, EXPERTS, TOPK, HIDDEN = 3, 16, 4, 8


def make_model(path, rng):
    os.makedirs(path)
    tensors = {"model.embed_tokens.weight": rng.standard_normal((10, HIDDEN)).astype(np.float16),
               "lm_head.weight": rng.standard_normal((10, HIDDEN)).astype(np.float16)}
    for l in range(LAYERS):
        tensors[f"model.layers.{l}.mlp.gate.weight"] = (
            rng.standard_normal((EXPERTS, HIDDEN)).astype(np.float16))
        tensors[f"model.layers.{l}.self_attn.q_proj.qweight"] = (
            rng.integers(-2**31, 2**31 - 1, (HIDDEN, HIDDEN), dtype=np.int32))
        for e in range(EXPERTS):
            for p in ("gate_proj", "up_proj", "down_proj"):
                base = f"model.layers.{l}.mlp.experts.{e}.{p}"
                tensors[f"{base}.qweight"] = rng.integers(-2**31, 2**31 - 1, (2, 6), dtype=np.int32)
                tensors[f"{base}.scales"] = rng.standard_normal((1, 6)).astype(np.float16)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    json.dump({"num_hidden_layers": LAYERS, "num_experts": EXPERTS,
               "num_experts_per_tok": TOPK, "norm_topk_prob": True},
              open(os.path.join(path, "config.json"), "w"))
    open(os.path.join(path, "tokenizer.json"), "w").write("{}")
    return tensors


def load_all(path):
    out = {}
    for f in glob.glob(os.path.join(path, "*.safetensors")):
        with safe_open(f, "np") as h:
            for k in h.keys():
                out[k] = h.get_tensor(k)
    return out


def route(gate_w, x, k):
    logits = x @ gate_w.astype(np.float32).T
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p)[:k]
    return top, p[top] / p[top].sum()


def test_prune_keeps_top_experts_and_restores_exactly(tmp_path):
    rng = np.random.default_rng(0)
    src, dst, dropped, back = (str(tmp_path / n) for n in ("src", "dst", "drop", "back"))
    orig = make_model(src, rng)
    counts = rng.integers(0, 1000, (LAYERS, EXPERTS))
    pe.SHARD_BYTES = 4096  # several shards, like the real model
    info = pe.prune(src, dst, 10, counts, dropped)

    cfg = json.load(open(os.path.join(dst, "config.json")))
    emap = json.load(open(os.path.join(dst, "expert_map.json")))
    assert cfg["num_experts"] == 10 and emap["original_num_experts"] == EXPERTS
    assert info["coverage"] == round(pe.coverage(counts, emap["kept"]), 5)
    assert os.path.exists(os.path.join(dst, "tokenizer.json"))
    assert len(glob.glob(os.path.join(dst, "*.safetensors"))) > 1
    idx = json.load(open(os.path.join(dst, "model.safetensors.index.json")))
    pruned = load_all(dst)
    assert set(idx["weight_map"]) == set(pruned)

    for l in range(LAYERS):
        kept = emap["kept"][l]
        assert kept == sorted(sorted(range(EXPERTS), key=lambda e: (-counts[l, e], e))[:10])
        assert not any(f"layers.{l}.mlp.experts.{i}." in k for k in pruned for i in range(10, 16))
        for new, old in enumerate(kept):
            np.testing.assert_array_equal(
                pruned[f"model.layers.{l}.mlp.experts.{new}.up_proj.qweight"],
                orig[f"model.layers.{l}.mlp.experts.{old}.up_proj.qweight"])
        gate = pruned[f"model.layers.{l}.mlp.gate.weight"]
        np.testing.assert_array_equal(gate, orig[f"model.layers.{l}.mlp.gate.weight"][kept])

        # A token whose top-k experts were all kept routes exactly as before.
        for _ in range(200):
            x = rng.standard_normal(HIDDEN).astype(np.float32)
            top, w = route(orig[f"model.layers.{l}.mlp.gate.weight"], x, TOPK)
            if set(top) <= set(kept):
                ptop, pw = route(gate, x, TOPK)
                assert [kept[i] for i in ptop] == list(top)
                np.testing.assert_allclose(pw, w, rtol=1e-5)

    pe.restore(dst, dropped, back)
    restored = load_all(back)
    assert set(restored) == set(orig)
    for k, v in orig.items():
        assert restored[k].dtype == v.dtype
        np.testing.assert_array_equal(restored[k], v)
    assert json.load(open(os.path.join(back, "config.json")))["num_experts"] == EXPERTS
    assert not os.path.exists(os.path.join(back, "expert_map.json"))


def test_keep_sets_ties_and_coverage():
    counts = np.array([[5, 5, 1, 9], [0, 0, 0, 0]])
    keep = pe.keep_sets(counts, 2)
    assert keep == [[0, 3], [0, 1]]
    assert pe.coverage(counts, keep) == 14 / 20
