"""Reversible MoE expert pruning for Qwen3-MoE checkpoints (GPTQ or float).

Keeps the K most used experts of every layer (usage counted on calibration
text by prune_eval.py), renumbers them 0..K-1, keeps the matching router rows
and sets config num_experts = K. top-k routing (8) and its renormalisation
(norm_topk_prob) then run over the kept experts: a token whose 8 experts were
all kept is computed exactly as by the full model.

Reversible: expert_map.json lists, per layer, the original id of every kept
expert. With --dropped DIR the removed experts (and their router rows) are
written there too, and `restore` rebuilds the original checkpoint bit for bit.
Without it, the original checkpoint plus expert_map.json is the restore path.

    python prune_experts.py prune SRC DST K COUNTS.npy [--dropped DIR]
    python prune_experts.py restore PRUNED DROPPED DST

COUNTS.npy: int array [layers, experts], routed tokens per expert.
"""
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

EXPERT = re.compile(r"^(model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$")
GATE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")
SHARD_BYTES = 2 << 30


def keep_sets(counts: np.ndarray, k: int) -> list[list[int]]:
    """Per layer, the k most used expert ids (ties: lower id), ascending."""
    out = []
    for row in counts:
        order = sorted(range(len(row)), key=lambda e: (-int(row[e]), e))
        out.append(sorted(order[:k]))
    return out


def coverage(counts: np.ndarray, keep: list[list[int]]) -> float:
    """Share of routed (token, expert) pairs that land on kept experts."""
    kept = sum(int(counts[l, ids].sum()) for l, ids in enumerate(keep))
    return kept / max(1, int(counts.sum()))


class ShardWriter:
    def __init__(self, dst, prefix="model"):
        self.dst, self.prefix = dst, prefix
        self.buf, self.size, self.n, self.weight_map = {}, 0, 0, {}

    def add(self, name, arr):
        self.buf[name] = np.ascontiguousarray(arr)
        self.size += arr.nbytes
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.n += 1
        fname = f"{self.prefix}-{self.n:05d}.safetensors"
        save_file(self.buf, os.path.join(self.dst, fname), metadata={"format": "pt"})
        for k in self.buf:
            self.weight_map[k] = fname
        self.buf, self.size = {}, 0

    def close(self):
        self.flush()
        total = sum(os.path.getsize(os.path.join(self.dst, f)) for f in set(self.weight_map.values()))
        json.dump({"metadata": {"total_size": total}, "weight_map": self.weight_map},
                  open(os.path.join(self.dst, f"{self.prefix}.safetensors.index.json"), "w"),
                  indent=1)
        return total


def _sources(src):
    files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    if not files:
        sys.exit(f"no safetensors in {src}")
    return files


def _copy_side_files(src, dst):
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isfile(p) and not f.endswith(".safetensors") and not f.endswith(".index.json"):
            shutil.copy2(p, os.path.join(dst, f))


def prune(src, dst, k, counts, dropped=None):
    cfg = json.load(open(os.path.join(src, "config.json")))
    n_layers, n_exp = cfg["num_hidden_layers"], cfg["num_experts"]
    if counts.shape != (n_layers, n_exp):
        sys.exit(f"counts shape {counts.shape} != ({n_layers}, {n_exp})")
    if not cfg["num_experts_per_tok"] <= k < n_exp:
        sys.exit(f"K={k} must be in [{cfg['num_experts_per_tok']}, {n_exp})")
    keep = keep_sets(counts, k)
    new_id = [{e: i for i, e in enumerate(ids)} for ids in keep]
    os.makedirs(dst, exist_ok=True)
    out = ShardWriter(dst)
    drop = None
    if dropped:
        os.makedirs(dropped, exist_ok=True)
        drop = ShardWriter(dropped, "dropped")
    for path in _sources(src):
        with safe_open(path, "np") as f:
            for name in f.keys():
                m = EXPERT.match(name)
                if m:
                    layer, e = int(m.group(2)), int(m.group(3))
                    if e in new_id[layer]:
                        out.add(f"{m.group(1)}{new_id[layer][e]}{m.group(4)}", f.get_tensor(name))
                    elif drop:
                        drop.add(name, f.get_tensor(name))
                    continue
                g = GATE.match(name)
                if g:
                    layer = int(g.group(1))
                    w = f.get_tensor(name)
                    out.add(name, w[keep[layer]])
                    if drop:
                        gone = [e for e in range(n_exp) if e not in new_id[layer]]
                        drop.add(name, w[gone])
                    continue
                out.add(name, f.get_tensor(name))
    total = out.close()
    _copy_side_files(src, dst)
    cfg["num_experts"] = k
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    emap = {"original_num_experts": n_exp, "kept": keep,
            "calibration_coverage": round(coverage(counts, keep), 5)}
    json.dump(emap, open(os.path.join(dst, "expert_map.json"), "w"))
    if drop:
        drop.close()
        json.dump(emap, open(os.path.join(dropped, "expert_map.json"), "w"))
    return {"k": k, "bytes": total, "coverage": emap["calibration_coverage"]}


def restore(pruned, dropped, dst):
    emap = json.load(open(os.path.join(pruned, "expert_map.json")))
    n_exp, keep = emap["original_num_experts"], emap["kept"]
    gates_kept, gates_gone = {}, {}
    os.makedirs(dst, exist_ok=True)
    out = ShardWriter(dst)
    for path in _sources(pruned):
        with safe_open(path, "np") as f:
            for name in f.keys():
                m = EXPERT.match(name)
                if m:
                    layer = int(m.group(2))
                    orig = keep[layer][int(m.group(3))]
                    out.add(f"{m.group(1)}{orig}{m.group(4)}", f.get_tensor(name))
                elif GATE.match(name):
                    gates_kept[name] = f.get_tensor(name)
                else:
                    out.add(name, f.get_tensor(name))
    for path in _sources(dropped):
        with safe_open(path, "np") as f:
            for name in f.keys():
                if GATE.match(name):
                    gates_gone[name] = f.get_tensor(name)
                else:
                    out.add(name, f.get_tensor(name))
    for name, kept_rows in gates_kept.items():
        layer = int(GATE.match(name).group(1))
        gone = [e for e in range(n_exp) if e not in keep[layer]]
        full = np.empty((n_exp, kept_rows.shape[1]), dtype=kept_rows.dtype)
        full[keep[layer]] = kept_rows
        full[gone] = gates_gone[name]
        out.add(name, full)
    out.close()
    _copy_side_files(pruned, dst)
    os.remove(os.path.join(dst, "expert_map.json"))
    cfg = json.load(open(os.path.join(pruned, "config.json")))
    cfg["num_experts"] = n_exp
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "prune":
        dropped = None
        if "--dropped" in args:
            i = args.index("--dropped")
            dropped = args[i + 1]
            del args[i:i + 2]
        src, dst, k, counts = args
        print(json.dumps(prune(src, dst, int(k), np.load(counts), dropped)))
    elif cmd == "restore":
        restore(*args)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
