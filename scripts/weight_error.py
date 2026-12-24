"""Weight-space error of absmax int4 (q4) vs the clipping search (q4c), per tensor class and group size.

Re-implements the two group quantisers of include/nanoinfer/quant.hpp in numpy and reports, over all
layers of each class: the relative squared error of the whole tensor and of its largest-magnitude 1%
of weights. Used to explain why the MSE-optimal clip lowers weight error but raises output KL.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from gguf import GGUFReader

CLASSES = ["token_embd", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]


def q4(w: np.ndarray, clip: bool) -> np.ndarray:
    """w: (groups, g) -> dequantised weights, as quantize_q4_group."""
    idx = np.abs(w).argmax(1)
    m = w[np.arange(len(w)), idx]
    m = np.where(m == 0, 1e-30, m)
    s0 = m / -8.0

    def quant(sc):
        q = np.clip(np.rint(w / sc[:, None]), -8, 7)
        return q, ((w - sc[:, None] * q) ** 2).sum(1)

    q_best, best = quant(s0)
    s_best = s0.copy()
    if clip:
        for k in range(1, 13):
            q, _ = quant(s0 * (1 - 0.03 * k))
            den = (q * q).sum(1)
            ls = np.where(den > 0, (w * q).sum(1) / np.maximum(den, 1e-30), s0)
            err = ((w - ls[:, None] * q) ** 2).sum(1)
            better = err < best
            best = np.where(better, err, best)
            s_best = np.where(better, ls, s_best)
            q_best = np.where(better[:, None], q, q_best)
    return s_best[:, None] * q_best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="paper/tables/weight_error.json")
    a = ap.parse_args()
    reader = GGUFReader(a.model)
    tensors: dict[str, list[np.ndarray]] = {c: [] for c in CLASSES}
    for t in reader.tensors:
        for c in CLASSES:
            if t.name.startswith(c) or f".{c}." in t.name:
                arr = np.asarray(t.data, dtype=np.float32)
                cols = int(t.shape[0])  # ne[0]: the input dimension, contiguous
                tensors[c].append(arr.reshape(-1, cols))
    res = {}
    for c, mats in tensors.items():
        if not mats:
            continue
        for gname in ["g32", "g64", "row"]:
            tot = {"q4": [0.0, 0.0], "q4c": [0.0, 0.0]}
            norm = [0.0, 0.0]
            for w in mats:
                g = w.shape[1] if gname == "row" else int(gname[1:])
                flat = w.reshape(-1, g).astype(np.float64)
                thr = np.quantile(np.abs(flat), 0.99)
                big = np.abs(flat) >= thr
                norm[0] += (flat**2).sum()
                norm[1] += (flat[big] ** 2).sum()
                for name, clip in (("q4", False), ("q4c", True)):
                    e = (flat - q4(flat, clip)) ** 2
                    tot[name][0] += e.sum()
                    tot[name][1] += e[big].sum()
            res[f"{c}/{gname}"] = {name: {"rel_err": v[0] / norm[0], "rel_err_top1pct": v[1] / norm[1]} for name, v in tot.items()}
            r = res[f"{c}/{gname}"]
            print(
                f"{c:12s} {gname:4s} rel.err q4 {r['q4']['rel_err']:.4f} q4c {r['q4c']['rel_err']:.4f} | "
                f"top-1% q4 {r['q4']['rel_err_top1pct']:.4f} q4c {r['q4c']['rel_err_top1pct']:.4f}"
            )
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
