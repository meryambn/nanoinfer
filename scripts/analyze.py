"""Tables and figures for the nanoinfer paper from results/quality.jsonl (+ optional bench/compare files).

Every quantised run was evaluated on the same WikiText-2 chunks as the f32 reference, so effects are
paired per chunk: we bootstrap chunks (B=10000) for CIs on the perplexity ratio and on mean KL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLASSES = ["embed", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
# SmolLM2-135M: d=576, 30 layers, 9 heads / 3 KV heads (head 64), FFN 1536, vocab 49152, tied embeddings
PARAMS = {
    "embed": 49152 * 576,
    "attn_q": 30 * 576 * 576,
    "attn_k": 30 * 576 * 192,
    "attn_v": 30 * 576 * 192,
    "attn_output": 30 * 576 * 576,
    "ffn_gate": 30 * 576 * 1536,
    "ffn_up": 30 * 576 * 1536,
    "ffn_down": 30 * 1536 * 576,
}
TOTAL = sum(PARAMS.values())


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    seen, out = set(), []
    for r in rows:  # keep the last run of each plan
        key = r["plan"]
        if key in seen:
            out = [x for x in out if x["plan"] != key]
        seen.add(key)
        out.append(r)
    return out


def boot(x: np.ndarray, stat=np.mean, b: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    s = stat(x[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def summarize(rows: list[dict]) -> dict[str, dict]:
    ref = next(r for r in rows if r["plan"] == "f32")
    base = np.array(ref["chunk_nll"])
    out = {}
    for r in rows:
        nll = np.array(r["chunk_nll"])
        d = nll - base
        lo, hi = boot(d)
        kl = np.array(r.get("chunk_kl", [0.0] * len(d)))
        klo, khi = boot(kl) if r["plan"] != "f32" else (0.0, 0.0)
        out[r["plan"]] = {
            **r,
            "ppl_ratio": float(np.exp(d.mean())),
            "ppl_ratio_ci": (float(np.exp(lo)), float(np.exp(hi))),
            "kl": float(kl.mean()),
            "kl_ci": (klo, khi),
            "top1": r.get("top1", 1.0),
            "wins": int((d < 0).sum()),
            "n": len(d),
        }
    return out


def fmt_pct(x: float) -> str:
    return f"{100 * (x - 1):+.1f}"


def tex_table(path: Path, header: str, lines: list[str], cols: str) -> None:
    body = "\n".join(lines)
    path.write_text(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


def label(plan: str) -> str:
    return plan.replace("_", "\\_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="results/quality.jsonl")
    ap.add_argument("--bench", default="results/bench.jsonl")
    ap.add_argument("--compare", default="results/compare")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--figures", default="paper/figures")
    a = ap.parse_args()
    S = summarize(load(Path(a.quality)))
    T, F = Path(a.tables), Path(a.figures)
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    ref = S["f32"]
    print(f"f32 reference: ppl {ref['ppl']:.3f} over {ref['tokens_scored']} scored tokens ({ref['chunks']} chunks)")

    def row(p: str, name: str | None = None) -> str:
        s = S[p]
        lo, hi = s["ppl_ratio_ci"]
        return (
            f"{name or label(p)} & {s['bpw']:.2f} & {s['ppl']:.2f} & {fmt_pct(s['ppl_ratio'])} [{fmt_pct(lo)}, {fmt_pct(hi)}] & "
            f"{s['kl']:.4f} & {100 * s['top1']:.1f} \\\\"
        )

    hdr = "Plan & bits/w & PPL & $\\Delta$PPL \\% [95\\% CI] & KL & top-1 \\%"
    fmt_plans = [
        p
        for p in [
            "f32",
            "q8:g32",
            "q8:row",
            "q4:g32",
            "q4:g64",
            "q4:row",
            "q4c:g32",
            "q4c:g64",
            "q4c:row",
            "q4a:g32",
            "q4a:g64",
            "q4a:row",
        ]
        if p in S
    ]
    tex_table(T / "formats.tex", hdr, [row(p) for p in fmt_plans], "lrrrrr")
    act = [(p, p + ",a8") for p in ["q8:g32", "q4:g32", "q4a:g32"] if p + ",a8" in S and p in S]
    tex_table(
        T / "act8.tex",
        "Weights & W-only KL & W+A8 KL & W-only PPL & W+A8 PPL",
        [f"{label(w)} & {S[w]['kl']:.4f} & {S[x]['kl']:.4f} & {S[w]['ppl']:.2f} & {S[x]['ppl']:.2f} \\\\" for w, x in act],
        "lrrrr",
    )
    other = [
        p
        for p in [
            "f32,kv8",
            "q4c:g32,kv8",
            "q4c:g32",
            "q4c:g32,embed=q8",
            "q4c:g32,embed=q8,attn_v=q8,ffn_down=q8",
            "q4a:g32",
            "q4a:g32,embed=q8",
        ]
        if p in S
    ]
    tex_table(T / "mixed.tex", hdr, [row(p) for p in other], "lrrrrr")

    # ---- sensitivity: (a) only this class int4, rest f32; (b) everything int4 except this class
    full = S.get("q4:g32")
    sens = []
    for c in CLASSES:
        only, keep = S.get(f"f32,{c}=q4"), S.get(f"q4:g32,{c}=f32")
        if only and keep and full:
            sens.append(
                {
                    "cls": c,
                    "share": PARAMS[c] / TOTAL,
                    "only_kl": only["kl"],
                    "only_ci": only["kl_ci"],
                    "keep_kl": keep["kl"],
                    "recovered": 1 - keep["kl"] / full["kl"],
                }
            )
    if sens:
        tot_only = sum(s["only_kl"] for s in sens)
        lines = [
            f"{s['cls'].replace('_', chr(92) + '_')} & {100 * s['share']:.1f} & {s['only_kl']:.4f} & {100 * s['only_kl'] / tot_only:.0f} & "
            f"{s['keep_kl']:.4f} & {100 * s['recovered']:.0f} \\\\"
            for s in sens
        ]
        tex_table(
            T / "sensitivity.tex",
            "Tensor class & params \\% & KL (only it int4) & share of sum \\% & KL (all but it int4) & KL removed \\%",
            lines,
            "lrrrrr",
        )
        print(f"sum of single-class KLs {tot_only:.4f} vs all-int4 KL {full['kl']:.4f}")

    # ---- weight-space error vs output KL for the clipping search (from scripts/weight_error.py)
    we_path = T / "weight_error.json"
    if we_path.exists():
        we = json.load(open(we_path))
        cls_of = {"embed": "token_embd"}
        wlines = []
        for g in ["g32", "g64", "row"]:
            agg = {k: 0.0 for k in ("q4", "q4c", "q4_top", "q4c_top")}
            for c in CLASSES:
                e = we[f"{cls_of.get(c, c)}/{g}"]
                w = PARAMS[c] / TOTAL
                agg["q4"] += w * e["q4"]["rel_err"]
                agg["q4c"] += w * e["q4c"]["rel_err"]
                agg["q4_top"] += w * e["q4"]["rel_err_top1pct"]
                agg["q4c_top"] += w * e["q4c"]["rel_err_top1pct"]
            if f"q4:{g}" in S and f"q4c:{g}" in S:
                wlines.append(
                    f"{g} & {100 * agg['q4']:.2f} & {100 * agg['q4c']:.2f} & {100 * agg['q4_top']:.2f} & "
                    f"{100 * agg['q4c_top']:.2f} & {S[f'q4:{g}']['kl']:.3f} & {S[f'q4c:{g}']['kl']:.3f} \\\\"
                )
        tex_table(
            T / "clip.tex",
            "Group & \\multicolumn{2}{c}{rel. error \\%} & \\multicolumn{2}{c}{rel. error, top 1\\% \\%} & "
            "\\multicolumn{2}{c}{KL} \\\\\n & absmax & clip & absmax & clip & absmax & clip",
            wlines,
            "lrrrrrr",
        )

    # ---- parity with llama.cpp (same 64 chunks, same runner; results/compare from compare.yml)
    cmp_dir = Path(a.compare)
    if (cmp_dir / "ni-ppl.jsonl").exists():
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from parse_llamacpp import parse

        lc = {q["type"]: q for q in (parse(f) for f in sorted(cmp_dir.glob("lcpp-*.log")))}
        ni = {r["plan"]: r for r in (json.loads(x) for x in open(cmp_dir / "ni-ppl.jsonl"))}
        plines = [f"F16 / f32 & {lc['F16']['ppl']:.3f} & -- & -- & {ni['f32']['ppl']:.3f} & -- & -- \\\\"]
        for q, mine in [("Q8_0", "q8:g32,a8"), ("Q4_0", "q4:g32,a8"), ("Q4_1", "q4a:g32,a8")]:
            if q in lc and mine in ni:
                L, N = lc[q], ni[mine]
                plines.append(
                    f"{label(q)} / {label(mine)} & {L['ppl']:.3f} & {L['kl']:.4f} & {100 * L['top1']:.1f} & "
                    f"{N['ppl']:.3f} & {N['kl']:.4f} & {100 * N['top1']:.1f} \\\\"
                )
        tex_table(
            T / "parity.tex",
            "Format & \\multicolumn{3}{c}{llama.cpp} & \\multicolumn{3}{c}{nanoinfer} \\\\\n & PPL & KL & top-1 \\% & PPL & KL & top-1 \\%",
            plines,
            "lrrrrrr",
        )

    # ---- speed: local grid (results/bench.jsonl) and the cross-engine run on the CI runner
    if Path(a.bench).exists():
        B = [json.loads(x) for x in open(a.bench)]
        plans = list(dict.fromkeys(r["plan"] for r in B))
        ths = sorted({r["threads"] for r in B})
        slines = []
        for p in plans:
            cells = []
            for t in ths:
                r = next((x for x in B if x["plan"] == p and x["threads"] == t), None)
                cells.append(f"{r['pp_tps']:.0f} & {r['tg_tps']:.1f}" if r else "-- & --")
            mb = next(x["weight_mb"] for x in B if x["plan"] == p)
            slines.append(f"{label(p)} & {mb:.0f} & " + " & ".join(cells) + " \\\\")
        head = "Plan & MB & " + " & ".join(f"pp512 ({t}t) & tg128 ({t}t)" for t in ths)
        tex_table(T / "speed.tex", head, slines, "lr" + "rr" * len(ths))
    if (cmp_dir / "ni-bench.jsonl").exists() and (cmp_dir / "lcpp-bench.jsonl").exists():
        nib = [json.loads(x) for x in open(cmp_dir / "ni-bench.jsonl")]
        lcb = [json.loads(x) for x in open(cmp_dir / "lcpp-bench.jsonl")]

        def lc_tps(fmt: str, t: int, kind: str) -> float | None:
            for r in lcb:
                if fmt in r["model_filename"] and r["n_threads"] == t and (r["n_prompt"] > 0) == (kind == "pp"):
                    return r["avg_ts"]
            return None

        xl = []
        # nanoinfer: best of its weight-only and int8-activation kernels for each format and column
        pairs = [
            ("f16", "f32", ["f32"]),
            ("Q8_0", "q8:g32", ["q8:g32", "q8:g32,a8"]),
            ("Q4_0", "q4:g32", ["q4:g32", "q4:g32,a8"]),
            ("Q4_1", "q4a:g32", ["q4a:g32", "q4a:g32,a8"]),
        ]
        for fmt, name, cands in pairs:
            for t in sorted({r["threads"] for r in nib}):
                rs = [r for r in nib if r["plan"] in cands and r["threads"] == t]
                lp, lt = lc_tps(fmt, t, "pp"), lc_tps(fmt, t, "tg")
                if rs and lp and lt:
                    npp, ntg = max(r["pp_tps"] for r in rs), max(r["tg_tps"] for r in rs)
                    xl.append(f"{label(fmt)} / {label(name)} & {t} & {lp:.0f} & {npp:.0f} & {lt:.1f} & {ntg:.1f} \\\\")
        tex_table(
            T / "speed_vs_llamacpp.tex",
            "Format & thr. & pp512 llama.cpp & pp512 nanoinfer & tg128 llama.cpp & tg128 nanoinfer",
            xl,
            "lrrrrr",
        )

    json.dump(
        {k: {kk: vv for kk, vv in v.items() if not kk.startswith("chunk_")} for k, v in S.items()},
        open(T / "summary.json", "w"),
        indent=1,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # Figure 1: bits per weight vs KL for the format grid
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    colors = {"q8": "#4C72B0", "q4": "#DD8452", "q4c": "#55A868", "q4a": "#C44E52"}
    offs = {"q8": (4, 2), "q4": (-16, -10), "q4c": (4, 3), "q4a": (4, -10)}
    for p in fmt_plans[1:]:
        fam = p.split(":")[0]
        s = S[p]
        ax.errorbar(
            s["bpw"], s["kl"], yerr=[[s["kl"] - s["kl_ci"][0]], [s["kl_ci"][1] - s["kl"]]], fmt="o", color=colors[fam], ms=4
        )
        ax.annotate(
            p.split(":")[1], (s["bpw"], s["kl"]), textcoords="offset points", xytext=offs[fam], fontsize=7, color=colors[fam]
        )
    mixed = [m for m in ["q4c:g32,embed=q8", "q4c:g32,embed=q8,attn_v=q8,ffn_down=q8"] if m in S]
    for m in mixed:
        ax.plot(S[m]["bpw"], S[m]["kl"], "*", color="black", ms=8)
    for fam, c in colors.items():
        ax.plot([], [], "o", color=c, label=fam)
    if mixed:
        ax.plot([], [], "*", color="black", ms=8, label="mixed")
    ax.set_yscale("log")
    ax.set_xlabel("storage bits per weight (fp16 scales)")
    ax.set_ylabel("KL(f32 || quantised), nats/token")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(F / "bpw_kl.pdf")
    plt.close(fig)
    # Figure 2: sensitivity per tensor class
    if sens:
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        x = np.arange(len(sens))
        ax.bar(x - 0.2, [s["only_kl"] for s in sens], 0.4, label="only this class int4", color="#DD8452")
        ax.bar(x + 0.2, [s["share"] * full["kl"] for s in sens], 0.4, label="parameter share x all-int4 KL", color="#BBBBBB")
        ax.set_xticks(
            x, [s["cls"].replace("attn_output", "attn.out").replace("attn_", "").replace("ffn_", "ffn.") for s in sens], rotation=30
        )
        ax.set_ylabel("KL, nats/token")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(F / "sensitivity.pdf")
        plt.close(fig)
    for p in fmt_plans + other:
        s = S[p]
        print(
            f"{p:42s} bpw {s['bpw']:.2f} ppl {s['ppl']:7.3f} ({fmt_pct(s['ppl_ratio'])}%) KL {s['kl']:.4f} top1 {100 * s['top1']:.1f}"
        )
    for s in sens:
        print(
            f"  {s['cls']:12s} share {100 * s['share']:4.1f}%  only-int4 KL {s['only_kl']:.4f}  all-but-it KL {s['keep_kl']:.4f}  removed {100 * s['recovered']:.0f}%"
        )


if __name__ == "__main__":
    main()
