"""Turn llama-perplexity logs (results/lcpp-*.log) into JSON lines: ppl, KLD and same-top-p."""

import json
import re
import sys
from pathlib import Path


def parse(path: Path) -> dict:
    t = path.read_text(encoding="utf-8", errors="replace")
    out = {"type": path.stem.replace("lcpp-", "")}
    if m := re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", t):
        out["ppl"], out["ppl_se"] = float(m.group(1)), float(m.group(2))
    if m := re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", t):
        out["ppl"] = float(m.group(1))
    if m := re.search(r"Mean\s+KLD:\s*([\d.]+)\s*\S+\s*([\d.]+)", t):
        out["kl"], out["kl_se"] = float(m.group(1)), float(m.group(2))
    if m := re.search(r"Same top p:\s*([\d.]+)\s*\S+\s*([\d.]+)", t):
        out["top1"] = float(m.group(1)) / 100.0
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for p in sorted(d.glob("lcpp-*.log")):
        print(json.dumps(parse(p)))
