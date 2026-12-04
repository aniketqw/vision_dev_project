"""Summarise E1 (attribution) from result.json files: mean +- std per arm and the paired decomposition per model.

    python scripts/analyze_e1.py results/e1_attribution          # writes summary.json and summary.md next to the runs
Accuracies are CIFAR-10 TEST accuracy scored once per run (dev accuracy is reported alongside). Differences are paired
by seed. With few seeds the standard deviation is itself uncertain: read these as screening results.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ["a0_orig_3ep", "a1_orig_15ep_const", "a2_orig_15ep_cosine", "a3_wide_cosine", "a4_bn_cosine", "a5_wide_bn_cosine"]
LABEL = {"a0_orig_3ep": "original, 3 epochs", "a1_orig_15ep_const": "original, 15 epochs, constant LR",
         "a2_orig_15ep_cosine": "original, 15 epochs, cosine", "a3_wide_cosine": "widened 2x, cosine",
         "a4_bn_cosine": "BatchNorm only, cosine", "a5_wide_bn_cosine": "widened 2x + BatchNorm, cosine"}
STEPS = [("duration (a1 - a0)", "a1_orig_15ep_const", "a0_orig_3ep"), ("schedule (a2 - a1)", "a2_orig_15ep_cosine", "a1_orig_15ep_const"),
         ("widening (a3 - a2)", "a3_wide_cosine", "a2_orig_15ep_cosine"), ("BatchNorm (a4 - a2)", "a4_bn_cosine", "a2_orig_15ep_cosine"),
         ("widening + BatchNorm (a5 - a2)", "a5_wide_bn_cosine", "a2_orig_15ep_cosine"),
         ("everything (a5 - a0)", "a5_wide_bn_cosine", "a0_orig_3ep")]


def load(root: Path):
    res = {}
    for f in root.glob("*/*/seed*/result.json"):
        m, arm, seed = f.parts[-4], f.parts[-3], int(f.parts[-2][4:])
        res.setdefault(m, {}).setdefault(arm, {})[seed] = json.loads(f.read_text())
    return res


def ms(x):
    x = np.array(x) * 100
    return f"{x.mean():.2f} ± {x.std(ddof=1) if len(x) > 1 else float('nan'):.2f}"


def main(root):
    root = Path(root)
    res, out, md = load(root), {}, []
    for m, arms in sorted(res.items()):
        md += [f"## {m}", "", "| arm | seeds | params | test accuracy (%) | dev accuracy (%) | train s/run |", "|---|---|---|---|---|---|"]
        out[m] = {"arms": {}, "steps": {}}
        for a in ARMS:
            if a not in arms:
                continue
            rs = [arms[a][s] for s in sorted(arms[a])]
            te, dv = [r["test_accuracy"] for r in rs], [r["dev_accuracy"] for r in rs]
            out[m]["arms"][a] = {"n": len(rs), "test": te, "dev": dv, "params": rs[0]["params"],
                                 "test_mean": float(np.mean(te)), "test_std": float(np.std(te, ddof=1)) if len(te) > 1 else None}
            md.append(f"| {LABEL[a]} | {len(rs)} | {rs[0]['params']:,} | {ms(te)} | {ms(dv)} | {np.mean([r['train_seconds'] for r in rs]):.0f} |")
        md += ["", "Paired differences in test accuracy (points, same seed in both arms):", "", "| step | n | mean ± std | per seed |", "|---|---|---|---|"]
        for name, hi, lo in STEPS:
            seeds = sorted(set(arms.get(hi, {})) & set(arms.get(lo, {})))
            if not seeds:
                continue
            d = [(arms[hi][s]["test_accuracy"] - arms[lo][s]["test_accuracy"]) * 100 for s in seeds]
            out[m]["steps"][name] = {"seeds": seeds, "diff_points": d, "mean": float(np.mean(d)),
                                     "std": float(np.std(d, ddof=1)) if len(d) > 1 else None}
            md.append(f"| {name} | {len(d)} | {np.mean(d):+.2f} ± {np.std(d, ddof=1) if len(d) > 1 else float('nan'):.2f} | "
                      + ", ".join(f"{x:+.2f}" for x in d) + " |")
        md.append("")
    (root / "summary.json").write_text(json.dumps(out, indent=1))
    (root / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/e1_attribution")
