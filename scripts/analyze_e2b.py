"""E2b: choose the blur-repair arm on the DEV set only, then report that arm on the test set (pre-registered, Addendum 2).

    python scripts/analyze_e2b.py results/e2b_repair [model]
Selection: among arms whose mean clean dev loss is <= 0.5 point, the one with the highest mean dev gain on the blurred dev
set. If none qualifies, "no arm qualified" is reported. Success on test: >= +10.0 points on the blurred test set and <= 0.5
point loss on clean test images (mean over paired seeds).
"""
import json
import sys
from pathlib import Path

import numpy as np

GAIN_MIN, CLEAN_LOSS_MAX = 10.0, 0.5
KIND = "blur"


def tgt(acc):
    return 100 * np.mean([acc[f"{KIND}{s}"] for s in range(1, 6)])


def load(d, arm, name):
    return {int(f.parent.name[4:]): json.loads(f.read_text())["accuracy"] for f in (d / arm).glob(f"seed*/{name}")}


def main(root, model="simplecnn"):
    d = Path(root) / model
    arms = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name != "baseline")
    bd, bt = load(d, "baseline", "dev_robust.json"), load(d, "baseline", "robust.json")
    rows = {}
    for arm in arms:
        rd, rt = load(d, arm, "dev_robust.json"), load(d, arm, "robust.json")
        seeds = sorted(set(bd) & set(rd) & set(bt) & set(rt))
        if not seeds:
            continue
        rows[arm] = {"seeds": seeds,
                     "dev_gain": float(np.mean([tgt(rd[s]) - tgt(bd[s]) for s in seeds])),
                     "dev_clean": float(np.mean([100 * (rd[s]["clean"] - bd[s]["clean"]) for s in seeds])),
                     "test_gain": [tgt(rt[s]) - tgt(bt[s]) for s in seeds],
                     "test_clean": [100 * (rt[s]["clean"] - bt[s]["clean"]) for s in seeds]}
    ok = {a: r for a, r in rows.items() if -r["dev_clean"] <= CLEAN_LOSS_MAX}
    chosen = max(ok, key=lambda a: ok[a]["dev_gain"]) if ok else None
    md = ["| arm | dev blur gain | dev clean change | test blur gain | test clean change |", "|---|---|---|---|---|"]
    for a, r in rows.items():
        md.append(f"| {a}{' (chosen)' if a == chosen else ''} | {r['dev_gain']:+.2f} | {r['dev_clean']:+.2f} | "
                  f"{np.mean(r['test_gain']):+.2f} | {np.mean(r['test_clean']):+.2f} |")
    res = {"chosen": chosen, "rows": rows}
    if chosen is None:
        md.append("\nNo arm qualified: every arm loses more than 0.5 point of clean dev accuracy.")
    else:
        r = rows[chosen]
        g, c = float(np.mean(r["test_gain"])), float(np.mean(r["test_clean"]))
        res["criterion_met"] = bool(g >= GAIN_MIN and -c <= CLEAN_LOSS_MAX)
        md.append(f"\nChosen on dev: {chosen}. Test: blur gain {g:+.2f} (needs >= {GAIN_MIN}), clean change {c:+.2f} "
                  f"(needs >= {-CLEAN_LOSS_MAX}): **{'MET' if res['criterion_met'] else 'NOT MET'}**.")
    (Path(root) / "summary.json").write_text(json.dumps(res, indent=1))
    (Path(root) / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "simplecnn")
