"""Imagenette-128 study: policy comparison (H1, H2) and efficiency, with bootstrap intervals (experiments/protocol.md, Addendum 3).

    python scripts/analyze_in.py --table results/in_table --policy results/in_policy --runs results/in_policy --out results/in_summary
Cases are the instances in policy_choices.json. Statistics: paired mean differences in first-choice dev gain, 95% bootstrap CI
over cases (10,000 resamples), overall and for the visual-fault cases and the others separately; runs-to-target with the
primary fixed sweep order and as the mean over 1,000 random sweep orders.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_e4 import table  # noqa: E402
from in_cases import VISUAL  # noqa: E402

SWEEP = ["none-crop-flip-aug", "none-label-smoothing", "none-train-longer-cosine", "none-bn-wider-cnn", "none-random-erasing-aug",
         "none-brightness-jitter-aug", "none-colorjitter-gray-aug", "blur-gaussian-aug-torchvision", "noise-gaussian-aug",
         "jpeg-pil-roundtrip-aug", "pixelate-downscale-aug"]
TARGET, BUDGET = 2.0, 11
POLICIES = ("rules", "rules_stats", "vlm", "fixed")
RNG = np.random.default_rng(0)


def boot(x, n=10000):
    x = np.asarray(x, float)
    m = RNG.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(lo, hi):
    return "better" if lo > 0 else "worse" if hi < 0 else "not distinguishable"


def order(recs_file, arms):
    d = json.loads(Path(recs_file).read_text())
    ids = [r.get("card_id") for r in d.get("recommendations", [])] + [c["id"] for cs in d.get("fix_cards", {}).values() for c in cs] + SWEEP
    out = []
    for i in ids:
        if i in arms and i not in out:
            out.append(i)
    return out


def n_to_target(seq, gain):
    for n, arm in enumerate(seq[:BUDGET], 1):
        if gain[arm] >= TARGET:
            return n
    return BUDGET


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/in_table")
    ap.add_argument("--policy", default="results/in_policy")
    ap.add_argument("--runs", default="results/in_policy")
    ap.add_argument("--out", default="results/in_summary")
    a = ap.parse_args()
    acc, _ = table(a.table)
    ch = json.loads((Path(a.policy) / "policy_choices.json").read_text())
    cases = sorted(c for c in ch if c in acc)
    gains, per = {}, {}
    for c in cases:
        base = np.mean(acc[c]["baseline"])
        g = {arm: float(np.mean(v) - base) for arm, v in acc[c].items() if arm != "baseline"}
        gains[c] = g
        runs = ch[c].get("vlm_runs") or [ch[c]["vlm"]]
        base_case = c.rsplit("_r", 1)[0] if "_r" in c and c.rsplit("_r", 1)[1].isdigit() else c
        per[c] = {"fault": ch[c]["fault"], "visual": base_case in VISUAL, "baseline_dev": float(base),
                  "rules": g.get(ch[c]["rules"][0], 0.0), "rules_stats": g.get(ch[c]["rules_stats"][0], 0.0),
                  "vlm": float(np.mean([g.get(r[0], 0.0) for r in runs])), "vlm_each": [g.get(r[0], 0.0) for r in runs],
                  "fixed": g.get(ch[c]["fixed"][0], 0.0), "best": max(g.values()), "best_arm": max(g, key=g.get),
                  "reachable": bool(max(g.values()) >= TARGET), "differ": float(np.mean([r != ch[c]["rules"] for r in runs]))}
    subsets = {"all": cases, "visual": [c for c in cases if per[c]["visual"]], "other": [c for c in cases if not per[c]["visual"]]}
    res = {"n_cases": len(cases), "subsets": {k: len(v) for k, v in subsets.items()}, "mean_gain": {}, "pairs": {}}
    for s, cs in subsets.items():
        if not cs:
            continue
        res["mean_gain"][s] = {p: boot([per[c][p] for c in cs]) for p in POLICIES}
        res["pairs"][s] = {}
        for x, y in (("vlm", "rules"), ("vlm", "rules_stats"), ("rules", "fixed"), ("vlm", "fixed"), ("rules_stats", "rules")):
            m, lo, hi = boot([per[c][x] - per[c][y] for c in cs])
            res["pairs"][s][f"{x}-{y}"] = {"mean": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi)}
    res["by_fault"] = {f: {p: float(np.mean([per[c][p] for c in cases if per[c]["fault"] == f])) for p in POLICIES + ("best",)}
                       for f in sorted({per[c]["fault"] for c in cases})}
    # E4: runs to target
    N = {"sweep": [n_to_target(SWEEP, gains[c]) for c in cases]}
    N["sweep_random"] = [float(np.mean([n_to_target(list(RNG.permutation(SWEEP)), gains[c]) for _ in range(1000)])) for c in cases]
    N["rules"] = [n_to_target(order(Path(a.runs) / c / "recs_rules.json", set(gains[c])), gains[c]) for c in cases]
    N["vlm"] = [float(np.mean([n_to_target(order(f, set(gains[c])), gains[c]) for f in sorted((Path(a.runs) / c).glob("recs_vlm*.json"))])) for c in cases]
    res["e4"] = {"target": TARGET, "budget": BUDGET, "reachable_cases": int(sum(per[c]["reachable"] for c in cases))}
    for s, cs in subsets.items():
        if not cs:
            continue
        idx = np.array([cases.index(c) for c in cs])
        res["e4"][s] = {}
        for base_k in ("sweep", "sweep_random"):
            for p in ("rules", "vlm"):
                sw, cp = np.array(N[base_k], float)[idx], np.array(N[p], float)[idx]
                red = lambda i: 100 * (sw[i].sum() - cp[i].sum()) / sw[i].sum()
                bs = [red(RNG.integers(0, len(cs), len(cs))) for _ in range(10000)]
                res["e4"][s][f"{p}_vs_{base_k}"] = {"N_base": float(sw.sum()), "N_copilot": float(cp.sum()), "reduction_pct": float(red(np.arange(len(cs)))),
                                                    "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"summary": res, "per_case": per, "N": dict(zip(cases, zip(*N.values()))), "N_keys": list(N)}, indent=1))
    md = [f"## Imagenette-128: {len(cases)} cases ({res['subsets']['visual']} visual-fault, {res['subsets']['other']} other)", ""]
    for s in subsets:
        if s not in res["mean_gain"]:
            continue
        md += [f"### {s} cases: mean first-choice dev gain (points), 95% bootstrap CI", "", "| policy | mean | 95% CI |", "|---|---|---|"]
        md += [f"| {p} | {v[0]:+.2f} | [{v[1]:+.2f}, {v[2]:+.2f}] |" for p, v in res["mean_gain"][s].items()]
        md += ["", "| paired difference | mean | 95% CI | reading |", "|---|---|---|---|"]
        md += [f"| {k} | {v['mean']:+.2f} | [{v['lo']:+.2f}, {v['hi']:+.2f}] | {v['verdict']} |" for k, v in res["pairs"][s].items()]
        md.append("")
    md += [f"### runs until dev gain >= {TARGET} (budget {BUDGET}); {res['e4']['reachable_cases']} of {len(cases)} cases reachable", ""]
    for s in subsets:
        for k, v in res["e4"].get(s, {}).items() if isinstance(res["e4"].get(s), dict) else []:
            md.append(f"- {s}, {k}: {v['N_copilot']:.1f} vs {v['N_base']:.1f} runs: reduction {v['reduction_pct']:.0f}% [{v['lo']:.0f}%, {v['hi']:.0f}%]")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
