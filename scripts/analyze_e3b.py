"""E3b / E4b: the policy comparison and the efficiency replay over 18 cases, with bootstrap intervals.

    python scripts/analyze_e3b.py --table results/e4_table --policy results/e3b_policy --runs runs/e3 --out results/e3b_summary
Statistics are the pre-registered ones in experiments/protocol.md (Addendum 2): paired mean differences over cases with a
95% bootstrap CI (10,000 resamples over cases), and the summed runs-to-target reduction with the same bootstrap.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_e4 import BUDGET, SWEEP, TARGET, order, runs_to_target, table  # noqa: E402

RNG = np.random.default_rng(0)


def boot_mean(x, n=10000):
    x = np.asarray(x, float)
    m = RNG.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(lo, hi):
    return "better" if lo > 0 else "worse" if hi < 0 else "not distinguishable"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/e4_table")
    ap.add_argument("--policy", default="results/e3b_policy")
    ap.add_argument("--runs", default="runs/e3")
    ap.add_argument("--out", default="results/e3b_summary")
    a = ap.parse_args()
    acc, _ = table(a.table)
    ch = json.loads((Path(a.policy) / "policy_choices.json").read_text())
    cases = sorted(c for c in ch if c in acc)
    gains, per = {}, {}
    for c in cases:
        base = np.mean(acc[c]["baseline"])
        g = {arm: float(np.mean(v) - base) for arm, v in acc[c].items() if arm != "baseline"}
        gains[c] = g
        vlm_runs = ch[c].get("vlm_runs") or [ch[c]["vlm"]]
        vg = [g.get(r[0], 0.0) for r in vlm_runs]
        per[c] = {"fault": ch[c]["fault"], "rules": g.get(ch[c]["rules"][0], 0.0), "vlm": float(np.mean(vg)), "vlm_each": vg,
                  "fixed": g.get(ch[c]["fixed"][0], 0.0), "best": max(g.values()), "reachable": bool(max(g.values()) >= TARGET), "differ": float(np.mean([r != ch[c]["rules"] for r in vlm_runs]))}
    P = ("rules", "vlm", "fixed")
    res = {"n_cases": len(cases), "mean_gain": {p: boot_mean([per[c][p] for c in cases]) for p in P}, "pairs": {}}
    for x, y in (("vlm", "rules"), ("rules", "fixed"), ("vlm", "fixed")):
        m, lo, hi = boot_mean([per[c][x] - per[c][y] for c in cases])
        res["pairs"][f"{x}-{y}"] = {"mean": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi)}
    res["vlm_differs_from_rules"] = float(np.mean([per[c]["differ"] for c in cases]))
    res["by_fault"] = {f: {p: float(np.mean([per[c][p] for c in cases if per[c]["fault"] == f])) for p in P}
                       for f in sorted({per[c]["fault"] for c in cases})}
    # E4b: runs to target, summed over cases; copilot orders come from each policy's recommendations
    def N_of(seq, c):
        n = runs_to_target(seq, gains[c])
        return n if n is not None else BUDGET
    ns = {"sweep": [N_of(SWEEP, c) for c in cases]}
    ns["rules"] = [N_of(order(Path(a.runs) / c / "recs_rules.json", set(gains[c])), c) for c in cases]
    vl = []
    for c in cases:
        fs = sorted(Path(a.runs, c).glob("recs_vlm*.json"))
        vl.append(float(np.mean([N_of(order(f, set(gains[c])), c) for f in fs])))
    ns["vlm"] = vl
    res["e4"] = {"target": TARGET, "budget": BUDGET, "reachable_cases": int(sum(max(gains[c].values()) >= TARGET for c in cases))}
    for p in ("rules", "vlm"):
        s, k = np.array(ns["sweep"], float), np.array(ns[p], float)
        red = lambda i: 100 * (s[i].sum() - k[i].sum()) / s[i].sum()
        bs = [red(RNG.integers(0, len(cases), len(cases))) for _ in range(10000)]
        res["e4"][p] = {"N_sweep": float(s.sum()), "N_copilot": float(k.sum()), "reduction_pct": float(red(np.arange(len(cases)))),
                        "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                        "target_30_met": bool(red(np.arange(len(cases))) >= 30 and np.percentile(bs, 2.5) > 0)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"summary": res, "per_case": per, "N": dict(zip(cases, zip(*ns.values())))}, indent=1))
    md = [f"## E3b over {len(cases)} cases: mean dev gain (points) of the first action, 95% bootstrap CI", "",
          "| policy | mean gain | 95% CI |", "|---|---|---|"]
    md += [f"| {p} | {res['mean_gain'][p][0]:+.2f} | [{res['mean_gain'][p][1]:+.2f}, {res['mean_gain'][p][2]:+.2f}] |" for p in P]
    md += ["", "| paired difference | mean | 95% CI | reading |", "|---|---|---|---|"]
    md += [f"| {k} | {v['mean']:+.2f} | [{v['lo']:+.2f}, {v['hi']:+.2f}] | {v['verdict']} |" for k, v in res["pairs"].items()]
    md += [f"\nVLM chose a different first action than rules in {100 * res['vlm_differs_from_rules']:.0f}% of case-runs.", "",
           f"## E4b: runs until dev gain >= {TARGET} (budget {BUDGET}), {res['e4']['reachable_cases']} of {len(cases)} cases reachable", ""]
    for p in ("rules", "vlm"):
        e = res["e4"][p]
        md.append(f"- copilot ({p}): {e['N_copilot']:.1f} runs vs sweep {e['N_sweep']:.0f}: reduction {e['reduction_pct']:.0f}% "
                  f"[{e['lo']:.0f}%, {e['hi']:.0f}%]; 30% target met: {e['target_30_met']}")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
