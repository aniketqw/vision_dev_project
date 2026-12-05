"""E3 outcome and E4 efficiency, replayed over the trained outcome table (see experiments/protocol.md).

    python scripts/analyze_e4.py --table results/e4_table --policy results/e3_policy --runs runs/e3 --out results/e4_summary
"""
import argparse
import json
from pathlib import Path

import numpy as np

SWEEP = ["none-crop-flip-aug", "none-label-smoothing", "none-train-longer-cosine", "none-bn-wider-cnn",
         "blur-gaussian-aug-torchvision", "noise-gaussian-aug", "jpeg-pil-roundtrip-aug", "pixelate-downscale-aug"]
TARGET, BUDGET = 2.0, 8


def table(root):
    acc, secs = {}, {}
    for f in Path(root).glob("*/*/seed*/result.json"):
        case, arm = f.parts[-4], f.parts[-3]
        r = json.loads(f.read_text())
        acc.setdefault(case, {}).setdefault(arm, []).append(100 * r["dev_accuracy"])
        secs.setdefault(case, {}).setdefault(arm, []).append(r["train_seconds"])
    return acc, secs


def order(recs_file, executable):
    d = json.loads(Path(recs_file).read_text())
    ids = [r.get("card_id") for r in d.get("recommendations", [])]
    ids += [c["id"] for cs in d.get("fix_cards", {}).values() for c in cs]
    ids += SWEEP
    out = []
    for i in ids:
        if i in executable and i not in out:
            out.append(i)
    return out


def runs_to_target(seq, gain, target=TARGET):
    for n, arm in enumerate(seq[:BUDGET], 1):
        if gain[arm] >= target:
            return n
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/e4_table")
    ap.add_argument("--policy", default="results/e3_policy")
    ap.add_argument("--runs", default="runs/e3")
    ap.add_argument("--out", default="results/e4_summary")
    a = ap.parse_args()
    acc, secs = table(a.table)
    choices = json.loads((Path(a.policy) / "policy_choices.json").read_text())
    rows, e3 = {}, {}
    for case in sorted(acc):
        base = np.mean(acc[case]["baseline"])
        gain = {arm: float(np.mean(v) - base) for arm, v in acc[case].items() if arm != "baseline"}
        e3[case] = {"baseline_dev": base, "best_arm": max(gain, key=gain.get), "best_gain": max(gain.values()),
                    **{p: {"action": choices[case][p][0], "gain": gain.get(choices[case][p][0])} for p in ("rules", "vlm", "fixed")}}
        seqs = {"sweep": SWEEP, **{p: order(Path(a.runs) / case / f"recs_{p}.json", set(gain)) for p in ("rules", "vlm")}}
        rows[case] = {k: {"order": s, "N": runs_to_target(s, gain)} for k, s in seqs.items()}
        rows[case]["reachable"] = max(gain.values()) >= TARGET
    md = ["## E3: dev gain (points) of the first action each policy chose", "",
          "| case | rules | VLM | fixed | best card in library |", "|---|---|---|---|---|"]
    for c, r in e3.items():
        md.append(f"| {c} | {r['rules']['action']} ({r['rules']['gain']:+.2f}) | {r['vlm']['action']} ({r['vlm']['gain']:+.2f}) | "
                  f"{r['fixed']['action']} ({r['fixed']['gain']:+.2f}) | {r['best_arm']} ({r['best_gain']:+.2f}) |")
    for p in ("rules", "vlm", "fixed"):
        md.append(f"\nmean first-choice gain, {p}: {np.mean([r[p]['gain'] for r in e3.values()]):+.2f}")
    md += ["", f"## E4: training runs until dev gain >= {TARGET} points (budget {BUDGET}; '-' = not reached)", "",
           "| case | reachable | sweep | copilot (rules) | copilot (VLM) |", "|---|---|---|---|---|"]
    f = lambda n: "-" if n is None else str(n)
    for c, r in rows.items():
        md.append(f"| {c} | {r['reachable']} | {f(r['sweep']['N'])} | {f(r['rules']['N'])} | {f(r['vlm']['N'])} |")
    summ = {}
    for p in ("rules", "vlm"):
        n = lambda k: sum(rows[c][k]["N"] or BUDGET for c in rows)
        fail = lambda k: sum(rows[c][k]["N"] is None for c in rows)
        summ[p] = {"N_sweep": n("sweep"), "N_copilot": n(p), "failed_sweep": fail("sweep"), "failed_copilot": fail(p),
                   "reduction_pct": 100 * (n("sweep") - n(p)) / n("sweep")}
        md.append(f"\n{p} copilot: {summ[p]['N_copilot']} runs vs sweep {summ[p]['N_sweep']} (failures counted at the budget): "
                  f"reduction {summ[p]['reduction_pct']:.0f}% (target in the original plan: 30%)")
    sec = {c: float(np.mean([np.mean(v) for v in secs[c].values()])) for c in secs}
    md.append(f"\nmean training time per run: {np.mean(list(sec.values())):.0f} s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"e3": e3, "e4": rows, "reduction": summ, "target": TARGET, "budget": BUDGET}, indent=1))
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
