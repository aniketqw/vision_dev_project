"""E8a: do the cheap probe scores track the real gain of each card?  (exploratory: the 36 cases' outcomes were already seen)

    python scripts/analyze_probes.py
Pooled and per-card Spearman correlation between probe score and measured dev gain, and the first choice of 'exhaustive
measurement' (P3: the card with the highest probe score) against rules and the best card.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_in import boot, table, verdict  # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else float("nan")


DATA = {"imagenette": ("results/in_table", "results/in_policy", "runs/in"),
        "cifar": ("results/e4_table", "results/e3b_policy", "runs/e3")}

if __name__ == "__main__":
    rows, choices, out = [], [], {"datasets": {}}
    for ds, (tab, pol, _) in DATA.items():
        acc, _ = table(tab)
        ch = json.loads((Path(pol) / "policy_choices.json").read_text())
        for f in sorted(Path(f"results/probes/{ds}").glob("*.json")):
            p = json.loads(f.read_text())
            c = p["case"]
            if c not in acc:
                continue
            base = np.mean(acc[c]["baseline"])
            g = {a: float(np.mean(v) - base) for a, v in acc[c].items() if a != "baseline"}
            for card, sc in p["probes"].items():
                if card in g:
                    rows.append((ds, c, card, sc, g[card]))
            cards = [k for k in p["probes"] if k in g]
            pick = max(cards, key=lambda k: p["probes"][k])
            choices.append({"ds": ds, "case": c, "visual": p["base_case"] in ("patch", "dark", "cast"), "pick": pick,
                            "p3": g[pick], "rules": g.get(ch[c]["rules"][0], 0.0), "best": max(g.values()),
                            "best_arm": max(g, key=g.get), "seconds": p["seconds"]["total"]})
    sc, ga = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    out["pooled_spearman"] = spearman(sc, ga)
    out["n_pairs"] = len(rows)
    out["by_dataset"] = {ds: spearman([r[3] for r in rows if r[0] == ds], [r[4] for r in rows if r[0] == ds]) for ds in DATA}
    out["by_card"] = {}
    for card in sorted({r[2] for r in rows}):
        rr = [r for r in rows if r[2] == card]
        out["by_card"][card] = {"spearman": spearman([r[3] for r in rr], [r[4] for r in rr]), "n": len(rr),
                                "mean_score": float(np.mean([r[3] for r in rr])), "mean_gain": float(np.mean([r[4] for r in rr]))}
    out["policy"] = {}
    for name, sel in (("all", choices), ("visual", [c for c in choices if c["visual"]]), ("other", [c for c in choices if not c["visual"]])):
        d = {k: boot([c[k] for c in sel]) for k in ("p3", "rules", "best")}
        m, lo, hi = boot([c["p3"] - c["rules"] for c in sel])
        d["p3-rules"] = (m, lo, hi, verdict(lo, hi))
        out["policy"][name] = {"n": len(sel), **d}
    out["mean_seconds"] = float(np.mean([c["seconds"] for c in choices]))
    out["per_case"] = choices
    Path("results/probes/summary.json").write_text(json.dumps(out, indent=1))
    print(f"pooled Spearman {out['pooled_spearman']:.2f} over {len(rows)} (case, card) pairs; by dataset {out['by_dataset']}")
    for k, v in out["by_card"].items():
        print(f"  {k:34s} rho={v['spearman']:+.2f} n={v['n']} score={v['mean_score']:.1f} gain={v['mean_gain']:.1f}")
    for n, d in out["policy"].items():
        print(n, d["n"], "P3 %.2f [%.2f,%.2f]" % d["p3"], "rules %.2f" % d["rules"][0], "best %.2f" % d["best"][0], "P3-rules %.2f [%.2f,%.2f] %s" % d["p3-rules"])
    print("mean probe seconds per case:", round(out["mean_seconds"], 1))
    for c in choices:
        if c["pick"] != c["best_arm"]:
            print("  miss", c["case"], c["pick"], round(c["p3"], 1), "best", c["best_arm"], round(c["best"], 1))
