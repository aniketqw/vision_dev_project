"""Summarise E2 against the pre-registered criterion (experiments/protocol.md): the repaired model must gain at least
+1.0 point on the predefined corrupted set (the repaired kind, severities 1-5) with at most 0.5 point lost on clean images.

    python scripts/analyze_e2.py results/e2_repair blur
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visiondev.corruptions import KINDS  # noqa: E402

GAIN_MIN, CLEAN_LOSS_MAX = 1.0, 0.5


def main(root, kind):
    root, md, out = Path(root), [], {}
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        get = lambda arm: {int(f.parent.name[4:]): json.loads(f.read_text())["accuracy"] for f in (mdir / arm).glob("seed*/robust.json")}
        base, rep = get("baseline"), get(f"repair_{kind}")
        seeds = sorted(set(base) & set(rep))
        if not seeds:
            continue
        tgt = lambda acc: np.mean([acc[f"{kind}{s}"] for s in range(1, 6)]) * 100
        rows = {"target gain (points)": [tgt(rep[s]) - tgt(base[s]) for s in seeds],
                "clean change (points)": [(rep[s]["clean"] - base[s]["clean"]) * 100 for s in seeds]}
        for k in KINDS:
            if k != kind:
                rows[f"{k} (other kind) change"] = [(np.mean([rep[s][f'{k}{v}'] for v in range(1, 6)]) -
                                                     np.mean([base[s][f'{k}{v}'] for v in range(1, 6)])) * 100 for s in seeds]
        md += [f"## {mdir.name}: repair = {kind} augmentation, seeds {seeds}", "",
               f"baseline {kind}-set accuracy {np.mean([tgt(base[s]) for s in seeds]):.2f}, repaired {np.mean([tgt(rep[s]) for s in seeds]):.2f}; "
               f"baseline clean {np.mean([base[s]['clean'] for s in seeds]) * 100:.2f}, repaired {np.mean([rep[s]['clean'] for s in seeds]) * 100:.2f}", "",
               "| quantity | mean ± std | per seed |", "|---|---|---|"]
        for name, v in rows.items():
            md.append(f"| {name} | {np.mean(v):+.2f} ± {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.2f} | " + ", ".join(f"{x:+.2f}" for x in v) + " |")
        g, c = np.mean(rows["target gain (points)"]), np.mean(rows["clean change (points)"])
        ok = g >= GAIN_MIN and -c <= CLEAN_LOSS_MAX
        md += ["", f"Pre-registered criterion (gain >= {GAIN_MIN}, clean loss <= {CLEAN_LOSS_MAX}): **{'MET' if ok else 'NOT MET'}** "
               f"(gain {g:+.2f}, clean {c:+.2f}).", ""]
        out[mdir.name] = {"seeds": seeds, "rows": rows, "criterion_met": bool(ok)}
    (root / "summary.json").write_text(json.dumps(out, indent=1))
    (root / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "blur")
