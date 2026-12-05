"""Write every table and chart coordinate list of the paper from the result files. No number is typed by hand.

    python scripts/make_figures.py          # writes paper/gen/*.tex, which main.tex \\input's
"""
import json
from pathlib import Path

import numpy as np

R, G = Path("results"), Path("paper/gen")
G.mkdir(parents=True, exist_ok=True)
MODELS = {"simplecnn": "SimpleCNN", "vgg": "VGG-style"}
ARMS = [("a0_orig_3ep", "original, 3 epochs"), ("a1_orig_15ep_const", "15 epochs, constant LR"),
        ("a2_orig_15ep_cosine", "15 epochs, cosine"), ("a3_wide_cosine", "+ widened 2x"),
        ("a4_bn_cosine", "+ BatchNorm"), ("a5_wide_bn_cosine", "+ widened 2x + BatchNorm")]
STEPS = ["duration (a1 - a0)", "schedule (a2 - a1)", "widening (a3 - a2)", "BatchNorm (a4 - a2)", "widening + BatchNorm (a5 - a2)"]
STEP_LABEL = ["longer", "cosine", "wider", "BatchNorm", "wider+BN"]


def w(name, text):
    if name.endswith("_table.tex") or name == "e5_dose.tex":     # rows of a booktabs table end with their own bottom rule
        text = text.rstrip() + "\n\\bottomrule"
    (G / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def pm(m, s):
    return f"{100 * m:.1f} $\\pm$ {100 * s:.1f}"


def e1():
    d = json.loads((R / "e1_attribution/summary.json").read_text())
    rows = []
    for key, name in ARMS:
        cells = [f"{name}"]
        for m in MODELS:
            a = d[m]["arms"][key]
            cells += [pm(a["test_mean"], a["test_std"]), f"{a['params'] / 1000:.0f}k"]
        rows.append(" & ".join(cells) + " \\\\")
    w("e1_table.tex", "\n".join(rows))
    for m in MODELS:
        w(f"e1_steps_{m}.tex", "\\newcommand{\\coordsEoneSteps%s}{" % m.title() + "".join(f"({l},{d[m]['steps'][s]['mean']:.2f})" for s, l in zip(STEPS, STEP_LABEL)) + "}")
    w("e1_steps_labels.tex", "\\newcommand{\\labelsEoneSteps}{" + ",".join(STEP_LABEL) + "}")
    ev = d["simplecnn"]["steps"]["everything (a5 - a0)"], d["vgg"]["steps"]["everything (a5 - a0)"]
    w("e1_everything.tex", f"\\newcommand{{\\eoneAllSimple}}{{{ev[0]['mean']:.1f}}}\\newcommand{{\\eoneAllVgg}}{{{ev[1]['mean']:.1f}}}"
      f"\\newcommand{{\\eoneVggFinal}}{{{pm(d['vgg']['arms']['a5_wide_bn_cosine']['test_mean'], d['vgg']['arms']['a5_wide_bn_cosine']['test_std'])}}}")


def e2():
    d = json.loads((R / "e2_repair/summary.json").read_text())
    rows = []
    for m, name in MODELS.items():
        r = d[m]["rows"]
        f = lambda k: f"{np.mean(r[k]):+.1f} $\\pm$ {np.std(r[k], ddof=1):.1f}"
        rows.append(f"{name} & {f('target gain (points)')} & {f('clean change (points)')} & {f('noise (other kind) change')} & "
                    f"{f('pixelate (other kind) change')} & {f('jpeg (other kind) change')} & "
                    f"{'met' if d[m]['criterion_met'] else 'not met'} \\\\")
    w("e2_table.tex", "\n".join(rows))
    for i, k in enumerate(["target gain (points)", "clean change (points)", "noise (other kind) change",
                           "pixelate (other kind) change", "jpeg (other kind) change"]):
        w(f"e2_coords_{i}.tex", "\\newcommand{\\coordsEtwo%s}{" % "ABCDE"[i] + "".join(f"({MODELS[m]},{np.mean(d[m]['rows'][k]):.2f})" for m in MODELS) + "}")


def e3e4():
    f = R / "e4_summary/summary.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    rows = []
    for c, r in d["e3"].items():
        g = lambda p: f"{r[p]['gain']:+.1f}"
        rows.append(f"{c.replace('_', ' ')} & {g('rules')} & {g('vlm')} & {g('fixed')} & {r['best_gain']:+.1f} \\\\")
    w("e3_table.tex", "\n".join(rows))
    mean = lambda p: np.mean([r[p]["gain"] for r in d["e3"].values()])
    ndiff = sum(d["e3"][c]["rules"]["action"] != d["e3"][c]["vlm"]["action"] for c in d["e3"])
    w("e3_numbers.tex", f"\\newcommand{{\\ethreeRules}}{{{mean('rules'):+.1f}}}\\newcommand{{\\ethreeVlm}}{{{mean('vlm'):+.1f}}}"
      f"\\newcommand{{\\ethreeFixed}}{{{mean('fixed'):+.1f}}}\\newcommand{{\\ethreeDiffer}}{{{ndiff}}}")
    rows = []
    n = lambda x: "--" if x is None else str(x)
    for c, r in d["e4"].items():
        rows.append(f"{c.replace('_', ' ')} & {'yes' if r['reachable'] else 'no'} & {n(r['sweep']['N'])} & {n(r['rules']['N'])} & {n(r['vlm']['N'])} \\\\")
    w("e4_table.tex", "\n".join(rows))
    red = d["reduction"]
    w("e4_numbers.tex", "".join(f"\\newcommand{{\\efour{k.title()}{x}}}{{{red[k][v]:.0f}}}" for k in red
                                 for x, v in (("Red", "reduction_pct"), ("Nsweep", "N_sweep"), ("Ncop", "N_copilot"))))


def e5():
    d = json.loads((R / "e5_tagger/eval.json").read_text())
    a = d["A_heldout_recipe"]
    w("e5_table.tex", "\n".join(f"{k} & {v['precision']:.3f} & {v['recall']:.3f} & {v['f1']:.3f} \\\\" for k, v in a["per_fault"].items()))
    w("e5_coords.tex", "\\newcommand{\\coordsEfive}{" + "".join(f"({k},{100 * v['recall']:.1f})" for k, v in a["per_fault"].items()) + "}")
    w("e5_numbers.tex", f"\\newcommand{{\\efiveClean}}{{{100 * a['clean_specificity(no detection)']:.1f}}}"
      f"\\newcommand{{\\efiveSingle}}{{{100 * a['exact_set_match']['single']:.1f}}}\\newcommand{{\\efiveMixed}}{{{100 * a['exact_set_match']['mixed']:.1f}}}")
    b = d["B_dose_response"]
    w("e5_dose.tex", "\n".join(f"{k} & " + " & ".join(f"{100 * b[f'{k}@{l}']['recall']:.0f}" for l in range(1, 6)) + " \\\\"
                               for k in ("blur", "noise", "pixelate", "jpeg")))


if __name__ == "__main__":
    e1(); e2(); e3e4(); e5()
    print("wrote", sorted(p.name for p in G.iterdir()))
