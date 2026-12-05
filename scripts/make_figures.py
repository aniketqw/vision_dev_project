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


def sgn(x, d=1):
    return f"{x:+.{d}f}".replace("-", "$-$")


def e3b():
    f = R / "e3b_summary/summary.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    s, per, N = d["summary"], d["per_case"], d["N"]
    faults = sorted({r["fault"] for r in per.values()})
    rows = []
    for ft in faults:
        cs = [c for c, r in per.items() if r["fault"] == ft]
        m = lambda k: np.mean([per[c][k] for c in cs])
        rows.append(f"{ft.replace('_', ' ')} & {sgn(m('rules'))} & {sgn(m('vlm'))} & {sgn(m('fixed'))} & {sgn(m('best'))} \\\\")
    w("e3b_table.tex", "\n".join(rows))
    names = {"vlm-rules": "VLM $-$ rules", "rules-fixed": "rules $-$ fixed", "vlm-fixed": "VLM $-$ fixed"}
    w("e3b_pairs_table.tex", "\n".join(f"{names[k]} & {sgn(v['mean'], 2)} & [{sgn(v['lo'], 2)}, {sgn(v['hi'], 2)}] & {v['verdict']} \\\\"
                                       for k, v in s["pairs"].items()))
    mac = []
    for p_, nm in (("rules", "Rules"), ("vlm", "Vlm"), ("fixed", "Fixed")):
        m_, lo, hi = s["mean_gain"][p_]
        mac += [f"\\newcommand{{\\ethreeb{nm}}}{{{sgn(m_)}}}\\newcommand{{\\ethreeb{nm}Lo}}{{{sgn(lo)}}}\\newcommand{{\\ethreeb{nm}Hi}}{{{sgn(hi)}}}"]
    for k, nm in (("vlm-rules", "VlmRules"), ("rules-fixed", "RulesFixed"), ("vlm-fixed", "VlmFixed")):
        v = s["pairs"][k]
        mac += [f"\\newcommand{{\\ethreeb{nm}}}{{{sgn(v['mean'])}}}\\newcommand{{\\ethreeb{nm}Lo}}{{{sgn(v['lo'])}}}\\newcommand{{\\ethreeb{nm}Hi}}{{{sgn(v['hi'])}}}"]
    mac.append(f"\\newcommand{{\\ethreebCases}}{{{s['n_cases']}}}\\newcommand{{\\ethreebDiffer}}{{{100 * s['vlm_differs_from_rules']:.0f}}}")
    e = s["e4"]
    for p_, nm in (("rules", "Rules"), ("vlm", "Vlm")):
        mac.append(f"\\newcommand{{\\efourb{nm}Red}}{{{e[p_]['reduction_pct']:.0f}}}\\newcommand{{\\efourb{nm}Lo}}{{{e[p_]['lo']:.0f}}}"
                   f"\\newcommand{{\\efourb{nm}Hi}}{{{e[p_]['hi']:.0f}}}\\newcommand{{\\efourb{nm}Ncop}}{{{e[p_]['N_copilot']:.0f}}}")
    mac.append(f"\\newcommand{{\\efourbNsweep}}{{{e['rules']['N_sweep']:.0f}}}\\newcommand{{\\efourbReach}}{{{e['reachable_cases']}}}")
    w("e3b_numbers.tex", "\n".join(mac))
    rows = []
    for ft in faults:
        cs = [c for c, r in per.items() if r["fault"] == ft]
        t = lambda i: sum(N[c][i] for c in cs)
        rows.append(f"{ft.replace('_', ' ')} & {sum(per[c]['reachable'] for c in cs)}/{len(cs)} & {t(0):.0f} & {t(1):.0f} & {t(2):.1f} \\\\")
    w("e4b_table.tex", "\n".join(rows))


def e2b():
    f = R / "e2b_repair/summary.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    e2 = json.loads((R / "e2_repair/summary.json").read_text())["simplecnn"]["rows"]
    rows = [f"blur, $p{{=}}0.5$, severity 1--5 (E2) & -- & -- & {sgn(np.mean(e2['target gain (points)']))} & {sgn(np.mean(e2['clean change (points)']))} \\\\"]
    label = {"m1_p25_s5": "$p{=}0.25$, severity 1--5", "m2_p50_s3": "$p{=}0.5$, severity 1--3", "m3_p25_s3": "$p{=}0.25$, severity 1--3"}
    for a, r in d["rows"].items():
        rows.append(f"{label.get(a, a)} & {sgn(r['dev_gain'])} & {sgn(r['dev_clean'])} & {sgn(np.mean(r['test_gain']))} & {sgn(np.mean(r['test_clean']))} \\\\")
    w("e2b_table.tex", "\n".join(rows))
    best = max(d["rows"], key=lambda a: np.mean(d["rows"][a]["test_clean"]))
    w("e2b_numbers.tex", f"\\newcommand{{\\etwobBestClean}}{{{sgn(np.mean(d['rows'][best]['test_clean']))}}}"
      f"\\newcommand{{\\etwobBestGain}}{{{sgn(np.mean(d['rows'][best]['test_gain']))}}}\\newcommand{{\\etwobQualified}}{{{'none' if d['chosen'] is None else d['chosen']}}}")


def e6():
    f = R / "e6_cifar100/summary.json"
    if not f.exists():
        return
    c100 = json.loads(f.read_text())["simplecnn"]["steps"]
    c10 = json.loads((R / "e1_attribution/summary.json").read_text())["simplecnn"]["steps"]
    rows, names = [], {s: l for s, l in zip(STEPS + ["everything (a5 - a0)"], STEP_LABEL + ["everything"])}
    for st in STEPS + ["everything (a5 - a0)"]:
        pm2 = lambda x: f"{sgn(x['mean'])} $\\pm$ {x['std']:.1f}"
        rows.append(f"{st} & {pm2(c10[st])} & {pm2(c100[st])} \\\\")
    w("e6_table.tex", "\n".join(rows))
    w("e6_numbers.tex", "".join(f"\\newcommand{{\\esix{n}}}{{{sgn(c100[s]['mean'])}}}" for n, s in
                                 (("Duration", STEPS[0]), ("Schedule", STEPS[1]), ("Wide", STEPS[2]), ("Bn", STEPS[3]),
                                  ("Both", STEPS[4]), ("All", "everything (a5 - a0)"))))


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
    e1(); e2(); e3e4(); e3b(); e2b(); e6(); e5()
    print("wrote", sorted(p.name for p in G.iterdir()))
