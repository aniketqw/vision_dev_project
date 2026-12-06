"""E3 step 1: which action does each policy choose for each case?

    python scripts/run_e3_policy.py --runs runs/e3 --out results/e3_policy [--vlm-port 11435 --vlm-model qwen2.5vl:7b]

rules  = the card ranking with no model call (diagnose --no-vlm --rag), the top selected executable action
vlm    = the full agent policy (images -> hypothesis -> verification -> recommendation grounded in retrieved cards)
fixed  = the same recipe for every case (crop-flip, the paper's fixed bundle)
Writes policy_choices.json and policy_choices.md; training the chosen actions is the next step (run_e3_train.py).
"""
import argparse
import json
import shutil
from pathlib import Path

from visiondev import records
from visiondev.pipeline import DiagnosisConfig, diagnose

FIXED = ["none-crop-flip-aug"]


def choose(run):
    try:
        return records.make_proposal(run)["content"]["action_ids"]
    except Exception as e:  # no executable action among the selected recommendations
        return [f"none ({type(e).__name__}: {str(e)[:80]})"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/e3")
    ap.add_argument("--out", default="results/e3_policy")
    ap.add_argument("--vlm-port", type=int, default=11435)
    ap.add_argument("--vlm-model", default="qwen2.5vl:7b")
    ap.add_argument("--only", default=None)
    ap.add_argument("--vlm-repeats", type=int, default=1, help="independent VLM runs per case (set VISIONDEV_LLM_TEMPERATURE for variety)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((out / "policy_choices.json").read_text()) if (out / "policy_choices.json").exists() else {}
    for run in sorted(p for p in Path(a.runs).iterdir() if (p / "case.json").exists()):
        if (a.only and run.name != a.only) or run.name in rows:
            continue
        case = json.loads((run / "case.json").read_text())
        diagnose(run, DiagnosisConfig(use_vlm=False, rag=True))
        shutil.copy(run / "recommendations.json", run / "recs_rules.json")
        rules = choose(run)
        vlm_runs, srcs = [], []
        for k in range(a.vlm_repeats):
            diagnose(run, DiagnosisConfig(use_vlm=True, vlm_port=a.vlm_port, vlm_model=a.vlm_model, rag=True, server_timeout=30))
            shutil.copy(run / "recommendations.json", run / ("recs_vlm.json" if k == 0 else f"recs_vlm_{k}.json"))
            vlm_runs.append(choose(run))
            srcs.append(json.loads((run / "recommendations.json").read_text()).get("recommendation_source"))
        vlm = vlm_runs[0]
        rows[run.name] = {"fault": case["fault"], "rules": rules, "vlm": vlm, "vlm_runs": vlm_runs, "vlm_sources": srcs, "fixed": FIXED,
                          "differ": rules != vlm}
        print(run.name, rows[run.name], flush=True)
        (out / "policy_choices.json").write_text(json.dumps(rows, indent=1))
    n = sum(r["differ"] for r in rows.values())
    md = ["| case | fault | rules | VLM | fixed |", "|---|---|---|---|---|"]
    md += [f"| {c} | {r['fault']} | {', '.join(r['rules'])} | {', '.join(r['vlm'])} | {', '.join(r['fixed'])} |"
           for c, r in rows.items()]
    md.append(f"\nrules and VLM chose different actions in {n} of {len(rows)} cases.")
    (out / "policy_choices.md").write_text("\n".join(md))
    print("\n".join(md))
