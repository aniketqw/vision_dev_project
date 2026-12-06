"""Imagenette-128: which action does each policy choose first for each case?

    VISIONDEV_LLM_TEMPERATURE=0.5 python scripts/in_policy.py --runs runs/in --out results/in_policy --vlm-repeats 3
rules       the card ranking with no model call (diagnose --no-vlm --rag), top selected executable action
rules_stats rules, plus one hand-written detector that reads the logged batch input mean (dark inputs -> brightness jitter)
vlm         the full agent (images -> hypothesis -> verification -> recommendation grounded in retrieved cards), 3 runs
fixed       crop-flip for every case
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_e3_policy import FIXED, choose  # noqa: E402

from visiondev.pipeline import DiagnosisConfig, diagnose  # noqa: E402

DARK_MEAN = -0.35


def stats_choice(run: Path, rules):
    log = sorted(run.glob("training_log_*.json"), key=lambda p: p.stat().st_mtime)[-1]
    st = json.loads(log.read_text())["input_statistics"]
    last = max(s["epoch"] for s in st)
    mean = float(np.mean([s["input_mean"] for s in st if s["epoch"] == last]))
    return (["none-brightness-jitter-aug"] if mean < DARK_MEAN else rules), mean


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/in")
    ap.add_argument("--out", default="results/in_policy")
    ap.add_argument("--vlm-port", type=int, default=11435)
    ap.add_argument("--vlm-model", default="qwen2.5vl:7b")
    ap.add_argument("--vlm-repeats", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "policy_choices.json"
    rows = json.loads(f.read_text()) if f.exists() else {}
    for run in sorted(p for p in Path(a.runs).iterdir() if (p / "case.json").exists()):
        if run.name in rows:
            continue
        case = json.loads((run / "case.json").read_text())
        diagnose(run, DiagnosisConfig(use_vlm=False, rag=True))
        shutil.copy(run / "recommendations.json", run / "recs_rules.json")
        rules = choose(run)
        rs, mean = stats_choice(run, rules)
        vlm_runs, srcs = [], []
        for k in range(a.vlm_repeats):
            diagnose(run, DiagnosisConfig(use_vlm=True, vlm_port=a.vlm_port, vlm_model=a.vlm_model, rag=True, server_timeout=30))
            shutil.copy(run / "recommendations.json", run / ("recs_vlm.json" if k == 0 else f"recs_vlm_{k}.json"))
            shutil.copy(run / "report.md", run / ("report_vlm.md" if k == 0 else f"report_vlm_{k}.md"))
            vlm_runs.append(choose(run))
            srcs.append(json.loads((run / "recommendations.json").read_text()).get("recommendation_source"))
        rows[run.name] = {"fault": case["fault"], "rules": rules, "rules_stats": rs, "input_mean": mean, "vlm": vlm_runs[0],
                          "vlm_runs": vlm_runs, "vlm_sources": srcs, "fixed": FIXED}
        print(run.name, {k: v for k, v in rows[run.name].items() if k in ("rules", "rules_stats", "vlm_runs", "vlm_sources")}, flush=True)
        f.write_text(json.dumps(rows, indent=1))
