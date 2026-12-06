"""Hypothesis vocabulary and the adjudicator: a hypothesis is decided by a measured statistic, never by the model that proposed it."""
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..diagnosis.tools import CONTRADICTED, INSUFFICIENT, SUPPORTED, _verdict
from . import stats as S

VOCAB_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "hypotheses.jsonl"
CONTRADICT_BELOW = 0.2


def load_vocab(path: Path = VOCAB_PATH) -> List[Dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def measure(h: Dict, ev: Dict) -> Optional[Dict]:
    """Run the statistic of hypothesis h on the evidence dict: fail_x, ref_x, ref_y, dev_x, dev_y, epochs. None if not measurable."""
    st = h.get("stat")
    if st is None:
        return None
    if st in S.IMAGE_STATS:
        if ev.get("fail_x") is None or ev.get("ref_x") is None or len(ev["fail_x"]) < 5:
            return None
        m = S.effect(S.IMAGE_STATS[st], ev["fail_x"], ev["ref_x"])
        m["d"], m["lo"], m["hi"] = (m["d"] * h["sign"], *sorted((m["lo"] * h["sign"], m["hi"] * h["sign"])))
        return m
    if st == "shortcut":
        if any(ev.get(k) is None for k in ("ref_x", "ref_y", "dev_x", "dev_y")):
            return None
        return S.shortcut_score(ev["ref_x"], ev["ref_y"], ev["dev_x"], ev["dev_y"])
    if st == "undertrained_slope":
        return S.undertrained_slope(ev["epochs"]) if ev.get("epochs") else None
    if st == "overfit_signal":
        return S.overfit_signal(ev["epochs"]) if ev.get("epochs") else None
    return None


def adjudicate(h: Dict, ev: Dict) -> Dict:
    """Typed verdict for one hypothesis, with the measured numbers. Same record format as diagnosis.tools._verdict."""
    m = measure(h, ev)
    claim = h["text"]
    if m is None:
        v = _verdict(claim, INSUFFICIENT, "no measurement can decide this hypothesis here.")
        v.update(id=h["id"], d=0.0, measurement=None, cards=h["cards"])
        return v
    d, lo, hi = m["d"], m.get("lo", m["d"]), m.get("hi", m["d"])
    if d >= h["support"] and lo >= CONTRADICT_BELOW:
        verdict, why = SUPPORTED, f"effect {d:.2f} (interval {lo:.2f} to {hi:.2f}) reaches {h['support']}."
    elif hi < CONTRADICT_BELOW:
        verdict, why = CONTRADICTED, f"effect {d:.2f} (interval {lo:.2f} to {hi:.2f}) stays below {CONTRADICT_BELOW}."
    else:
        verdict, why = INSUFFICIENT, f"effect {d:.2f} (interval {lo:.2f} to {hi:.2f}) is between the thresholds."
    v = _verdict(claim, verdict, why)
    v.update(id=h["id"], d=float(d), measurement=m, cards=h["cards"])
    return v


def adjudicate_all(ev: Dict, vocab: Optional[List[Dict]] = None, only: Optional[List[str]] = None) -> List[Dict]:
    vocab = vocab or load_vocab()
    return [adjudicate(h, ev) for h in vocab if only is None or h["id"] in only]


def cards_from(verdicts: List[Dict]) -> List[str]:
    """Cards named by supported hypotheses, strongest effect first; each card once."""
    out = []
    for v in sorted((v for v in verdicts if v["verdict"] == SUPPORTED), key=lambda v: -v["d"]):
        out += [c for c in v["cards"] if c not in out]
    return out
