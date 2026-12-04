"""Typed records that tie a diagnosis to the experiment it led to.

    RunManifest            written by the callback (run_manifest.json): which weights, data and code the evidence is from
    ExperimentProposal     the exact change to try: action ids, resolved changes, budget. Its id is the sha256 of its content
    approval               a human (or `demo --yes`, recorded as automatic) approves ONE proposal hash. Any edit voids it
    ExperimentResult       what ran and what happened, appended to <run>/experiments/history.jsonl (also rejections, failures)

A proposal is built from the recommendations the report SELECTED (recommendations.json), never from every retrieved
candidate card, and by default holds a single action, so one experiment changes one thing. `bundle=True` allows
several and is recorded as a bundle.
"""
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .diagnosis.fixkb import load_cards


class NotApproved(Exception):
    """The proposal has no approval, or it was edited after approval."""


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def proposal_hash(content: Dict) -> str:
    return hashlib.sha256(_canon(content).encode()).hexdigest()


def _load_json(p: Path) -> Dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def selected_actions(run_dir: Path) -> List[Dict]:
    """Executable cards among the SELECTED recommendations, in recommendation order, de-duplicated."""
    rec = _load_json(Path(run_dir) / "recommendations.json")
    cards = {c["id"]: c for cs in rec.get("fix_cards", {}).values() for c in cs}
    cards.update({c["id"]: c for c in load_cards() if c["id"] not in cards})
    out, seen = [], set()
    for r in rec.get("recommendations", []):
        cid = r.get("card_id")
        if cid and cid in cards and cards[cid].get("apply") and cid not in seen:
            seen.add(cid)
            out.append(cards[cid])
    return out


def make_proposal(run_dir, card_ids: Optional[List[str]] = None, bundle: bool = False, budget: Optional[Dict] = None) -> Dict:
    run_dir = Path(run_dir)
    available = selected_actions(run_dir)
    by_id = {c["id"]: c for c in available}
    if card_ids is None:
        if not available:
            raise ValueError("none of the selected recommendations has an executable action; run `visiondev diagnose --rag`")
        chosen = available if bundle else available[:1]
    else:
        every = {c["id"]: c for cs in _load_json(run_dir / "recommendations.json").get("fix_cards", {}).values() for c in cs}
        every.update({c["id"]: c for c in load_cards()})
        unknown = [i for i in card_ids if i not in every or not every[i].get("apply")]
        if unknown:
            raise ValueError(f"not executable action id(s): {unknown}")
        if len(card_ids) > 1 and not bundle:
            raise ValueError("several actions in one experiment change several things at once: pass bundle=True to allow it")
        chosen = [every[i] for i in card_ids]
    changes: Dict = {}
    for c in chosen:
        changes.update(c["apply"])
    man = run_dir / "run_manifest.json"
    run_id = _load_json(man)["run_id"] if man.exists() else None
    content = {"run_id": run_id, "baseline_run_id": run_id, "action_ids": [c["id"] for c in chosen],
               "actions": {c["id"]: c["apply"] for c in chosen}, "changes": changes, "bundle": len(chosen) > 1,
               "budget": budget or {"max_train_runs": 3 if len(chosen) else 0},
               "from_recommendations": [r.get("card_id") for r in _load_json(run_dir / "recommendations.json").get("recommendations", [])],
               "created_at": datetime.now().isoformat(timespec="seconds")}
    return {"proposal_id": proposal_hash(content), "content": content, "approval": None}


def approve(proposal: Dict, approved_by: str, auto: bool = False) -> Dict:
    p = json.loads(_canon(proposal))
    p["approval"] = {"proposal_id": proposal_hash(p["content"]), "approved_by": approved_by, "automatic": auto,
                     "approved_at": datetime.now().isoformat(timespec="seconds")}
    p["proposal_id"] = proposal_hash(p["content"])
    return p


def require_approved(proposal: Dict) -> Dict:
    """Return the proposal if it carries an approval of exactly this content; raise NotApproved otherwise."""
    ap = proposal.get("approval")
    now = proposal_hash(proposal["content"])
    if not ap:
        raise NotApproved("this proposal has not been approved: run `visiondev approve <proposal.json>`")
    if ap.get("proposal_id") != now or proposal.get("proposal_id") != now:
        raise NotApproved("the proposal was changed after it was approved: approve it again")
    return proposal


def config_for(proposal: Dict, base: Dict) -> Tuple[Dict, List[str]]:
    """The training configuration of an approved proposal: base + exactly the approved actions."""
    require_approved(proposal)
    cfg, ids = dict(base), []
    for cid in proposal["content"]["action_ids"]:
        apply = proposal["content"]["actions"][cid]
        unknown = set(apply) - set(base)
        if unknown:
            raise ValueError(f"action {cid} has unknown change(s) {sorted(unknown)}")
        cfg.update(apply)
        ids.append(cid)
    if {k: v for k, v in cfg.items() if cfg[k] != base[k]} != {k: v for k, v in proposal["content"]["changes"].items() if base.get(k) != v}:
        raise ValueError("the resolved changes do not match the approved actions")
    return cfg, ids


# ── files ──────────────────────────────────────────────────────────────────────────────────────────

def save_proposal(run_dir, proposal: Dict) -> Path:
    d = Path(run_dir) / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"proposal_{proposal['proposal_id'][:12]}.json"
    p.write_text(json.dumps(proposal, indent=1), encoding="utf-8")
    return p


def load_proposal(path) -> Dict:
    return _load_json(Path(path))


def append_history(run_dir, record: Dict) -> None:
    d = Path(run_dir) / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(_canon({"at": datetime.now().isoformat(timespec="seconds"), **record}) + "\n")


def reject(run_dir, proposal: Dict, reason: str = "") -> None:
    append_history(run_dir, {"proposal_id": proposal["proposal_id"], "status": "rejected", "reason": reason,
                             "action_ids": proposal["content"]["action_ids"]})


def decide(run_dir, proposal_id: str, accept: bool) -> Dict:
    """Record whether the user keeps the improved model. Rolling back restores the evaluated baseline checkpoint."""
    run_dir = Path(run_dir)
    man = _load_json(run_dir / "run_manifest.json")
    active = "improved" if accept else "baseline"
    if not accept:
        ck = run_dir / man["checkpoint_file"]
        if hashlib.sha256(ck.read_bytes()).hexdigest() != man["checkpoint_sha256"]:
            raise RuntimeError("the baseline checkpoint does not match the manifest hash: cannot roll back safely")
        shutil.copyfile(ck, run_dir / "model_active.pt")
    else:
        shutil.copyfile(run_dir / "improved_model.pt", run_dir / "model_active.pt")
    rec = {"proposal_id": proposal_id, "status": "accepted" if accept else "rolled_back", "active": active}
    append_history(run_dir, rec)
    return rec
