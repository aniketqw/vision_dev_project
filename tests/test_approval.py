"""D3: the executed actions are exactly the approved ones; edits invalidate approval; nothing runs unapproved."""
import json

import pytest

from visiondev import records


@pytest.fixture
def run_dir(tmp_path):
    recs = {"fix_cards": {"none": [
        {"id": "none-train-longer-cosine", "apply": {"epochs": 15, "cosine": True}, "evidence_level": "standard", "fix": "x"},
        {"id": "none-bn-wider-cnn", "apply": {"batchnorm": True, "width": 2.0}, "evidence_level": "standard", "fix": "y"},
        {"id": "none-label-smoothing", "apply": {"label_smoothing": 0.1}, "evidence_level": "standard", "fix": "z"}]},
        "recommendations": [{"priority": "HIGH", "card_id": "none-train-longer-cosine"},
                            {"priority": "HIGH", "card_id": "none-bn-wider-cnn"}]}
    (tmp_path / "recommendations.json").write_text(json.dumps(recs))
    (tmp_path / "run_manifest.json").write_text(json.dumps({"run_id": "r1"}))
    return tmp_path


def test_only_selected_recommendations_are_proposed(run_dir):
    """label-smoothing is a retrieved candidate but was not selected, so it must never be collected."""
    p = records.make_proposal(run_dir, bundle=True)
    assert p["content"]["action_ids"] == ["none-train-longer-cosine", "none-bn-wider-cnn"]
    assert "label_smoothing" not in p["content"]["changes"]


def test_default_proposal_is_single_factor(run_dir):
    p = records.make_proposal(run_dir)
    assert p["content"]["action_ids"] == ["none-train-longer-cosine"] and p["content"]["bundle"] is False


def test_bundle_must_be_requested_explicitly(run_dir):
    with pytest.raises(ValueError):
        records.make_proposal(run_dir, card_ids=["none-train-longer-cosine", "none-bn-wider-cnn"])


def test_unapproved_proposal_cannot_run(run_dir):
    p = records.make_proposal(run_dir)
    with pytest.raises(records.NotApproved):
        records.require_approved(p)


def test_approval_binds_to_the_hash_and_edits_invalidate_it(run_dir):
    p = records.approve(records.make_proposal(run_dir), approved_by="tester")
    assert records.require_approved(p)["content"]["action_ids"] == ["none-train-longer-cosine"]
    p["content"]["changes"]["epochs"] = 99
    with pytest.raises(records.NotApproved):
        records.require_approved(p)


def test_unknown_action_id_is_rejected(run_dir):
    with pytest.raises(ValueError):
        records.make_proposal(run_dir, card_ids=["not-a-card"])


def test_execution_config_matches_approved_ids(run_dir):
    p = records.approve(records.make_proposal(run_dir, bundle=True), approved_by="tester")
    cfg, ids = records.config_for(p, base={"epochs": 3, "cosine": False, "label_smoothing": 0.0, "augment": None,
                                           "batchnorm": False, "width": 1.0})
    assert ids == p["content"]["action_ids"] and cfg["epochs"] == 15 and cfg["width"] == 2.0 and cfg["label_smoothing"] == 0.0


# ── execution side: improve() must run exactly what was approved ─────────────────────────────────

def _fake_result(acc):
    return {"accuracy": acc, "epoch_accuracy": [acc], "per_class": [acc] * 10, "confusion": [[0] * 10] * 10, "params": 1}


@pytest.fixture
def patched_training(monkeypatch):
    import torch.nn as nn
    from visiondev import improve as imp
    calls = []

    def fake_train(model, cifar_root, epochs, cosine=False, label_smoothing=0.0, augment=None, seed=0, batch_size=32,
                   lr=1e-3, subset=None):
        calls.append({"epochs": epochs, "cosine": cosine, "label_smoothing": label_smoothing})
        return _fake_result(0.5 + 0.01 * len(calls))

    monkeypatch.setattr(imp, "train_and_score", fake_train)
    factory = lambda: nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4 * 30 * 30, 10))
    factory.__name__ = "Tiny"
    return imp, factory, calls


def test_improve_refuses_an_unapproved_proposal(run_dir, patched_training):
    imp, factory, calls = patched_training
    with pytest.raises(SystemExit):
        imp.improve(run_dir, factory, "x", proposal=records.make_proposal(run_dir))
    assert calls == []                               # zero training jobs started


def test_improve_refuses_without_any_proposal(run_dir, patched_training):
    imp, factory, calls = patched_training
    with pytest.raises(SystemExit):
        imp.improve(run_dir, factory, "x")
    assert calls == []


def test_executed_ids_equal_approved_ids_and_unselected_cards_never_run(run_dir, patched_training):
    imp, factory, calls = patched_training
    p = records.approve(records.make_proposal(run_dir, bundle=True), approved_by="tester")
    imp.improve(run_dir, factory, "x", proposal=p, baseline_result=_fake_result(0.4))
    res = json.loads((run_dir / "improvement.json").read_text())
    assert res["executed_action_ids"] == res["approved_action_ids"] == ["none-train-longer-cosine", "none-bn-wider-cnn"]
    assert all(c["label_smoothing"] == 0.0 for c in calls)        # the unselected label-smoothing card did not run
    last = json.loads((run_dir / "experiments" / "history.jsonl").read_text().splitlines()[-1])
    assert last["status"] == "completed" and last["executed_action_ids"] == res["executed_action_ids"]


def test_failed_run_is_recorded_in_the_history(run_dir, patched_training, monkeypatch):
    imp, factory, calls = patched_training
    monkeypatch.setattr(imp, "train_and_score", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    p = records.approve(records.make_proposal(run_dir), approved_by="tester")
    with pytest.raises(RuntimeError):
        imp.improve(run_dir, factory, "x", proposal=p, baseline_result=_fake_result(0.4), ablation=False)
    last = json.loads((run_dir / "experiments" / "history.jsonl").read_text().splitlines()[-1])
    assert last["status"] == "failed" and "boom" in last["error"]


def test_rollback_restores_the_hashed_baseline(run_dir):
    import hashlib
    ck = run_dir / "model_final.pt"
    ck.write_bytes(b"baseline-weights")
    (run_dir / "run_manifest.json").write_text(json.dumps(
        {"run_id": "r1", "checkpoint_file": "model_final.pt", "checkpoint_sha256": hashlib.sha256(b"baseline-weights").hexdigest()}))
    assert records.decide(run_dir, "abc", accept=False)["active"] == "baseline"
    assert (run_dir / "model_active.pt").read_bytes() == b"baseline-weights"
    ck.write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        records.decide(run_dir, "abc", accept=False)
