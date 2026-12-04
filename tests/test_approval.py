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
