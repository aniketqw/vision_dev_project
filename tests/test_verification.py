"""D4: the verify step returns typed verdicts and a contradicted claim triggers a revision."""
from types import SimpleNamespace

from conftest import make_sample
from visiondev.diagnosis import graph, tools


def _stats(share_none=0.96, rising=True):
    n = 1000
    return {"n_misclassified": n, "top_confusion_pairs": [{"true": "cat", "pred": "dog", "count": 120}],
            "by_distortion": {"none": {"count": int(n * share_none), "avg_confidence": 0.0,
                                       "top_true_labels": [("cat", 50)], "top_pred_labels": [("dog", 40)],
                                       "top_pairs": [("cat", "dog", 120)], "epoch_distribution": {0: 800, 1: 100, 2: 60}},
                              "blur": {"count": n - int(n * share_none), "avg_confidence": 0.4,
                                       "top_true_labels": [("cat", 5)], "top_pred_labels": [("dog", 4)],
                                       "top_pairs": [("cat", "dog", 5)], "epoch_distribution": {0: 40}}}}


def _curve(*acc):
    return [{"epoch": i, "accuracy": a} for i, a in enumerate(acc)]


def test_distortion_claim_contradicted_by_a_tiny_bucket():
    v = tools.check_claims("Blur causes the model to confuse cats with dogs.", "blur", _stats(), _curve(0.6, 0.7))
    assert any(x["verdict"] == "contradicted" for x in v)


def test_undertraining_claim_is_checked_against_the_curve():
    rising = tools.check_claims("The model is undertrained.", "none", _stats(), _curve(0.5, 0.6, 0.7))
    flat = tools.check_claims("The model is undertrained.", "none", _stats(), _curve(0.7, 0.705, 0.706))
    assert rising[0]["verdict"] == "supported" and flat[0]["verdict"] == "contradicted"


def test_unmatched_claim_is_insufficient_not_supported():
    v = tools.check_claims("The background colours are unusual.", "none", _stats(), _curve(0.6, 0.7))
    assert v and all(x["verdict"] == "insufficient" for x in v)


def test_verify_node_requests_revision_on_contradiction():
    st = graph.AnalysisState(dist_type="blur", items=[], iterations=1)
    st.structured_output = SimpleNamespace(root_cause="Blur makes cats look like dogs.", shared_failure_pattern="",
                                           what_misled_the_model="")
    st = graph.verify_node(st, _stats(), _curve(0.6, 0.7))
    assert st.revision_needed and "contradicted" in st.revision_reason.lower()
    assert any(r.get("verdict") == "contradicted" for r in st.tool_results)
    # the second pass must not loop again
    st.iterations = 2
    st = graph.verify_node(st, _stats(), _curve(0.6, 0.7))
    assert not st.revision_needed
