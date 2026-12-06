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


def test_visual_signals_ignore_negated_mentions():
    from visiondev.diagnosis.fixkb import visual_signals
    assert visual_signals("The images are underexposed and dark overall.") == {"dark_images"}
    assert visual_signals("A bluish tint covers every image, and a coloured square sits in the corner.") == {"colour_cast", "overlay"}
    assert visual_signals("Exposure is normal, there is no tint and no overlay or watermark; the colour balance is natural.") == set()
    assert visual_signals("") == set()


def test_recommendation_retry_after_the_model_echoes_its_schema(monkeypatch):
    import json
    from langchain_core.runnables import RunnableLambda
    from visiondev.diagnosis import renderer
    answers = iter(['{"$defs": {"Recommendation": {}}, "properties": {"recommendations": {}}}',
                    json.dumps({"recommendations": [{"priority": "HIGH", "title": "t", "description": "d", "addresses": "none (100% of failures)",
                                                      "impact_estimate": "x", "card_id": "none-crop-flip-aug"}]})])
    monkeypatch.setattr(renderer, "build_rec_llm", lambda *a, **k: RunnableLambda(lambda _m: next(answers)))
    stats = {"n_misclassified": 10, "by_distortion": {"none": {"count": 10, "top_pairs": [], "avg_confidence": 0.0, "top_classes": []}}}
    cards = {"none": [{"id": "none-crop-flip-aug", "distortions": ["none"], "symptom": "s", "cause": "c", "fix": "f", "code": "", "expected_effect": "e", "source": "s", "when": [], "evidence_level": "standard", "apply": {"augment": "cropflip"}}]}
    recs = renderer.generate_dynamic_recommendations(llm=None, mc_stats=stats, root_causes={"none": "pose"}, fix_cards=cards)
    assert renderer.LAST["source"] == "vlm" and renderer.LAST["attempts"] == 2 and recs[0]["card_id"] == "none-crop-flip-aug"


def test_lenient_recommendation_parser_accepts_fenced_json_and_missing_fields():
    from visiondev.diagnosis.renderer import _lenient_recommendations
    out = _lenient_recommendations('```json\n{"recommendations": [{"priority": "high", "title": "x", "card_id": "none-a"}]}\n```')
    r = out.recommendations[0]
    assert r.priority == "HIGH" and r.card_id == "none-a" and r.impact_estimate == ""
