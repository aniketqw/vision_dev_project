import json

import numpy as np
from PIL import Image

from visiondev.corruptions import corrupt
from visiondev.diagnosis import hypotheses as H
from visiondev.probes import interventions as I
from visiondev.probes import registry as R
from visiondev.probes import stats as S


def _imgs(n=120, seed=0, size=64):
    rng = np.random.RandomState(seed)
    base = rng.randint(60, 200, (n, size // 8, size // 8, 3)).astype(np.uint8)
    return np.stack([np.asarray(Image.fromarray(b).resize((size, size), Image.BICUBIC)) for b in base])


def _verdicts(fail, ref=None):
    ref = _imgs(seed=1) if ref is None else ref
    return {v["id"]: v["verdict"] for v in R.adjudicate_all({"fail_x": fail, "ref_x": ref})}


def test_dark_images_support_underexposed_only():
    v = _verdicts((_imgs(seed=2) * 0.35).astype(np.uint8))
    assert v["underexposed"] == "supported" and v["overexposed"] != "supported" and v["colour_cast"] != "supported"


def test_colour_cast_supported_not_exposure():
    g = np.array([0.7, 0.9, 1.3])
    g = g / (0.299 * g[0] + 0.587 * g[1] + 0.114 * g[2])           # same luminance: a tint, not a darkening
    cast = np.clip(_imgs(seed=2) * g, 0, 255).astype(np.uint8)
    v = _verdicts(cast)
    assert v["colour_cast"] == "supported" and v["underexposed"] != "supported"


def test_blur_noise_jpeg_each_flag_their_own_signature():
    clean = _imgs(seed=2)
    for kind, hid in (("blur", "blurred"), ("noise", "noisy"), ("jpeg", "compression_artifacts")):
        bad = np.stack([np.asarray(corrupt(Image.fromarray(a), kind, 3, seed=i)) for i, a in enumerate(clean)])
        v = _verdicts(bad)
        assert v[hid] == "supported", (kind, v)
    assert _verdicts(clean)["blurred"] != "supported"


def test_clean_failures_support_nothing_visual():
    v = _verdicts(_imgs(seed=3))
    assert not [k for k in ("underexposed", "overexposed", "colour_cast", "blurred", "noisy") if v[k] == "supported"]


def test_shortcut_found_when_a_patch_predicts_label_only_in_reference():
    rng = np.random.RandomState(0)
    pal = rng.randint(0, 255, (10, 3))
    ref_x, dev_x = _imgs(400, 5), _imgs(300, 6)
    ref_y, dev_y = rng.randint(0, 10, 400), rng.randint(0, 10, 300)
    for a, c in zip(ref_x, ref_y):
        a[8:24, 8:24] = pal[c]
    for a in dev_x:
        a[8:24, 8:24] = pal[rng.randint(0, 10)]
    sc = S.shortcut_score(ref_x, ref_y, dev_x, dev_y)
    assert sc["d"] > 0.4 and sc["cell"] is not None
    clean = S.shortcut_score(_imgs(400, 5), ref_y, _imgs(300, 6), dev_y)
    assert clean["d"] < 0.2


def test_training_hypotheses_use_the_curve_and_unmeasurable_ones_stay_insufficient():
    rising = [{"accuracy": a, "train_loss": 1.0, "val_loss": 1.0} for a in (0.2, 0.3, 0.4, 0.5, 0.6)]
    flat = [{"accuracy": 0.6, "train_loss": 1.0, "val_loss": 1.0}] * 6
    assert {v["id"]: v["verdict"] for v in R.adjudicate_all({"epochs": rising})}["undertrained"] == "supported"
    out = {v["id"]: v["verdict"] for v in R.adjudicate_all({"epochs": flat})}
    assert out["undertrained"] != "supported" and out["label_noise"] == "insufficient"


def test_cards_from_returns_only_supported_strongest_first():
    v = R.adjudicate_all({"fail_x": (_imgs(seed=2) * 0.35).astype(np.uint8), "ref_x": _imgs(seed=1)})
    assert R.cards_from(v)[0] == "none-brightness-jitter-aug"


def test_brightness_probe_recovers_accuracy_of_a_brightness_sensitive_model():
    ref, dev = _imgs(200, 1), (_imgs(200, 2) * 0.35).astype(np.uint8)
    y = (S.luminance(_imgs(200, 2)) > np.median(S.luminance(_imgs(200, 2)))).astype(int)   # label = original brightness
    predict = lambda x: (S.luminance(x) > np.median(S.luminance(ref))).astype(int)
    gain = I.brightness(predict, dev, y, ref)
    assert gain > 20
    assert abs(I.colour(predict, ref, (S.luminance(ref) > np.median(S.luminance(ref))).astype(int), ref)) < 5


def test_vlm_proposal_is_constrained_to_the_vocabulary_and_never_raises(tmp_path):
    vocab = R.load_vocab()
    sch = H.schema(vocab)
    assert set(sch["properties"]["hypotheses"]["items"]["properties"]["id"]["enum"]) == {h["id"] for h in vocab}
    p = tmp_path / "a.png"
    Image.fromarray(_imgs(1)[0]).save(p)
    ok = H.propose(vocab, [str(p)], 1, "m", post=lambda *a, **k: {"choices": [{"message": {"content": json.dumps(
        {"hypotheses": [{"id": "underexposed", "reason": "dark"}, {"id": "made_up", "reason": "x"}], "other": "hmm"})}}]})
    assert ok["source"] == "vlm" and [h["id"] for h in ok["hypotheses"]] == ["underexposed"]
    bad = H.propose(vocab, [str(p)], 1, "m", post=lambda *a, **k: {"choices": [{"message": {"content": "not json"}}]})
    assert bad["source"] == "failed" and bad["hypotheses"] == []
