import numpy as np
import pytest
from PIL import Image

from visiondev import corruptions as C


def _img(seed=0):
    rng = np.random.RandomState(seed)
    return Image.fromarray(rng.randint(0, 256, (32, 32, 3), dtype=np.uint8))


@pytest.mark.parametrize("kind", C.KINDS)
def test_damage_grows_with_severity_and_is_deterministic(kind):
    img = _img()
    a = np.asarray(img, dtype=np.float32)
    mse = [float(((np.asarray(C.corrupt(img, kind, s, seed=3), dtype=np.float32) - a) ** 2).mean()) for s in range(1, 6)]
    assert mse == sorted(mse) and mse[-1] > mse[0] > 0
    assert np.array_equal(np.asarray(C.corrupt(img, kind, 4, seed=3)), np.asarray(C.corrupt(img, kind, 4, seed=3)))
    assert C.corrupt(img, kind, 2).size == (32, 32)


def test_train_augment_modes():
    assert C.train_augment(None) == [] and len(C.train_augment("cropflip")) == 2
    assert isinstance(C.train_augment("blur")[0], C.RandomCorruption)
    with pytest.raises(ValueError):
        C.train_augment("nope")


def test_distortion_cards_are_now_executable():
    from visiondev.diagnosis.fixkb import load_cards
    ex = {c["id"]: c["apply"] for c in load_cards() if c["apply"]}
    assert ex["blur-gaussian-aug-torchvision"] == {"augment": "blur"} and ex["jpeg-pil-roundtrip-aug"] == {"augment": "jpeg"}
    assert len([c for c in load_cards() if c["apply"]]) == 11   # 8 original + erasing, brightness, colour jitter (Imagenette study)


def test_paired_evaluation_has_21_conditions_and_is_deterministic():
    import torch.nn as nn
    from visiondev.robust_eval import CONDITIONS, evaluate_corruptions, target_accuracy
    imgs = [_img(i) for i in range(20)]
    labels = np.arange(20) % 10
    m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    a, b = evaluate_corruptions(m, imgs, labels), evaluate_corruptions(m, imgs, labels)
    assert len(CONDITIONS) == 21 and set(a["accuracy"]) == set(CONDITIONS)
    assert a["accuracy"] == b["accuracy"] and 0 <= target_accuracy(a["accuracy"], "blur") <= 1
    assert all(len(p) == 20 for p in a["predictions"].values())


def test_augment_spec_sets_dose_and_severity_cap():
    (t,) = C.train_augment("blur:p=0.25,smax=3")
    assert (t.kind, t.p, t.smax) == ("blur", 0.25, 3)
    (d,) = C.train_augment("blur")
    assert (d.p, d.smax) == (0.5, 5)
