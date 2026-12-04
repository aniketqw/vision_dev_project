import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_sample(h, true, pred, tag="none", epoch=0, **extra):
    return {"hash": h, "image_base64": "", "true_label": true, "predicted_label": pred,
            "distortion_predicted": tag, "distortion_confidence": 0.5, "distortion_tags": {},
            "epoch": epoch, **extra}


@pytest.fixture
def write_mc(tmp_path):
    """Write a misclassified_*.json with the given samples and return its path."""
    def _write(samples, **top):
        p = tmp_path / "misclassified_test.json"
        p.write_text(json.dumps({"n_misclassified": len(samples), "misclassified_samples": samples, **top}))
        return p
    return _write
