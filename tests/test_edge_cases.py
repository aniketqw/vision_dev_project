"""D5 class names, D6 small/empty failure sets, D7 recursive discovery."""
import json
from pathlib import Path

import pytest

from conftest import make_sample
from visiondev.diagnosis import data_loader as dl
from visiondev.selection import archetypes


def test_custom_class_names_come_from_the_run(write_mc):
    p = write_mc([make_sample("a", 0, 1)], classes={"0": "cat", "1": "dog"})
    stats = dl.load_misclassified_stats(p)
    assert stats["top_confusion_pairs"][0]["true"] == "cat" and stats["top_confusion_pairs"][0]["pred"] == "dog"
    assert stats["by_distortion"]["none"]["top_pairs"][0][:2] == ("cat", "dog")


def test_unnamed_classes_fall_back_to_ids_not_cifar(write_mc):
    stats = dl.load_misclassified_stats(write_mc([make_sample("a", 7, 3)], classes={}))
    assert stats["top_confusion_pairs"][0]["true"] == "7"      # not "horse"


def test_discovery_is_recursive(tmp_path):
    (tmp_path / "run1" / "sub").mkdir(parents=True)
    (tmp_path / "run1" / "sub" / "misclassified_1.json").write_text(json.dumps(
        {"n_misclassified": 0, "misclassified_samples": []}))
    assert len(dl.find_all_files(tmp_path, "misclassified_*.json")) == 1
    assert len(dl.load_all_misclassified(tmp_path)) == 1


@pytest.mark.parametrize("n", [0, 1, 4])
def test_small_failure_sets_give_a_valid_report(tmp_path, n):
    import base64
    from io import BytesIO
    from PIL import Image
    buf = BytesIO(); Image.new("RGB", (32, 32), (n * 20, 5, 5)).save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    samples = [make_sample(f"h{i}", i % 3, (i + 1) % 3, image_base64=b64) for i in range(n)]
    mc = tmp_path / "misclassified_t.json"
    mc.write_text(json.dumps({"n_misclassified": n, "misclassified_samples": samples}))
    rep = archetypes.run(mc, tmp_path / "sel" / "r.json", tmp_path / "sel" / "t.png")
    assert rep["counts"]["none"] == n
    assert len(rep["archetypes"]["none"]["typical"]) == min(3, n)
    assert (tmp_path / "sel" / "r.json").exists()


@pytest.mark.parametrize("n", [0, 1, 4])
def test_full_statistics_report_with_few_failures(tmp_path, n):
    """End to end (no VLM): the report must be written for zero, one and four failures."""
    import base64
    from io import BytesIO
    from PIL import Image
    from visiondev.pipeline import DiagnosisConfig, diagnose
    buf = BytesIO(); Image.new("RGB", (32, 32), (9, 9, 9)).save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    samples = [make_sample(f"h{i}", i % 3, (i + 1) % 3, image_base64=b64, epochs_failed=[1], first_failed_epoch=1,
                           epoch=1) for i in range(n)]
    (tmp_path / "misclassified_t.json").write_text(json.dumps(
        {"n_misclassified": n, "classes": {"0": "a", "1": "b", "2": "c"}, "misclassified_samples": samples}))
    (tmp_path / "training_log_t.json").write_text(json.dumps(
        {"summary": {"best_accuracy": 0.7, "best_epoch": 1, "total_epochs": 2, "total_misclassified": n,
                     "final_train_loss": 0.5, "final_val_loss": 0.6, "dataset_info": {"classes": {"0": "a", "1": "b", "2": "c"}}},
         "epochs": [{"epoch": 0, "accuracy": 0.6}, {"epoch": 1, "accuracy": 0.7}]}))
    out = diagnose(tmp_path, DiagnosisConfig(use_vlm=False, rag=True))
    assert out.exists() and out.read_text().strip()
