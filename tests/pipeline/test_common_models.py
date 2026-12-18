"""Tests for src/utils/common.py: evaluation, artifacts and experiment tracking."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.utils import common as c


class ProbaModel:
    """Minimal classifier returning fixed probabilities."""

    def __init__(self, probabilities, classes=(0, 1)):
        self.classes_ = np.asarray(classes)
        self._probabilities = np.asarray(probabilities, dtype=float)

    def predict(self, X):
        return (self._probabilities[:, -1] >= 0.5).astype(int)

    def predict_proba(self, X):
        return self._probabilities


class FailingModel(ProbaModel):
    def predict_proba(self, X):
        raise ValueError("feature mismatch")


@pytest.fixture
def fitted_model():
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    y = np.array([0, 0, 0, 1, 1, 1])
    return LogisticRegression().fit(X, y), X, y


# ---------------------------------------------------------------------------
# Probabilities and metrics
# ---------------------------------------------------------------------------


def test_get_positive_probabilities_uses_class_order():
    model = ProbaModel([[0.8, 0.2], [0.3, 0.7]], classes=(1, 0))

    np.testing.assert_allclose(c.get_positive_probabilities(model, None), [0.8, 0.3])


def test_get_positive_probabilities_errors():
    with pytest.raises(c.ModelEvaluationError, match="predict_proba"):
        c.get_positive_probabilities(object(), None)

    class NotFitted:
        def predict_proba(self, X):
            return X

    with pytest.raises(c.ModelEvaluationError, match="not fitted"):
        c.get_positive_probabilities(NotFitted(), None)

    with pytest.raises(c.ModelEvaluationError, match="Positive class 1"):
        c.get_positive_probabilities(ProbaModel([[1.0]], classes=(0,)), None)

    with pytest.raises(c.ModelEvaluationError, match="feature mismatch"):
        c.get_positive_probabilities(FailingModel([[0.5, 0.5]]), None)

    with pytest.raises(c.ModelEvaluationError, match="output shape"):
        c.get_positive_probabilities(ProbaModel([0.5, 0.5]), None)

    with pytest.raises(c.ModelEvaluationError, match="no records"):
        c.get_positive_probabilities(ProbaModel(np.empty((0, 2))), None)

    with pytest.raises(c.ModelEvaluationError, match="Non-finite"):
        c.get_positive_probabilities(ProbaModel([[0.5, np.nan]]), None)

    with pytest.raises(c.ModelEvaluationError, match=r"within \[0, 1\]"):
        c.get_positive_probabilities(ProbaModel([[-0.2, 1.2]]), None)


def test_calculate_classification_metrics_values():
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]

    metrics = c.calculate_classification_metrics(y, p, threshold=0.5)

    assert metrics["sample_count"] == 4
    assert metrics["positive_count"] == 2
    assert metrics["negative_count"] == 2
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["brier_score"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)
    assert set(metrics["classification_report"]) >= {"Purchased", "Not Purchased"}
    json.dumps(metrics)  # JSON-compatible


def test_calculate_classification_metrics_single_class():
    metrics = c.calculate_classification_metrics([1, 1], [0.7, 0.9])

    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["recall"] == 1.0


@pytest.mark.parametrize(
    ("y", "p", "threshold", "error", "match"),
    [
        ([0, 1], [0.1, 0.9], 1.0, ValueError, "threshold"),
        ([[0, 1]], [0.1, 0.9], 0.5, c.ModelEvaluationError, "1-dimensional"),
        ([], [], 0.5, c.ModelEvaluationError, "nonzero lengths"),
        ([0, 1], [0.1], 0.5, c.ModelEvaluationError, "nonzero lengths"),
        ([0, 2], [0.1, 0.9], 0.5, c.ModelEvaluationError, "0/1 labels"),
        ([0, 1], [0.1, np.inf], 0.5, c.ModelEvaluationError, "non-finite"),
        ([0, 1], [0.1, 1.5], 0.5, c.ModelEvaluationError, "between 0 and 1"),
    ],
)
def test_calculate_classification_metrics_errors(y, p, threshold, error, match):
    with pytest.raises(error, match=match):
        c.calculate_classification_metrics(y, p, threshold)


def test_evaluate_classifier(fitted_model):
    model, X, y = fitted_model

    metrics = c.evaluate_classifier(model, X, y)

    assert metrics["accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_evaluate_and_optimize_thresholds():
    y = [0, 0, 1, 1]
    p = [0.1, 0.35, 0.4, 0.9]

    table = c.evaluate_thresholds(y, p)
    assert list(table.columns) == [
        "threshold",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
    ]
    assert table["threshold"].iloc[0] == 0.10
    assert table["threshold"].iloc[-1] == 0.90

    best = c.optimize_decision_threshold(y, p, metric="f1", thresholds=[0.3, 0.38, 0.6])
    assert best["best_threshold"] == 0.38
    assert best["best_validation_score"] == 1.0
    assert "distance_from_default" not in best["threshold_comparison"].columns

    # Ties resolve to the threshold closest to 0.5.
    tie = c.optimize_decision_threshold([0, 1], [0.1, 0.9], thresholds=[0.2, 0.45, 0.8])
    assert tie["best_threshold"] == 0.45

    with pytest.raises(ValueError, match="Unsupported threshold metric"):
        c.optimize_decision_threshold(y, p, metric="auc")


def test_predict_customer_purchase(fitted_model):
    model, X, _ = fitted_model

    single = c.predict_customer_purchase(model, {"x": 5.0})
    assert single.loc[0, "predicted_class"] == 1
    assert single.loc[0, "prediction_label"] == "Likely to Purchase"

    batch = c.predict_customer_purchase(model, X, threshold=0.99)
    assert list(batch.index) == list(X.index)
    assert set(batch["prediction_label"]) == {"Unlikely to Purchase"}
    assert batch["purchase_probability"].between(0, 1).all()

    with pytest.raises(ValueError, match="threshold"):
        c.predict_customer_purchase(model, X, threshold=0)
    with pytest.raises(TypeError):
        c.predict_customer_purchase(model, [1, 2])
    with pytest.raises(ValueError, match="cannot be empty"):
        c.predict_customer_purchase(model, X.iloc[:0])
    with pytest.raises(ValueError, match="Duplicate"):
        c.predict_customer_purchase(model, pd.concat([X, X], axis=1))


def test_compare_model_results():
    comparison = c.compare_model_results(
        {
            "a": {"average_precision": 0.6, "f1": 0.5},
            "b": {"average_precision": 0.8},
            "c": {},
        }
    )

    assert list(comparison["model"]) == ["b", "a", "c"]
    assert comparison.loc[1, "f1"] == 0.5
    assert pd.isna(comparison.loc[0, "f1"])

    with pytest.raises(ValueError):
        c.compare_model_results({})
    with pytest.raises(TypeError, match="'a'"):
        c.compare_model_results({"a": [1]})


# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------


def test_save_validate_and_load_model(tmp_path, fitted_model):
    model, X, _ = fitted_model
    path = tmp_path / "models" / "model.joblib"

    metadata = c.save_model(model, path)

    assert metadata["path"] == str(path)
    assert metadata["size_bytes"] == path.stat().st_size > 0
    assert metadata["sha256"] == c.sha256_file(path)
    assert not list(path.parent.glob(".model_tmp_*"))

    check = c.validate_model_artifact(path, expected_sha256=metadata["sha256"].upper())
    assert check["valid"] is True

    loaded = c.load_model(path, expected_sha256=metadata["sha256"], trusted_source=True)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_save_model_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(c.joblib, "dump", lambda model, path: None)
    with pytest.raises(c.ArtifactError, match="Serialized model artifact is empty"):
        c.save_model(object(), tmp_path / "empty.joblib")
    assert not list(tmp_path.glob(".model_tmp_*"))

    def failing_dump(model, path):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(c.joblib, "dump", failing_dump)
    real_unlink = type(tmp_path).unlink
    monkeypatch.setattr(
        type(tmp_path),
        "unlink",
        lambda self, missing_ok=False: (_ for _ in ()).throw(OSError("busy")),
    )
    with pytest.raises(c.ArtifactError, match="disk full"):
        c.save_model(object(), tmp_path / "broken.joblib")
    monkeypatch.setattr(type(tmp_path), "unlink", real_unlink)


def test_validate_model_artifact_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        c.validate_model_artifact(tmp_path / "missing.joblib")

    empty = tmp_path / "empty.joblib"
    empty.write_bytes(b"")
    with pytest.raises(c.ArtifactError, match="empty"):
        c.validate_model_artifact(empty)

    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"model")
    with pytest.raises(c.ArtifactError, match="checksum mismatch"):
        c.validate_model_artifact(artifact, expected_sha256="0" * 64)


def test_load_model_errors(tmp_path):
    with pytest.raises(c.ArtifactError, match="trusted_source=False"):
        c.load_model(tmp_path / "any.joblib")

    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"not a pickle")
    with pytest.raises(c.ArtifactError, match="Unable to deserialize"):
        c.load_model(garbage, trusted_source=True)

    not_model = tmp_path / "dict.joblib"
    joblib.dump({"a": 1}, not_model)
    with pytest.raises(c.ArtifactError, match="predict"):
        c.load_model(not_model, trusted_source=True)


# ---------------------------------------------------------------------------
# Experiment tracking and reports
# ---------------------------------------------------------------------------


def test_save_and_load_experiment_results(tmp_path):
    path = tmp_path / "tracking" / "experiments.csv"

    first = c.save_experiment_results(
        {"model": "a", "params": {"C": 1.0}, "tags": ["x"], "f1": 0.5},
        path,
        experiment_id="exp-1",
    )
    second = c.save_experiment_results({"model": "b", "f1": 0.7}, path)

    assert first == {"experiment_id": "exp-1", "path": str(path), "total_experiments": 1}
    assert second["experiment_id"].startswith("exp_")
    assert second["total_experiments"] == 2

    loaded = c.load_experiment_results(path)
    assert list(loaded["model"]) == ["a", "b"]
    assert json.loads(loaded.loc[0, "params"]) == {"C": 1.0}
    assert json.loads(loaded.loc[0, "tags"]) == ["x"]
    assert not list(path.parent.glob(".experiment_tmp_*"))

    with pytest.raises(c.ArtifactError, match="Duplicate experiment ID"):
        c.save_experiment_results({"model": "c"}, path, experiment_id="exp-1")


def test_save_experiment_results_errors(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        c.save_experiment_results({}, tmp_path / "x.csv")

    without_ids = tmp_path / "legacy.csv"
    without_ids.write_text("model\nold\n")
    result = c.save_experiment_results({"model": "new"}, without_ids, "e")
    assert result["total_experiments"] == 2

    def failing_replace(src, dst):
        raise OSError("read-only")

    monkeypatch.setattr(c.os, "replace", failing_replace)
    with pytest.raises(c.ArtifactError, match="read-only"):
        c.save_experiment_results({"model": "x"}, tmp_path / "ro.csv")
    assert not list(tmp_path.glob(".experiment_tmp_*"))


def test_load_experiment_results_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        c.load_experiment_results(tmp_path / "missing.csv")

    bad = tmp_path / "bad.csv"
    bad.write_text('a,b\n1,"2\n')
    with pytest.raises(c.ArtifactError, match="Unable to load experiment"):
        c.load_experiment_results(bad)


def test_generate_pipeline_report(tmp_path):
    out = tmp_path / "report.json"

    report = c.generate_pipeline_report(
        "Visit", "model_a", {"f1": 0.8}, {"sha256": "abc"}, output_path=out
    )

    assert report["model"] == "model_a"
    assert report["artifact"] == {"sha256": "abc"}
    assert json.loads(out.read_text())["metrics"] == {"f1": 0.8}
    assert c.generate_pipeline_report("p", "m", {})["artifact"] is None

    with pytest.raises(TypeError):
        c.generate_pipeline_report("p", "m", [])


def test_update_artifact_manifest(tmp_path):
    manifest_path = tmp_path / "manifest.json"

    first = c.update_artifact_manifest("model_a", {"sha256": "1"}, manifest_path)
    assert first["project"] == "Visit with Us — Enterprise MLOps"

    c.update_artifact_manifest("model_b", {"sha256": "2"}, manifest_path)
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(stored["artifacts"]) == {"model_a", "model_b"}
    assert stored["artifacts"]["model_b"]["sha256"] == "2"
    assert "registered_at_utc" in stored["artifacts"]["model_a"]

    bare = tmp_path / "bare.json"
    bare.write_text("{}")
    assert "model" in c.update_artifact_manifest("model", {}, bare)["artifacts"]

    with pytest.raises(ValueError):
        c.update_artifact_manifest("", {}, manifest_path)
    with pytest.raises(TypeError):
        c.update_artifact_manifest("m", "meta", manifest_path)
