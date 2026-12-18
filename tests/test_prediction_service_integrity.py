"""Tests for champion verification, configuration loading and inference errors."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.services import prediction_service as ps

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "published-models"


class StubModel:
    """Picklable classifier stand-in."""

    def __init__(self, probabilities=((0.3, 0.7),), classes=(0, 1), features=None):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities, dtype=float)
        if features is not None:
            self.feature_names_in_ = np.asarray(features)

    def predict_proba(self, X):
        return self.probabilities


class BrokenModel(StubModel):
    def predict_proba(self, X):
        raise ValueError("columns are missing")


class NoProbaModel:
    classes_ = np.array([0, 1])


METADATA = {
    "Age": {"type": "numeric"},
    "Gender": {"type": "categorical", "categories": ["Male", "Female"]},
}


def manifest_for(**overrides):
    base = {
        "algorithm": "Stub",
        "feature_names": ["Age", "Gender"],
        "sha256": "a" * 64,
    }
    return {
        "champions": {
            "model_a": {**base, **overrides},
            "model_b": dict(base),
        }
    }


# ---------------------------------------------------------------------------
# Configuration and manifest validation
# ---------------------------------------------------------------------------


def test_load_json(tmp_path):
    good = tmp_path / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    assert ps.load_json(good) == {"a": 1}

    with pytest.raises(FileNotFoundError, match="missing: none.json"):
        ps.load_json(tmp_path / "none.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ps.PredictionServiceError, match="Unable to read"):
        ps.load_json(broken)

    listing = tmp_path / "list.json"
    listing.write_text("[]", encoding="utf-8")
    with pytest.raises(ps.PredictionServiceError, match="Invalid configuration"):
        ps.load_json(listing)


def test_validate_model_manifest_accepts_valid_manifest():
    manifest = manifest_for(sha256="A" * 64)

    assert ps.validate_model_manifest(manifest) is manifest["champions"]


@pytest.mark.parametrize(
    ("manifest", "match"),
    [
        ([], "must be a JSON object"),
        ({}, "definitions are missing"),
        ({"champions": {"model_a": {}}}, "Model A and Model B"),
        ({"champions": {"model_a": [], "model_b": {}}}, "model_a: invalid model"),
        (manifest_for(sha256=None), "invalid SHA-256"),
        (
            {"champions": {"model_a": {"algorithm": "x"}, "model_b": {}}},
            r"missing metadata \['feature_names', 'sha256'\]",
        ),
        (manifest_for(feature_names="Age"), "invalid feature schema"),
        (manifest_for(feature_names=[]), "invalid feature schema"),
        (manifest_for(feature_names=["Age", " "]), "invalid feature schema"),
        (manifest_for(feature_names=["Age", "Age"]), "invalid feature schema"),
        (manifest_for(sha256="a" * 63), "invalid SHA-256"),
        (manifest_for(sha256="g" * 64), "invalid SHA-256"),
    ],
)
def test_validate_model_manifest_errors(manifest, match):
    with pytest.raises(ps.ModelIntegrityError, match=match):
        ps.validate_model_manifest(manifest)


# ---------------------------------------------------------------------------
# Champion loading
# ---------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path):
    """A repository copy with the real published champions."""
    shutil.copytree(PUBLISHED, tmp_path / "published-models")
    return tmp_path


def _write_champion(repo, track, model):
    models_dir = repo / "published-models"
    path = models_dir / f"{track}_champion.joblib"
    joblib.dump(model, path)
    manifest_path = models_dir / "champion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["champions"][track]["sha256"] = ps.sha256_file(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest["champions"][track]["feature_names"]


def test_load_champion_models_from_copy(repo):
    models, manifest = ps.load_champion_models(repo, trusted_source=True)

    assert set(models) == {"model_a", "model_b"}
    assert manifest["champions"]["model_b"]["algorithm"]


def test_load_champion_models_requires_trust(repo):
    with pytest.raises(ps.ModelIntegrityError, match="Trusted artifact source"):
        ps.load_champion_models(repo)


def test_load_champion_models_rejects_symlinked_artifact(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "model.joblib"
    artifact = repo / "published-models" / "model_a_champion.joblib"
    shutil.move(artifact, outside)
    artifact.symlink_to(outside)

    with pytest.raises(ps.ModelIntegrityError, match="model_a: unsafe model path"):
        ps.load_champion_models(repo, trusted_source=True)


def test_load_champion_models_missing_and_tampered(repo):
    artifact = repo / "published-models" / "model_b_champion.joblib"
    original = artifact.read_bytes()

    artifact.unlink()
    with pytest.raises(ps.ModelIntegrityError, match="model_b: published champion"):
        ps.load_champion_models(repo, trusted_source=True)

    artifact.write_bytes(original + b"tampered")
    with pytest.raises(ps.ModelIntegrityError, match="model_b: SHA-256 verification"):
        ps.load_champion_models(repo, trusted_source=True)


def test_load_champion_models_rejects_unloadable_artifact(repo):
    path = repo / "published-models" / "model_a_champion.joblib"
    path.write_bytes(b"not a joblib file")
    manifest_path = repo / "published-models" / "champion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["champions"]["model_a"]["sha256"] = ps.sha256_file(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ps.ModelIntegrityError, match="model_a: model could not be loaded"):
        ps.load_champion_models(repo, trusted_source=True)


def test_load_champion_models_rejects_invalid_models(repo):
    _write_champion(repo, "model_a", NoProbaModel())
    with pytest.raises(ps.ModelIntegrityError, match="predict_proba unavailable"):
        ps.load_champion_models(repo, trusted_source=True)

    _write_champion(repo, "model_a", StubModel(classes=(0, 2)))
    with pytest.raises(ps.ModelIntegrityError, match="positive class 1"):
        ps.load_champion_models(repo, trusted_source=True)

    _write_champion(repo, "model_a", StubModel(features=["Other"]))
    with pytest.raises(ps.ModelIntegrityError, match="fitted feature schema mismatch"):
        ps.load_champion_models(repo, trusted_source=True)


def test_load_champion_models_accepts_models_without_feature_names(repo):
    _write_champion(repo, "model_a", StubModel())

    models, _ = ps.load_champion_models(repo, trusted_source=True)

    assert isinstance(models["model_a"], StubModel)


# ---------------------------------------------------------------------------
# Input validation and inference
# ---------------------------------------------------------------------------


def test_validate_customer_input_normalises_values():
    frame = ps.validate_customer_input(
        {"Age": " ", "Gender": "  Female "}, METADATA, ["Age", "Gender"]
    )
    assert np.isnan(frame.loc[0, "Age"])
    assert frame.loc[0, "Gender"] == "Female"

    frame = ps.validate_customer_input(
        {"Age": None, "Gender": None}, METADATA, ["Age", "Gender"]
    )
    assert np.isnan(frame.loc[0, "Age"])
    assert np.isnan(frame.loc[0, "Gender"])

    frame = ps.validate_customer_input(
        {"Age": "40", "Gender": "  "}, METADATA, ["Age", "Gender"]
    )
    assert frame.loc[0, "Age"] == 40.0
    assert np.isnan(frame.loc[0, "Gender"])

    open_categories = {"Gender": {"type": "categorical"}}
    frame = ps.validate_customer_input({"Gender": "Other"}, open_categories, ["Gender"])
    assert frame.loc[0, "Gender"] == "Other"


@pytest.mark.parametrize(
    ("data", "metadata", "match"),
    [
        ([("Age", 1)], METADATA, "must be a dictionary"),
        ({"Age": 1}, None, "Feature metadata is invalid"),
        ({"Age": 1}, {"Gender": METADATA["Gender"]}, "Missing feature metadata: Age"),
        ({"Age": [1]}, METADATA, "Age must contain a valid number"),
        ({"Age": 1, "Gender": 3}, METADATA, "Gender must be a text category"),
        ({"Age": 1}, {"Age": {"type": "date"}}, "Unsupported feature type for Age"),
    ],
)
def test_validate_customer_input_errors(data, metadata, match):
    expected = list(data) if isinstance(data, dict) else ["Age"]

    with pytest.raises(ps.InputValidationError, match=match):
        ps.validate_customer_input(data, metadata, expected)


def test_predict_customer_results():
    customer = {"Age": 40, "Gender": "Male"}

    likely = ps.predict_customer(StubModel(), customer, METADATA, ["Age", "Gender"])
    assert likely == {
        "purchase_probability": 0.7,
        "non_purchase_probability": pytest.approx(0.3),
        "predicted_class": 1,
        "predicted_label": "Likely Purchaser",
        "decision_threshold": 0.5,
    }

    reordered = StubModel(probabilities=[[0.7, 0.3]], classes=(1, 0))
    unlikely = ps.predict_customer(
        reordered, customer, METADATA, ["Age", "Gender"], threshold="0.4"
    )
    assert unlikely["purchase_probability"] == 0.7
    assert unlikely["predicted_class"] == 1

    strict = ps.predict_customer(
        StubModel(), customer, METADATA, ["Age", "Gender"], threshold=0.9
    )
    assert strict["predicted_label"] == "Unlikely Purchaser"


@pytest.mark.parametrize(
    ("threshold", "match"),
    [
        ("high", "must be numeric"),
        (None, "must be numeric"),
        (0, "between 0 and 1"),
        (float("nan"), "between 0 and 1"),
    ],
)
def test_predict_customer_threshold_errors(threshold, match):
    with pytest.raises(ps.InputValidationError, match=match):
        ps.predict_customer(StubModel(), {}, {}, [], threshold=threshold)


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (StubModel(classes=(0, 2), probabilities=[[0.5, 0.5]]), "Positive class"),
        (StubModel(probabilities=[[0.2, 0.3, 0.5]]), "output shape"),
        (StubModel(probabilities=[[0.5, np.nan]]), "invalid probability"),
        (StubModel(probabilities=[[-0.5, 1.5]]), "invalid probability"),
        (BrokenModel(), "Prediction could not be completed"),
    ],
)
def test_predict_customer_inference_errors(model, match):
    with pytest.raises(ps.ModelInferenceError, match=match):
        ps.predict_customer(model, {"Age": 30}, METADATA, ["Age"])
