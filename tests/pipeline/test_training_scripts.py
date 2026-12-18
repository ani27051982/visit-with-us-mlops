"""Tests for scripts/train_models.py and scripts/validate_artifacts.py."""

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from tests.pipeline.scripts_helpers import (
    load_script,
    run_as_script,
    run_main,
    tourism_frame,
    write_config,
)


@pytest.fixture
def train():
    return load_script("train_models")


@pytest.fixture
def validate():
    return load_script("validate_artifacts")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Prepared feature/target files built by the real prepare_data.py."""
    root = tmp_path_factory.mktemp("prepared")
    data = root / "tourism.csv"
    tourism_frame(rows=120).to_csv(data, index=False)
    config = write_config(root / "pipeline.json")
    prepare = load_script("prepare_data")
    with pytest.MonkeyPatch.context() as mp:
        run_main(
            prepare,
            mp,
            "--data",
            data,
            "--config",
            config,
            "--output",
            root / "prepared",
        )
    return root / "prepared", config


@pytest.fixture(scope="module")
def trained(prepared, tmp_path_factory):
    """One real end-to-end training run with a single tuning iteration."""
    prepared_dir, config = prepared
    output = tmp_path_factory.mktemp("training")
    with pytest.MonkeyPatch.context() as mp:
        run_main(
            load_script("train_models"),
            mp,
            "--prepared",
            prepared_dir,
            "--config",
            config,
            "--output",
            output,
            "--iterations",
            1,
        )
    return output


class BrokenModel:
    """Champion whose probabilities are not finite."""

    def predict_proba(self, X):
        return np.full((len(X), 2), np.nan)


class FakeSearch:
    """Stand-in for RandomizedSearchCV with a chosen best score."""

    best_score = 1.0
    estimator_factory = None

    def __init__(self, estimator, param_distributions, n_iter, **kwargs):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter

    def fit(self, X, y):
        self.best_score_ = self.best_score
        self.best_params_ = {"fake": True}
        factory = self.estimator_factory or (lambda est: clone(est).fit(X, y))
        self.best_estimator_ = factory(self.estimator)
        return self


def test_build_pipeline(train):
    features = pd.DataFrame({"age": [30.0, np.nan], "job": ["a", None]})

    pipeline = train.build_pipeline(features, train.LogisticRegression())
    transformers = pipeline.named_steps["preprocessor"].transformers
    assert [(name, cols) for name, _, cols in transformers] == [
        ("numeric", ["age"]),
        ("categorical", ["job"]),
    ]

    numeric_only = train.build_pipeline(features[["age"]], train.DummyClassifier())
    assert len(numeric_only.named_steps["preprocessor"].transformers) == 1

    with pytest.raises(ValueError, match="No eligible"):
        train.build_pipeline(features.iloc[:, :0], train.DummyClassifier())


def test_training_produces_valid_champions(trained, train):
    manifest = json.loads((trained / "champion_manifest.json").read_text())
    experiments = json.loads((trained / "experiments.json").read_text())

    assert set(manifest["champions"]) == {"model_a", "model_b"}
    assert manifest["training_records"] == 96
    assert manifest["dataset_version"] == "1.0.0"
    for track, champion in manifest["champions"].items():
        artifact = trained / f"{track}_champion.joblib"
        assert champion["sha256"] == train.sha256_file(artifact)
        assert champion["algorithm"] in {"LogisticRegression", "RandomForest"}
        assert champion["cv_average_precision"] > 0.25
        model = joblib.load(artifact)
        assert list(model.feature_names_in_) == champion["feature_names"]

    assert "DurationOfPitch" not in manifest["champions"]["model_b"]["feature_names"]
    variants = [(e["track"], e["variant"]) for e in experiments]
    assert variants.count(("model_a", "baseline")) == 3
    assert variants.count(("model_b", "tuned")) == 1


def test_tuned_champion_is_used(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared
    monkeypatch.setattr(train, "RandomizedSearchCV", FakeSearch)

    run_main(
        train,
        monkeypatch,
        "--prepared",
        prepared_dir,
        "--config",
        config,
        "--output",
        tmp_path,
    )

    manifest = json.loads((tmp_path / "champion_manifest.json").read_text())
    assert {c["variant"] for c in manifest["champions"].values()} == {"tuned"}
    assert {c["cv_average_precision"] for c in manifest["champions"].values()} == {1.0}


def test_baseline_champion_is_refit(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared

    class LowSearch(FakeSearch):
        best_score = 0.0

    monkeypatch.setattr(train, "RandomizedSearchCV", LowSearch)

    run_main(
        train,
        monkeypatch,
        "--prepared",
        prepared_dir,
        "--config",
        config,
        "--output",
        tmp_path,
    )

    manifest = json.loads((tmp_path / "champion_manifest.json").read_text())
    assert {c["variant"] for c in manifest["champions"].values()} == {"baseline"}
    model = joblib.load(tmp_path / "model_a_champion.joblib")
    assert hasattr(model, "classes_")  # fitted before saving


def test_quality_gate_rejects_weak_champions(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared

    class LowSearch(FakeSearch):
        best_score = 0.0

    def weak_cross_validate(*args, **kwargs):
        return {
            "test_average_precision": np.array([0.1, 0.1]),
            "test_roc_auc": np.array([0.5, 0.5]),
            "test_f1": np.array([0.0, 0.0]),
        }

    monkeypatch.setattr(train, "RandomizedSearchCV", LowSearch)
    monkeypatch.setattr(train, "cross_validate", weak_cross_validate)

    with pytest.raises(RuntimeError, match="model_a: champion failed"):
        run_main(
            train,
            monkeypatch,
            "--prepared",
            prepared_dir,
            "--config",
            config,
            "--output",
            tmp_path,
        )
    assert not (tmp_path / "champion_manifest.json").exists()


def test_invalid_probabilities_are_rejected(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared

    class BrokenSearch(FakeSearch):
        estimator_factory = staticmethod(lambda est: BrokenModel())

    monkeypatch.setattr(train, "RandomizedSearchCV", BrokenSearch)

    with pytest.raises(RuntimeError, match="model_a: invalid prediction"):
        run_main(
            train,
            monkeypatch,
            "--prepared",
            prepared_dir,
            "--config",
            config,
            "--output",
            tmp_path,
        )


def test_training_argument_and_config_errors(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared

    def run(*args):
        run_main(train, monkeypatch, "--output", tmp_path / "out", *args)

    with pytest.raises(ValueError, match="iterations must be positive"):
        run("--iterations", 0)
    with pytest.raises(FileNotFoundError, match="configuration missing"):
        run("--config", tmp_path / "none.json")

    one_fold = write_config(tmp_path / "one.json", cv_folds=1)
    with pytest.raises(ValueError, match="two folds"):
        run("--config", one_fold, "--prepared", prepared_dir)

    with pytest.raises(FileNotFoundError, match="target is missing"):
        run("--config", config, "--prepared", tmp_path)


def _prepared_copy(prepared_dir, tmp_path, target=None, features=None):
    """Copy prepared files, optionally replacing the target or model_a features."""
    out = tmp_path / "prepared"
    for track in ("model_a", "model_b"):
        (out / track).mkdir(parents=True)
        frame = pd.read_csv(prepared_dir / track / "train_features.csv")
        if track == "model_a" and features is not None:
            frame = features(frame)
        frame.to_csv(out / track / "train_features.csv", index=False)
    y = pd.read_csv(prepared_dir / "train_target.csv")
    if target is not None:
        y = target(y)
    y.to_csv(out / "train_target.csv", index=False)
    return out


@pytest.mark.parametrize(
    ("target", "features", "error", "match"),
    [
        (
            lambda y: y.assign(ProdTaken=[np.nan] + list(y.ProdTaken[1:])),
            None,
            ValueError,
            "missing values",
        ),
        (lambda y: y.assign(ProdTaken=0), None, ValueError, "classes 0 and 1"),
        (
            lambda y: y.assign(ProdTaken=[1] + [0] * (len(y) - 1)),
            None,
            ValueError,
            "Insufficient minority",
        ),
        (None, lambda X: X.iloc[:0], ValueError, "features are empty"),
        (None, lambda X: X.iloc[:-1], ValueError, "row mismatch"),
        (None, lambda X: X.assign(CustomerID=1), ValueError, "leakage"),
    ],
)
def test_training_rejects_bad_prepared_data(
    train, prepared, monkeypatch, tmp_path, target, features, error, match
):
    prepared_dir, config = prepared
    bad = _prepared_copy(prepared_dir, tmp_path, target, features)

    with pytest.raises(error, match=match):
        run_main(
            train,
            monkeypatch,
            "--prepared",
            bad,
            "--config",
            config,
            "--output",
            tmp_path / "out",
        )


def test_training_requires_feature_files(train, prepared, monkeypatch, tmp_path):
    prepared_dir, config = prepared
    bad = _prepared_copy(prepared_dir, tmp_path)
    (bad / "model_a" / "train_features.csv").unlink()

    with pytest.raises(FileNotFoundError, match="model_a: prepared features"):
        run_main(
            train,
            monkeypatch,
            "--prepared",
            bad,
            "--config",
            config,
            "--output",
            tmp_path / "out",
        )


def test_training_entry_point(prepared, monkeypatch, tmp_path, caplog):
    prepared_dir, config = prepared

    with pytest.raises(ValueError):
        run_as_script("train_models", monkeypatch, "--iterations", 0)
    assert "Automated model training failed." in caplog.text

    monkeypatch.setattr("sklearn.model_selection.RandomizedSearchCV", FakeSearch)
    run_as_script(
        "train_models",
        monkeypatch,
        "--prepared",
        prepared_dir,
        "--config",
        config,
        "--output",
        tmp_path,
    )
    assert (tmp_path / "champion_manifest.json").is_file()


# ---------------------------------------------------------------------------
# validate_artifacts.py
# ---------------------------------------------------------------------------


@pytest.fixture
def training_copy(trained, tmp_path):
    target = tmp_path / "training"
    target.mkdir()
    for path in trained.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    return target


def _manifest(directory):
    return json.loads((directory / "champion_manifest.json").read_text())


def _write_manifest(directory, manifest):
    (directory / "champion_manifest.json").write_text(json.dumps(manifest))


def test_validate_trained_artifacts(validate, training_copy, monkeypatch, tmp_path, capsys):
    output = tmp_path / "validation"

    run_main(validate, monkeypatch, "--training", training_copy, "--output", output)

    report = json.loads((output / "validation_report.json").read_text())
    assert report["status"] == "PASSED"
    assert report["artifact_count"] == 2
    manifest = _manifest(training_copy)
    for track in ("model_a", "model_b"):
        result = report["models"][track]
        assert result["artifact"] == f"{track}_champion.joblib"
        assert result["sha256"] == manifest["champions"][track]["sha256"]
        assert result["feature_count"] == len(manifest["champions"][track]["feature_names"])
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda m, d: m["champions"].pop("model_b"), ValueError, "Both champion"),
        (
            lambda m, d: (d / "model_a_champion.joblib").unlink(),
            FileNotFoundError,
            "Missing champion artifact: model_a",
        ),
        (
            lambda m, d: m["champions"]["model_a"].update(sha256="xyz"),
            ValueError,
            "invalid SHA-256",
        ),
        (
            lambda m, d: m["champions"]["model_b"].update(sha256="0" * 64),
            RuntimeError,
            "model_b: artifact checksum mismatch",
        ),
        (
            lambda m, d: m["champions"]["model_a"].update(feature_names=["a", "a"]),
            ValueError,
            "invalid feature schema",
        ),
        (
            lambda m, d: m["champions"]["model_a"].update(feature_names=[]),
            ValueError,
            "invalid feature schema",
        ),
        (
            lambda m, d: m["champions"]["model_a"].update(cv_average_precision=1.5),
            ValueError,
            "invalid Average Precision",
        ),
        (
            lambda m, d: m["champions"]["model_a"].update(
                cv_average_precision=math.inf
            ),
            ValueError,
            "invalid Average Precision",
        ),
    ],
)
def test_validate_rejects_bad_artifacts(
    validate, training_copy, monkeypatch, tmp_path, change, error, match
):
    manifest = _manifest(training_copy)
    change(manifest, training_copy)
    _write_manifest(training_copy, manifest)

    with pytest.raises(error, match=match):
        run_main(
            validate,
            monkeypatch,
            "--training",
            training_copy,
            "--output",
            tmp_path / "validation",
        )
    assert not (tmp_path / "validation").exists()


def test_validate_rejects_symlinked_artifacts(
    validate, training_copy, monkeypatch, tmp_path
):
    outside = tmp_path / "elsewhere.joblib"
    artifact = training_copy / "model_a_champion.joblib"
    outside.write_bytes(artifact.read_bytes())
    artifact.unlink()
    artifact.symlink_to(outside)

    with pytest.raises(ValueError, match="Unsafe model artifact path"):
        run_main(validate, monkeypatch, "--training", training_copy)


def test_validate_entry_point(training_copy, monkeypatch, tmp_path, caplog):
    output = tmp_path / "entry"
    run_as_script(
        "validate_artifacts", monkeypatch, "--training", training_copy, "--output", output
    )
    assert json.loads((output / "validation_report.json").read_text())["status"] == "PASSED"

    with pytest.raises(FileNotFoundError, match="manifest is missing"):
        run_as_script("validate_artifacts", monkeypatch, "--training", tmp_path / "none")
    assert "Artifact validation failed." in caplog.text
