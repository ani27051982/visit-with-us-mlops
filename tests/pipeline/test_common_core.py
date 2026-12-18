"""Tests for src/utils/common.py: configuration, I/O, data quality and splits."""

import json
import logging
import os

import numpy as np
import pandas as pd
import pytest

from src.utils import common as c


# ---------------------------------------------------------------------------
# Logging and exceptions
# ---------------------------------------------------------------------------


def test_exception_hierarchy():
    for exc in (
        c.ConfigurationError,
        c.DatasetValidationError,
        c.ArtifactError,
        c.ModelEvaluationError,
    ):
        assert issubclass(exc, c.MLOpsError)


def test_get_logger_names():
    assert c.get_logger().name == "visit_with_us_mlops"
    assert c.get_logger("custom").name == "custom"


def test_log_and_raise_logs_then_raises(caplog):
    logger = logging.getLogger("test-log-and-raise")

    with caplog.at_level(logging.ERROR, logger="test-log-and-raise"):
        with pytest.raises(c.ConfigurationError, match="bad config"):
            c.log_and_raise("bad config", c.ConfigurationError, logger)

    assert caplog.records[0].getMessage() == "bad config"

    with pytest.raises(c.MLOpsError, match="no logger"):
        c.log_and_raise("no logger")


# ---------------------------------------------------------------------------
# Directories, JSON and checksums
# ---------------------------------------------------------------------------


def test_ensure_directory_creates_nested_paths(tmp_path):
    target = tmp_path / "a" / "b"

    assert c.ensure_directory(target) == target
    assert target.is_dir()
    assert c.ensure_directory(target) == target  # idempotent


def test_ensure_directory_errors(tmp_path, monkeypatch):
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(c.ArtifactError, match="Unable to create directory"):
        c.ensure_directory(blocker / "child")

    # mkdir "succeeds" but the path is still not a directory.
    monkeypatch.setattr(type(blocker), "mkdir", lambda self, **kw: None)
    with pytest.raises(c.ArtifactError, match="Directory validation failed"):
        c.ensure_directory(tmp_path / "never-created")


def test_load_json_round_trip_and_errors(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert c.load_json(good) == {"a": 1}

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        c.load_json(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(c.ConfigurationError, match="Invalid JSON configuration"):
        c.load_json(bad)

    array = tmp_path / "array.json"
    array.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(c.ConfigurationError, match="must contain a JSON object"):
        c.load_json(array)


def test_load_json_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / "cfg.json"
    path.write_text("{}", encoding="utf-8")

    def broken_open(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(type(path), "open", broken_open)

    with pytest.raises(c.ConfigurationError, match="Unable to read configuration"):
        c.load_json(path)


def test_validate_config():
    full = {
        k: {}
        for k in [
            "project",
            "dataset",
            "models",
            "training",
            "evaluation",
            "logging",
            "deployment",
        ]
    }
    assert c.validate_config(full) is True
    assert c.validate_config({"x": 1}, required_sections=["x"]) is True

    with pytest.raises(c.ConfigurationError, match="must be a dictionary"):
        c.validate_config([])
    with pytest.raises(c.ConfigurationError, match="cannot be empty"):
        c.validate_config({})
    with pytest.raises(c.ConfigurationError, match=r"\['training'\]"):
        c.validate_config({"project": {}}, required_sections=["project", "training"])


def test_save_json_writes_atomically(tmp_path):
    destination = tmp_path / "out" / "report.json"

    assert c.save_json({"name": "Visit with Us — MLOps", "n": 2}, destination) == (
        destination
    )

    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "name": "Visit with Us — MLOps",
        "n": 2,
    }
    assert not list(destination.parent.glob(".mlops_tmp_*"))


def test_save_json_rejects_unserialisable_data(tmp_path):
    with pytest.raises(c.ArtifactError, match="Unable to save JSON file"):
        c.save_json({"bad": float("nan")}, tmp_path / "nan.json")
    with pytest.raises(c.ArtifactError):
        c.save_json({"bad": object()}, tmp_path / "obj.json")
    assert not (tmp_path / "nan.json").exists()


def test_save_json_cleans_up_temporary_file(tmp_path, monkeypatch):
    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(c.os, "replace", failing_replace)

    with pytest.raises(c.ArtifactError, match="disk full"):
        c.save_json({"a": 1}, tmp_path / "x.json")

    assert not list(tmp_path.glob(".mlops_tmp_*"))


def test_save_json_ignores_cleanup_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(
        c.os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("replace"))
    )
    real_unlink = type(tmp_path).unlink

    def failing_unlink(self, missing_ok=False):
        raise OSError("cannot unlink")

    monkeypatch.setattr(type(tmp_path), "unlink", failing_unlink)

    with pytest.raises(c.ArtifactError, match="replace"):
        c.save_json({"a": 1}, tmp_path / "x.json")

    monkeypatch.setattr(type(tmp_path), "unlink", real_unlink)


def test_sha256_file(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    assert c.sha256_file(path) == expected
    assert c.sha256_file(path, chunk_size=1) == expected

    with pytest.raises(FileNotFoundError, match="Cannot calculate checksum"):
        c.sha256_file(tmp_path / "nope")
    with pytest.raises(ValueError, match="chunk_size"):
        c.sha256_file(path, chunk_size=0)


def test_sha256_file_read_error(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    monkeypatch.setattr(
        type(path), "open", lambda self, mode: (_ for _ in ()).throw(OSError("io"))
    )

    with pytest.raises(c.ArtifactError, match="Unable to calculate SHA-256"):
        c.sha256_file(path)


# ---------------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------------


@pytest.fixture
def customers():
    return pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Age": [25, 32, 41, 29, 55, 38, 47, 30, 36, 60],
            "Occupation": ["Salaried", "Business"] * 5,
            "ProdTaken": [0, 1, 0, 1, 0, 1, 0, 0, 1, 0],
        }
    )


def test_load_dataset(tmp_path, customers):
    path = tmp_path / "customers.csv"
    customers.to_csv(path, index=False)

    loaded = c.load_dataset(path)

    pd.testing.assert_frame_equal(loaded, customers)
    assert list(c.load_dataset(path, usecols=["Age"]).columns) == ["Age"]


def test_load_dataset_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        c.load_dataset(tmp_path / "missing.csv")

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(c.DatasetValidationError, match="Dataset file is empty"):
        c.load_dataset(empty)

    header_only = tmp_path / "header.csv"
    header_only.write_text("a,b\n")
    with pytest.raises(c.DatasetValidationError, match="contains no records"):
        c.load_dataset(header_only)

    latin = tmp_path / "latin.csv"
    latin.write_bytes("name\ncaf\xe9\n".encode("latin-1"))
    with pytest.raises(c.DatasetValidationError, match="Unable to load dataset"):
        c.load_dataset(latin)


def test_validate_schema(customers):
    columns = list(customers.columns)

    result = c.validate_schema(customers, columns, "ProdTaken")

    assert result == {
        "valid": True,
        "row_count": 10,
        "column_count": 4,
        "missing_columns": [],
        "unexpected_columns": [],
    }
    extra = c.validate_schema(
        customers, columns[:-1] + ["ProdTaken"], "ProdTaken", allow_extra_columns=True
    )
    assert extra["valid"]


def test_validate_schema_errors(customers):
    columns = list(customers.columns)

    with pytest.raises(TypeError):
        c.validate_schema([], columns, "ProdTaken")
    with pytest.raises(c.DatasetValidationError, match="dataset is empty"):
        c.validate_schema(pd.DataFrame(), columns, "ProdTaken")

    duplicated = pd.concat([customers, customers[["Age"]]], axis=1)
    with pytest.raises(c.DatasetValidationError, match=r"Duplicate column names.*Age"):
        c.validate_schema(duplicated, columns, "ProdTaken")

    with pytest.raises(c.DatasetValidationError, match="Missing required columns"):
        c.validate_schema(customers, columns + ["Income"], "ProdTaken")

    with pytest.raises(c.DatasetValidationError, match="Unexpected dataset columns"):
        c.validate_schema(customers, ["Age", "ProdTaken"], "ProdTaken")

    with pytest.raises(c.DatasetValidationError, match="Target column 'Label'"):
        c.validate_schema(customers, columns, "Label", allow_extra_columns=True)


def test_validate_binary_target(customers):
    result = c.validate_binary_target(customers, "ProdTaken")

    assert result == {
        "valid": True,
        "class_counts": {"0": 6, "1": 4},
        "positive_rate": 0.4,
    }

    with pytest.raises(c.DatasetValidationError, match="Target column not found"):
        c.validate_binary_target(customers, "Missing")

    with_nan = customers.assign(ProdTaken=[0, 1, None, 1, 0, 1, 0, 0, 1, 0])
    with pytest.raises(c.DatasetValidationError, match="missing values"):
        c.validate_binary_target(with_nan, "ProdTaken")

    one_class = customers.assign(ProdTaken=0)
    with pytest.raises(c.DatasetValidationError, match="Invalid target classes"):
        c.validate_binary_target(one_class, "ProdTaken")


def test_validate_customer_ids(customers):
    assert c.validate_customer_ids(customers) == {
        "valid": True,
        "unique_customers": 10,
        "missing_ids": 0,
        "duplicate_ids": 0,
    }

    with pytest.raises(c.DatasetValidationError, match="Customer ID column missing"):
        c.validate_customer_ids(customers.drop(columns="CustomerID"))

    missing = customers.astype({"CustomerID": float})
    missing.loc[0, "CustomerID"] = np.nan
    with pytest.raises(c.DatasetValidationError, match="1 missing customer"):
        c.validate_customer_ids(missing)

    dupes = customers.assign(CustomerID=[1, 1, 2, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(c.DatasetValidationError, match="2 duplicate customer IDs"):
        c.validate_customer_ids(dupes)


def test_validate_numeric_ranges(customers):
    result = c.validate_numeric_ranges(
        customers, {"Age": (18, 100), "CustomerID": (None, None)}
    )
    assert result == {
        "valid": True,
        "validated_columns": ["Age", "CustomerID"],
        "violations": {},
    }

    with pytest.raises(TypeError):
        c.validate_numeric_ranges(customers, [("Age", (0, 1))])
    with pytest.raises(c.DatasetValidationError, match="column missing: Income"):
        c.validate_numeric_ranges(customers, {"Income": (0, None)})
    with pytest.raises(ValueError, match="Invalid range definition"):
        c.validate_numeric_ranges(customers, {"Age": 18})

    messy = customers.astype({"Age": object})
    messy.loc[0, "Age"] = "unknown"
    messy.loc[1, "Age"] = np.inf
    messy.loc[2, "Age"] = 5
    messy.loc[3, "Age"] = 500
    with pytest.raises(c.DatasetValidationError, match=r"\{'Age': 4\}"):
        c.validate_numeric_ranges(messy, {"Age": (18, 100)})


def test_generate_data_quality_report(customers):
    data = customers.copy()
    data.loc[0, "Occupation"] = None
    data = pd.concat([data, data.iloc[[1]]], ignore_index=True)

    report = c.generate_data_quality_report(data, target_column="ProdTaken")

    assert report["rows"] == 11
    assert report["columns"] == 4
    assert report["duplicate_rows"] == 1
    assert report["missing_values_total"] == 1
    assert report["missing_by_column"]["Occupation"] == 1
    assert report["missing_percentage_by_column"]["Occupation"] == pytest.approx(9.09)
    assert report["data_types"]["Age"] == "int64"
    assert report["unique_values_by_column"]["Occupation"] == 2
    assert report["target"]["class_counts"] == {"0": 6, "1": 5}
    assert "generated_at_utc" in report

    assert "target" not in c.generate_data_quality_report(customers)

    with pytest.raises(TypeError):
        c.generate_data_quality_report({"a": [1]})
    with pytest.raises(c.DatasetValidationError, match="empty dataset"):
        c.generate_data_quality_report(pd.DataFrame())


# ---------------------------------------------------------------------------
# Splits and feature preparation
# ---------------------------------------------------------------------------


def test_create_train_test_split(customers):
    X_train, X_test, y_train, y_test = c.create_train_test_split(
        customers, "ProdTaken", test_size=0.5, random_state=7
    )

    assert len(X_train) == len(X_test) == 5
    assert "ProdTaken" not in X_train.columns
    assert not set(X_train.index) & set(X_test.index)
    assert y_train.sum() == y_test.sum() == 2  # stratified

    again = c.create_train_test_split(customers, "ProdTaken", 0.5, 7)
    pd.testing.assert_frame_equal(again[0], X_train)


def test_create_train_test_split_errors(customers, monkeypatch):
    with pytest.raises(TypeError):
        c.create_train_test_split(customers.to_dict(), "ProdTaken")
    with pytest.raises(ValueError, match="test_size"):
        c.create_train_test_split(customers, "ProdTaken", test_size=1.0)
    with pytest.raises(TypeError, match="random_state"):
        c.create_train_test_split(customers, "ProdTaken", random_state="42")
    with pytest.raises(c.DatasetValidationError, match="stratified"):
        c.create_train_test_split(customers, "ProdTaken", test_size=0.05)

    def overlapping_split(X, y, **kwargs):
        return X, X, y, y

    monkeypatch.setattr(c, "train_test_split", overlapping_split)
    with pytest.raises(c.DatasetValidationError, match="overlap"):
        c.create_train_test_split(customers, "ProdTaken")


def test_select_model_features(customers):
    selected = c.select_model_features(customers, ["CustomerID", "NotThere"])
    assert list(selected.columns) == ["Age", "Occupation", "ProdTaken"]

    strict = c.select_model_features(customers, ["CustomerID"], strict=True)
    assert "CustomerID" not in strict.columns

    with pytest.raises(TypeError):
        c.select_model_features([], [])
    with pytest.raises(c.DatasetValidationError, match="empty DataFrame"):
        c.select_model_features(pd.DataFrame(), [])
    with pytest.raises(c.DatasetValidationError, match="not found"):
        c.select_model_features(customers, ["NotThere"], strict=True)
    with pytest.raises(c.DatasetValidationError, match="removed all columns"):
        c.select_model_features(customers, list(customers.columns))


def test_validate_feature_alignment(customers):
    train, test = customers.iloc[:5], customers.iloc[5:]

    assert c.validate_feature_alignment(train, test) == {
        "valid": True,
        "feature_count": 4,
        "feature_names": list(customers.columns),
    }

    with pytest.raises(TypeError, match="X_train"):
        c.validate_feature_alignment({}, test)
    with pytest.raises(TypeError, match="X_test"):
        c.validate_feature_alignment(train, {})
    with pytest.raises(c.DatasetValidationError, match="cannot be empty"):
        c.validate_feature_alignment(train.iloc[:0], test)
    with pytest.raises(c.DatasetValidationError, match="columns differ"):
        c.validate_feature_alignment(train, test[test.columns[::-1]])
    with pytest.raises(c.DatasetValidationError, match="dtype mismatch for 'Age'"):
        c.validate_feature_alignment(train, test.astype({"Age": float}))


def test_identify_feature_types(customers):
    types = c.identify_feature_types(customers.assign(Flag=True))

    assert types == {
        "numeric": ["CustomerID", "Age", "ProdTaken"],
        "categorical": ["Occupation", "Flag"],
    }

    with pytest.raises(TypeError):
        c.identify_feature_types(None)
    with pytest.raises(c.DatasetValidationError, match="empty data"):
        c.identify_feature_types(pd.DataFrame())
    with pytest.raises(c.DatasetValidationError, match="Unsupported feature data"):
        c.identify_feature_types(
            customers.assign(When=pd.Timestamp("2024-01-01"))
        )


def test_build_preprocessor_and_pipeline(customers):
    X = customers.drop(columns=["ProdTaken", "CustomerID"])
    X.loc[0, "Age"] = np.nan

    pre = c.build_preprocessor(X)
    transformed = pre.fit_transform(X)

    assert [name for name, *_ in pre.transformers] == ["numeric", "categorical"]
    assert transformed.shape == (10, 3)
    assert not np.isnan(transformed).any()
    assert abs(transformed[:, 0].mean()) < 1e-9  # scaled

    unscaled = c.build_preprocessor(X[["Age"]], numeric_scaling=False)
    assert [s for s, _ in unscaled.transformers[0][1].steps] == ["imputer"]

    categorical_only = c.build_preprocessor(X[["Occupation"]])
    assert [name for name, *_ in categorical_only.transformers] == ["categorical"]

    from sklearn.linear_model import LogisticRegression

    pipeline = c.build_model_pipeline(pre, LogisticRegression())
    pipeline.fit(X, customers["ProdTaken"])
    assert [s for s, _ in pipeline.steps] == ["preprocessor", "classifier"]

    with pytest.raises(ValueError, match="Preprocessor cannot be None"):
        c.build_model_pipeline(None, LogisticRegression())
    with pytest.raises(ValueError, match="Estimator cannot be None"):
        c.build_model_pipeline(pre, None)
    with pytest.raises(TypeError, match="fit"):
        c.build_model_pipeline(pre, object())


def test_build_preprocessor_without_supported_features(monkeypatch, customers):
    monkeypatch.setattr(
        c, "identify_feature_types", lambda X: {"numeric": [], "categorical": []}
    )

    with pytest.raises(c.DatasetValidationError, match="No supported predictive"):
        c.build_preprocessor(customers)


def test_prepare_dual_model_features(customers):
    X = customers.drop(columns="ProdTaken")
    config = {
        "model_a": {"excluded_columns": ["CustomerID"]},
        "model_b": {"excluded_columns": ["CustomerID", "Occupation"]},
        "model_c": {},
    }

    prepared = c.prepare_dual_model_features(X.iloc[:6], X.iloc[6:], config)

    assert prepared["model_a"]["feature_names"] == ["Age", "Occupation"]
    assert prepared["model_b"]["feature_count"] == 1
    assert prepared["model_c"]["feature_count"] == 3
    assert len(prepared["model_a"]["X_train"]) == 6
    assert len(prepared["model_a"]["X_test"]) == 4

    with pytest.raises(TypeError):
        c.prepare_dual_model_features(X, X, ["model_a"])


def test_module_constants():
    assert c.TARGET_LABELS == {0: "Not Purchased", 1: "Purchased"}
    assert set(c.TARGET_COLORS) == {0, 1}
    assert os.path.basename(c.__file__) == "common.py"
