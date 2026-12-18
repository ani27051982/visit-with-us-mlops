"""Tests for scripts/register_data.py and scripts/prepare_data.py."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from tests.pipeline.scripts_helpers import (
    ROOT,
    load_script,
    run_as_script,
    run_main,
    tourism_frame,
    write_config,
)

REAL_DATA = ROOT / "data" / "raw" / "tourism.csv"
REAL_CONFIG = ROOT / "config" / "pipeline.json"


@pytest.fixture
def register():
    return load_script("register_data")


@pytest.fixture
def prepare():
    return load_script("prepare_data")


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "tourism.csv"
    tourism_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def config(tmp_path):
    return write_config(tmp_path / "pipeline.json")


def test_sha256_helpers_match_hashlib(register, prepare, tmp_path):
    path = tmp_path / "blob"
    path.write_bytes(b"x" * (1024 * 1024 + 3))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert register.sha256_file(path) == expected
    assert prepare.sha256_file(path) == expected


# ---------------------------------------------------------------------------
# register_data.py
# ---------------------------------------------------------------------------


def test_register_real_dataset(register, monkeypatch, tmp_path, capsys):
    output = tmp_path / "registration"

    run_main(
        register,
        monkeypatch,
        "--data",
        REAL_DATA,
        "--config",
        REAL_CONFIG,
        "--output",
        output,
    )

    report = json.loads((output / "registration.json").read_text())
    assert report["dataset"] == "tourism.csv"
    assert report["rows"] == 4128
    assert report["columns"] == 21  # includes the unnamed index column
    assert report["target"] == "ProdTaken"
    assert report["sha256"] == register.sha256_file(REAL_DATA)
    assert report["dataset_version"] == f"sha256-{report['sha256'][:16]}"
    assert 0.15 < report["purchase_rate"] < 0.25
    assert report["feature_counts"] == {"model_a": 18, "model_b": 13}
    assert json.loads(capsys.readouterr().out) == report


def _register_error(register, monkeypatch, data, config, tmp_path):
    run_main(
        register,
        monkeypatch,
        "--data",
        data,
        "--config",
        config,
        "--output",
        tmp_path / "out",
    )


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (lambda df: df.iloc[:0], ValueError, "no records"),
        (lambda df: df.drop(columns="ProdTaken"), ValueError, "ProdTaken"),
        (
            lambda df: df.assign(CustomerID=[np.nan] + list(df.CustomerID[1:])),
            ValueError,
            "Missing customer identifiers",
        ),
        (
            lambda df: df.assign(CustomerID=1),
            ValueError,
            "Duplicate customer identifiers",
        ),
        (
            lambda df: df.assign(ProdTaken=[np.nan] + list(df.ProdTaken[1:])),
            ValueError,
            "Missing target values",
        ),
        (lambda df: df.assign(ProdTaken=1), ValueError, "binary classes"),
    ],
)
def test_register_rejects_invalid_data(
    register, monkeypatch, tmp_path, config, mutate, error, match
):
    path = tmp_path / "bad.csv"
    mutate(tourism_frame()).to_csv(path, index=False)

    with pytest.raises(error, match=match):
        _register_error(register, monkeypatch, path, config, tmp_path)

    assert not (tmp_path / "out").exists()


def test_register_file_errors(register, monkeypatch, tmp_path, dataset, config):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        _register_error(register, monkeypatch, empty, config, tmp_path)

    with pytest.raises(FileNotFoundError, match="configuration missing"):
        _register_error(
            register, monkeypatch, dataset, tmp_path / "none.json", tmp_path
        )

    binary = tmp_path / "binary.csv"
    binary.write_bytes("a,b\n\xff\xfe,1\n".encode("latin-1"))
    with pytest.raises(RuntimeError, match="Unable to load"):
        _register_error(register, monkeypatch, binary, config, tmp_path)


def test_register_rejects_duplicate_columns(
    register, monkeypatch, tmp_path, dataset, config
):
    frame = tourism_frame()
    duplicated = pd.concat([frame, frame[["Age"]]], axis=1)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: duplicated)

    with pytest.raises(ValueError, match="Duplicate dataset column"):
        _register_error(register, monkeypatch, dataset, config, tmp_path)


def test_register_requires_features(register, monkeypatch, tmp_path, dataset):
    columns = list(tourism_frame().columns)
    config = write_config(
        tmp_path / "cfg.json",
        models={"model_a": {"excluded_columns": columns}},
    )

    with pytest.raises(ValueError, match="model_a: no eligible features"):
        _register_error(register, monkeypatch, dataset, config, tmp_path)


def test_register_entry_point(monkeypatch, tmp_path, dataset, config, caplog):
    output = tmp_path / "entry"
    run_as_script(
        "register_data",
        monkeypatch,
        "--data",
        dataset,
        "--config",
        config,
        "--output",
        output,
    )
    assert json.loads((output / "registration.json").read_text())["rows"] == 80

    with pytest.raises(FileNotFoundError):
        run_as_script("register_data", monkeypatch, "--data", tmp_path / "nope.csv")
    assert "Dataset registration failed." in caplog.text


# ---------------------------------------------------------------------------
# prepare_data.py
# ---------------------------------------------------------------------------


def test_prepare_real_dataset(prepare, monkeypatch, tmp_path, capsys):
    output = tmp_path / "prepared"

    run_main(
        prepare,
        monkeypatch,
        "--data",
        REAL_DATA,
        "--config",
        REAL_CONFIG,
        "--output",
        output,
    )

    manifest = json.loads((output / "prepared_manifest.json").read_text())
    assert manifest["train_records"] == 3302
    assert manifest["test_records"] == 826
    assert manifest["feature_counts"] == {"model_a": 18, "model_b": 13}
    assert abs(manifest["train_purchase_rate"] - manifest["test_purchase_rate"]) < 0.01
    assert json.loads(capsys.readouterr().out)["artifacts"] == manifest["artifacts"]

    train_ids = set(pd.read_csv(output / "train_ids.csv")["CustomerID"])
    test_ids = set(pd.read_csv(output / "test_ids.csv")["CustomerID"])
    assert not train_ids & test_ids
    assert len(train_ids | test_ids) == 4128

    model_b = pd.read_csv(output / "model_b" / "train_features.csv")
    assert "DurationOfPitch" not in model_b.columns
    assert "CustomerID" not in model_b.columns
    assert "ProdTaken" not in model_b.columns
    assert len(model_b) == 3302


def test_prepare_normalises_categorical_text(prepare, monkeypatch, tmp_path, dataset, config):
    output = tmp_path / "prepared"

    run_main(
        prepare, monkeypatch, "--data", dataset, "--config", config, "--output", output
    )

    features = pd.concat(
        [
            pd.read_csv(output / "model_a" / "train_features.csv", keep_default_na=False),
            pd.read_csv(output / "model_a" / "test_features.csv", keep_default_na=False),
        ]
    )
    assert set(features["TypeofContact"]) <= {"Self Enquiry", "Company Invited", ""}
    assert "Self Enquiry" in set(features["TypeofContact"])
    manifest = json.loads((output / "prepared_manifest.json").read_text())
    assert manifest["train_records"] + manifest["test_records"] == 80
    assert set(manifest["artifacts"]) == {
        "model_a_train",
        "model_a_test",
        "model_b_train",
        "model_b_test",
        "train_target",
        "train_ids",
        "test_target",
        "test_ids",
    }


def _prepare(prepare, monkeypatch, data, config, tmp_path):
    run_main(
        prepare,
        monkeypatch,
        "--data",
        data,
        "--config",
        config,
        "--output",
        tmp_path / "out",
    )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda df: df.iloc[:0], "Dataset is empty"),
        (lambda df: df.drop(columns="CustomerID"), "Required column missing: CustomerID"),
        (
            lambda df: df.assign(CustomerID=[np.nan] + list(df.CustomerID[1:])),
            "Missing customer identifiers",
        ),
        (lambda df: df.assign(CustomerID=5), "Duplicate customer identifiers"),
        (
            lambda df: df.assign(ProdTaken=[np.nan] + list(df.ProdTaken[1:])),
            "Missing target values",
        ),
        (lambda df: df.assign(ProdTaken=0), "binary classes"),
        (
            lambda df: df.assign(ProdTaken=[1] + [0] * (len(df) - 1)),
            "Insufficient records",
        ),
    ],
)
def test_prepare_rejects_invalid_data(
    prepare, monkeypatch, tmp_path, config, mutate, match
):
    path = tmp_path / "bad.csv"
    mutate(tourism_frame()).to_csv(path, index=False)

    with pytest.raises(ValueError, match=match):
        _prepare(prepare, monkeypatch, path, config, tmp_path)


def test_prepare_configuration_errors(prepare, monkeypatch, tmp_path, dataset):
    with pytest.raises(FileNotFoundError, match="Dataset missing"):
        _prepare(prepare, monkeypatch, tmp_path / "x.csv", REAL_CONFIG, tmp_path)

    bad_split = write_config(tmp_path / "split.json", dataset={"test_size": 1.5})
    with pytest.raises(ValueError, match="test_size"):
        _prepare(prepare, monkeypatch, dataset, bad_split, tmp_path)

    columns = list(tourism_frame().columns)
    no_features = write_config(
        tmp_path / "nofeat.json", models={"model_b": {"excluded_columns": columns}}
    )
    with pytest.raises(ValueError, match="model_b: no eligible features"):
        _prepare(prepare, monkeypatch, dataset, no_features, tmp_path)


def test_prepare_rejects_duplicate_columns(prepare, monkeypatch, tmp_path, dataset, config):
    frame = tourism_frame()
    monkeypatch.setattr(
        pd, "read_csv", lambda *a, **k: pd.concat([frame, frame[["Age"]]], axis=1)
    )

    with pytest.raises(ValueError, match="Duplicate dataset column"):
        _prepare(prepare, monkeypatch, dataset, config, tmp_path)


def test_prepare_detects_customer_leakage(prepare, monkeypatch, tmp_path, dataset, config):
    monkeypatch.setattr(
        prepare, "train_test_split", lambda df, **kwargs: (df.iloc[:60], df.iloc[50:])
    )

    with pytest.raises(RuntimeError, match="Customer leakage"):
        _prepare(prepare, monkeypatch, dataset, config, tmp_path)


def test_prepare_entry_point(monkeypatch, tmp_path, dataset, config, caplog):
    output = tmp_path / "entry"
    run_as_script(
        "prepare_data",
        monkeypatch,
        "--data",
        dataset,
        "--config",
        config,
        "--output",
        output,
    )
    assert (output / "prepared_manifest.json").is_file()

    with pytest.raises(FileNotFoundError):
        run_as_script("prepare_data", monkeypatch, "--data", tmp_path / "nope.csv")
    assert "Dataset preparation failed." in caplog.text
