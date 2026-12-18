"""Streamlit AppTest coverage for app/streamlit_app.py."""

import copy
import json
import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.services import prediction_service as ps

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
FEATURES = json.loads(
    (ROOT / "app" / "config" / "feature_metadata.json").read_text(encoding="utf-8")
)
SUBMIT = "🔮 Predict Purchase Likelihood"


@pytest.fixture(autouse=True)
def fresh_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()


def run_app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def submit(at):
    next(b for b in at.button if b.label == SUBMIT).click().run()
    return at


def patch_feature_metadata(monkeypatch, metadata):
    real_load_json = ps.load_json

    def fake_load_json(path):
        if Path(path).name == "feature_metadata.json":
            return metadata
        return real_load_json(path)

    monkeypatch.setattr(ps, "load_json", fake_load_json)


def fake_result(probability, threshold=0.5):
    predicted = int(probability >= threshold)
    return {
        "purchase_probability": probability,
        "non_purchase_probability": 1 - probability,
        "predicted_class": predicted,
        "predicted_label": "Likely Purchaser" if predicted else "Unlikely Purchaser",
        "decision_threshold": threshold,
    }


def test_initial_page_renders_pre_contact_form():
    at = run_app()

    assert not at.exception
    assert not at.error
    assert at.radio[0].value == "model_b"
    assert at.main.subheader[0].value == "Pre-Contact Purchase Prediction"
    labels = {w.label for w in [*at.number_input, *at.selectbox]}
    assert labels == set(FEATURES["model_b"])
    assert "Age" in labels and "DurationOfPitch" not in labels
    sidebar_text = " ".join(str(m.value) for m in at.sidebar.markdown)
    assert "Algorithm:" in sidebar_text


def test_prediction_with_published_champion():
    at = run_app()
    submit(at)

    assert not at.exception
    assert not at.error
    assert [m.label for m in at.metric] == [
        "Purchase Probability",
        "Non-Purchase Probability",
        "Decision Threshold",
    ]
    assert at.metric[2].value == "50.0%"
    probability = float(at.metric[0].value.rstrip("%"))
    complement = float(at.metric[1].value.rstrip("%"))
    assert probability + complement == pytest.approx(100, abs=0.11)
    outcome = at.success or at.warning
    assert outcome[0].value in {"Likely Purchaser", "Unlikely Purchaser"}
    summary = at.dataframe[0].value
    assert list(summary.columns) == ["Feature", "Value"]
    assert list(summary["Feature"]) == list(FEATURES["model_b"])


def test_historical_model_can_be_selected():
    at = run_app()
    at.radio[0].set_value("model_a").run()

    assert at.main.subheader[0].value == "Historical Purchase Prediction"
    labels = {w.label for w in [*at.number_input, *at.selectbox]}
    assert labels == set(FEATURES["model_a"])

    at.selectbox(key="model_a_TypeofContact").set_value("Company Invited")
    at.number_input(key="model_a_Age").set_value(52.0)
    submit(at)

    summary = at.dataframe[0].value.set_index("Feature")["Value"]
    assert summary["TypeofContact"] == "Company Invited"
    assert summary["Age"] == "52.0"
    assert len(summary) == len(FEATURES["model_a"])


@pytest.mark.parametrize(
    ("probability", "element", "label", "interpretation"),
    [
        (0.82, "success", "Likely Purchaser", "higher purchase likelihood"),
        (0.12, "warning", "Unlikely Purchaser", "lower purchase likelihood"),
    ],
)
def test_prediction_outcomes(monkeypatch, probability, element, label, interpretation):
    calls = []

    def fake_predict(**kwargs):
        calls.append(kwargs)
        return fake_result(probability)

    monkeypatch.setattr(ps, "predict_customer", fake_predict)
    at = submit(run_app())

    assert getattr(at, element)[0].value == label
    assert at.metric[0].value == f"{probability * 100:.1f}%"
    assert any(interpretation in str(m.value) for m in at.markdown)
    assert calls[0]["threshold"] == 0.5
    assert calls[0]["expected_features"] == list(FEATURES["model_b"])


def test_project_root_is_added_to_import_path(monkeypatch):
    trimmed = [p for p in sys.path if Path(p or ".").resolve() != ROOT]
    monkeypatch.setattr(sys, "path", trimmed)

    at = run_app()

    assert not at.exception
    assert sys.path[0] == str(ROOT)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ps.InputValidationError("Age must be finite."), "Age must be finite."),
        (
            ps.ModelInferenceError("internal"),
            "The prediction could not be completed. Please try again later.",
        ),
        (
            ps.ModelIntegrityError("internal"),
            "The prediction model could not be verified. "
            "Please contact the application administrator.",
        ),
        (
            RuntimeError("internal"),
            "An unexpected error occurred. Please try again later.",
        ),
    ],
)
def test_prediction_errors_are_reported_safely(monkeypatch, error, message):
    def failing_predict(**kwargs):
        raise error

    monkeypatch.setattr(ps, "predict_customer", failing_predict)
    at = submit(run_app())

    assert [e.value for e in at.error] == [message]
    assert not at.metric
    assert "internal" not in message


@pytest.mark.parametrize("error", [ps.ModelIntegrityError("bad sha"), OSError("io")])
def test_model_loading_failure_stops_the_app(monkeypatch, error):
    def failing_load(**kwargs):
        raise error

    monkeypatch.setattr(ps, "load_champion_models", failing_load)
    at = run_app()

    assert len(at.error) == 1
    assert not at.radio
    assert not at.button


def test_feature_schema_mismatch_stops_the_app(monkeypatch):
    metadata = copy.deepcopy(FEATURES)
    metadata["model_b"] = dict(reversed(list(metadata["model_b"].items())))
    patch_feature_metadata(monkeypatch, metadata)

    at = run_app()

    assert [e.value for e in at.error] == [
        "Feature configuration does not match the published champion model."
    ]
    assert not at.button


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "categorical", "categories": []}, "No categories configured for Occupation."),
        ({"type": "date"}, "Unsupported feature type: Occupation"),
    ],
)
def test_invalid_feature_specifications_stop_the_form(monkeypatch, spec, message):
    metadata = copy.deepcopy(FEATURES)
    metadata["model_b"]["Occupation"] = spec
    patch_feature_metadata(monkeypatch, metadata)

    at = run_app()

    assert [e.value for e in at.error] == [message]


def test_unknown_default_category_falls_back_to_first(monkeypatch):
    metadata = copy.deepcopy(FEATURES)
    metadata["model_b"]["Occupation"]["default"] = "Astronaut"
    patch_feature_metadata(monkeypatch, metadata)

    at = run_app()

    occupation = at.selectbox(key="model_b_Occupation")
    assert occupation.value == metadata["model_b"]["Occupation"]["categories"][0]
