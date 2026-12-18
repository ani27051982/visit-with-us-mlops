"""Unit tests for Streamlit presentation helpers."""

import pytest

from app.services.prediction_service import (
    InputValidationError,
    ModelInferenceError,
    ModelIntegrityError,
)
from app.utils.app_helpers import (
    format_probability,
    friendly_error_message,
    prediction_interpretation,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "0.0%"), (0.5, "50.0%"), ("0.1234", "12.3%"), (1, "100.0%")],
)
def test_format_probability(value, expected):
    assert format_probability(value) == expected


def test_prediction_interpretation_above_and_below_threshold():
    high = prediction_interpretation(
        {"purchase_probability": 0.5, "decision_threshold": 0.5}
    )
    low = prediction_interpretation(
        {"purchase_probability": "0.2", "decision_threshold": "0.5"}
    )

    assert high.startswith("The model estimates a higher purchase likelihood")
    assert low.startswith("The model estimates a lower purchase likelihood")
    assert "does not mean the customer will never purchase" in low


def test_friendly_error_messages():
    assert friendly_error_message(InputValidationError("Age must be finite.")) == (
        "Age must be finite."
    )
    assert "could not be verified" in friendly_error_message(
        ModelIntegrityError("sha mismatch at /secret/path")
    )

    generic = friendly_error_message(ModelInferenceError("stack trace details"))
    assert generic == (
        "The prediction could not be completed. Please try again later."
    )
    assert friendly_error_message(RuntimeError("boom")) == generic
