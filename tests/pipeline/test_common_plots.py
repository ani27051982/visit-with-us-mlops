"""Tests for the chart helpers in src/utils/common.py."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.utils import common as c


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "CustomerID": range(40),
            "Age": rng.integers(20, 60, 40),
            "MonthlyIncome": rng.normal(20000, 3000, 40),
            "Occupation": ["Salaried", "Business", None, "Large Business"] * 10,
            "ProdTaken": [0, 0, 0, 1] * 10,
        }
    )


def legend_texts(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_save_figure(tmp_path):
    fig = Figure()
    fig.add_subplot().plot([0, 1])

    assert c.save_figure(fig) is None

    out = tmp_path / "charts" / "line.png"
    assert c.save_figure(fig, out, dpi=50) == out
    assert out.read_bytes().startswith(b"\x89PNG")

    with pytest.raises(c.ArtifactError, match="Unable to create directory"):
        c.save_figure(fig, tmp_path / "charts" / "line.png" / "x.png")


def test_save_figure_write_failure(tmp_path, monkeypatch):
    fig = Figure()
    monkeypatch.setattr(
        fig, "savefig", lambda *a, **k: (_ for _ in ()).throw(OSError("no space"))
    )

    with pytest.raises(c.ArtifactError, match="Unable to save chart.*no space"):
        c.save_figure(fig, tmp_path / "x.png")


def test_plot_target_distribution(frame, tmp_path):
    out = tmp_path / "target.png"

    fig, ax = c.plot_target_distribution(frame, save_path=out)

    assert out.exists()
    assert [p.get_height() for p in ax.patches[:2]] == [30, 10]
    annotations = [t.get_text() for t in ax.texts]
    assert annotations == ["30\n(75.0%)", "10\n(25.0%)"]
    assert legend_texts(ax) == ["Not Purchased", "Purchased"]

    with pytest.raises(c.DatasetValidationError, match="Target column missing"):
        c.plot_target_distribution(frame, target_column="Label")
    with pytest.raises(c.DatasetValidationError, match="empty target"):
        c.plot_target_distribution(frame.iloc[:0])


def test_plot_numeric_distribution(frame):
    data = frame.astype({"Age": object})
    data.loc[0, "Age"] = "unknown"
    data.loc[1, "Age"] = np.inf

    fig, ax = c.plot_numeric_distribution(data, "Age", bins=5)

    assert legend_texts(ax) == ["Not Purchased (n=28)", "Purchased (n=10)"]
    assert ax.get_title() == "Age Distribution by Purchase Outcome"

    only_negatives = frame[frame["ProdTaken"] == 0]
    _, ax = c.plot_numeric_distribution(only_negatives, "Age")
    assert legend_texts(ax) == ["Not Purchased (n=30)"]

    with pytest.raises(c.DatasetValidationError, match="Missing column: Height"):
        c.plot_numeric_distribution(frame, "Height")
    with pytest.raises(c.DatasetValidationError, match="No valid numeric"):
        c.plot_numeric_distribution(frame, "Occupation")


def test_plot_categorical_purchase_rate(frame):
    fig, ax = c.plot_categorical_purchase_rate(frame, "Occupation")

    # Every fourth customer is "Large Business" and is the only purchaser.
    categories = [t.get_text() for t in ax.get_yticklabels()]
    assert categories[0] == "Large Business"
    assert set(categories) == {"Large Business", "Salaried", "Business", "Missing"}
    labels = [t.get_text() for t in ax.texts]
    assert labels[0] == "100.0% (n=10)"
    assert labels[1:] == ["0.0% (n=10)"] * 3
    assert legend_texts(ax) == ["Overall Purchase Rate (25.0%)"]

    with pytest.raises(c.DatasetValidationError, match="Missing column"):
        c.plot_categorical_purchase_rate(frame, "Designation")
    with pytest.raises(c.DatasetValidationError, match="binary 0/1"):
        c.plot_categorical_purchase_rate(frame.assign(ProdTaken=2), "Occupation")
    with pytest.raises(c.DatasetValidationError, match="No categories"):
        c.plot_categorical_purchase_rate(frame.iloc[:0], "Occupation")


def test_plot_correlation_heatmap(frame):
    fig, ax = c.plot_correlation_heatmap(frame, method="pearson")

    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_labels == ["Age", "MonthlyIncome", "ProdTaken"]
    assert ax.get_title().endswith("Pearson")

    with pytest.raises(TypeError):
        c.plot_correlation_heatmap({"a": [1]})
    with pytest.raises(c.DatasetValidationError, match="At least two"):
        c.plot_correlation_heatmap(frame[["CustomerID", "Age"]])
    with pytest.raises(c.DatasetValidationError, match="no valid values"):
        c.plot_correlation_heatmap(pd.DataFrame({"a": [1, 1], "b": [2, 2]}))


def test_plot_confusion_matrix_chart():
    fig, ax = c.plot_confusion_matrix_chart([0, 0, 1, 1], [0, 1, 1, 1], title="CM")

    assert ax.get_title() == "CM"
    assert [t.get_text() for t in ax.texts] == ["1", "1", "0", "2"]


def test_roc_and_precision_recall_charts():
    y = [0, 0, 1, 1]
    p = [0.1, 0.4, 0.35, 0.8]

    _, ax = c.plot_roc_curve_chart(y, p, model_name="Model A")
    assert legend_texts(ax)[0] == "Model A (ROC-AUC = 0.750)"

    _, ax = c.plot_precision_recall_curve_chart(y, p, model_name="Model A")
    assert legend_texts(ax)[0] == "Model A (AP = 0.833)"
    assert legend_texts(ax)[1] == "Class Prevalence (50.0%)"

    for plot in (c.plot_roc_curve_chart, c.plot_precision_recall_curve_chart):
        with pytest.raises(c.ModelEvaluationError, match="both"):
            plot([1, 1], [0.2, 0.3])
        with pytest.raises(c.ModelEvaluationError, match="lengths"):
            plot([0, 1], [0.2])


def test_plot_feature_importance():
    fig, ax = c.plot_feature_importance(
        ["a", "b", "c"], [0.5, -0.3, 0.01], top_n=2, title="FI"
    )

    assert [t.get_text() for t in ax.get_yticklabels()] == ["b", "a"]
    assert [t.get_text() for t in ax.texts] == ["-0.3000", "0.5000"]
    assert [t.get_ha() for t in ax.texts] == ["right", "left"]
    assert legend_texts(ax) == ["Positive Importance", "Negative Importance"]

    with pytest.raises(ValueError, match="equal, nonzero"):
        c.plot_feature_importance([], [])
    with pytest.raises(ValueError, match="equal, nonzero"):
        c.plot_feature_importance(["a"], [1, 2])
    with pytest.raises(ValueError, match="finite"):
        c.plot_feature_importance(["a"], [np.nan])
    with pytest.raises(ValueError, match="top_n"):
        c.plot_feature_importance(["a"], [1.0], top_n=0)


def test_plot_model_comparison():
    df = pd.DataFrame(
        {
            "model": ["A", "B"],
            "precision": [0.5, 0.6],
            "recall": [0.4, 0.7],
            "f1": [0.45, 0.65],
            "roc_auc": [0.8, 0.9],
            "average_precision": [0.55, 0.75],
        }
    )

    fig, ax = c.plot_model_comparison(df, title="Compare")

    assert ax.get_title() == "Compare"
    assert len(ax.patches) == 10
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B"]
    assert legend_texts(ax) == [
        "Precision",
        "Recall",
        "F1",
        "Roc Auc",
        "Average Precision",
    ]

    _, ax = c.plot_model_comparison(df, metrics=["f1"])
    assert [round(p.get_height(), 2) for p in ax.patches] == [0.45, 0.65]

    with pytest.raises(TypeError):
        c.plot_model_comparison([])
    with pytest.raises(ValueError, match="cannot be empty"):
        c.plot_model_comparison(df.iloc[:0])
    with pytest.raises(ValueError, match=r"missing: \['accuracy'\]"):
        c.plot_model_comparison(df, metrics=["accuracy"])
    with pytest.raises(ValueError, match="unique model labels"):
        c.plot_model_comparison(pd.concat([df, df]))
    with pytest.raises(ValueError, match="non-finite"):
        c.plot_model_comparison(df.assign(f1=[np.nan, 0.5]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        c.plot_model_comparison(df.assign(f1=[1.5, 0.5]))


def test_plot_threshold_analysis():
    df = pd.DataFrame(
        {
            "threshold": [0.7, 0.3, 0.5],
            "precision": [0.9, 0.4, 0.6],
            "recall": [0.2, 0.9, 0.7],
            "f1": [0.33, 0.55, 0.65],
        }
    )

    fig, ax = c.plot_threshold_analysis(df, title="T")

    assert ax.get_title() == "T"
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.3, 0.5, 0.7])
    assert ax.lines[3].get_xdata()[0] == 0.5  # best F1 marker

    with pytest.raises(TypeError):
        c.plot_threshold_analysis({})
    with pytest.raises(ValueError, match="cannot be empty"):
        c.plot_threshold_analysis(df.iloc[:0])
    with pytest.raises(ValueError, match="missing"):
        c.plot_threshold_analysis(df.drop(columns="f1"))
    with pytest.raises(ValueError, match="invalid numeric"):
        c.plot_threshold_analysis(df.assign(f1=[np.inf, 0.1, 0.2]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        c.plot_threshold_analysis(df.assign(threshold=[2, 0.1, 0.2]))
