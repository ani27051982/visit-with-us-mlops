"""Helpers for running the pipeline scripts in tests."""

import copy
import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
CONFIG = json.loads((ROOT / "config" / "pipeline.json").read_text(encoding="utf-8"))


def load_script(name):
    """Import scripts/<name>.py as a fresh module."""
    spec = importlib.util.spec_from_file_location(
        f"pipeline_script_{name}", SCRIPTS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_main(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__file__, *map(str, args)])
    module.main()


def run_as_script(name, monkeypatch, *args):
    path = SCRIPTS / f"{name}.py"
    monkeypatch.setattr(sys, "argv", [str(path), *map(str, args)])
    runpy.run_path(str(path), run_name="__main__")


def write_config(path, cv_folds=2, **overrides):
    config = copy.deepcopy(CONFIG)
    config["training"]["cv_folds"] = cv_folds
    for section, values in overrides.items():
        config[section].update(values)
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def tourism_frame(rows=80, seed=7):
    """Small tourism-like dataset where Age and Passport drive purchases."""
    rng = np.random.default_rng(seed)
    target = np.array([0, 0, 0, 1] * (rows // 4))
    age = np.where(target == 1, rng.normal(38, 7, rows), rng.normal(45, 7, rows))
    return pd.DataFrame(
        {
            "Unnamed: 0": range(rows),
            "CustomerID": range(200000, 200000 + rows),
            "ProdTaken": target,
            "Age": age.round(1),
            "TypeofContact": rng.choice(
                [" Self Enquiry ", "Company Invited", ""], rows
            ),
            "DurationOfPitch": rng.integers(5, 30, rows).astype(float),
            "Occupation": rng.choice(["Salaried", "Small Business"], rows),
            "ProductPitched": rng.choice(["Basic", "Deluxe"], rows),
            "Passport": np.where(rng.random(rows) < 0.7, target, 1 - target),
            "MonthlyIncome": rng.normal(22000, 4000, rows).round(0),
        }
    )
