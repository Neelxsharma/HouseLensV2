"""Regression tests for the Dutch HouseLens estimator.

Run from the HouseLens folder:  python -m pytest tests -v

The functions are read straight out of app.py with ast, so the tests run without
starting Streamlit or calling PDOK/CBS.
"""
import ast
import math
import re
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app.py"
WANTED = {"postcode_area_from_value", "apply_feature_factor_only_in_sample", "size_adjustment_factor"}
CONSTANTS = {"DUTCH_SIZE_ELASTICITY", "SIZE_FACTOR_MIN", "SIZE_FACTOR_MAX"}


def _load():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED:
            node.decorator_list = []
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            names |= {e.id for t in node.targets if isinstance(t, ast.Tuple) for e in t.elts if isinstance(e, ast.Name)}
            if names & CONSTANTS:
                keep.append(node)
    ns = {"math": math, "re": re, "pd": pd}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(APP), "exec"), ns)
    return ns


A = _load()
SAMPLE = pd.DataFrame({"zipcode": [3500, 3525, 3528, 3800]})


def test_exponent_matches_evaluation():
    # 0.894 is the within-postcode exponent from evaluate_dutch_model.py
    assert A["DUTCH_SIZE_ELASTICITY"] == pytest.approx(0.894)


def test_heesch_case_is_scaled_down():
    # Hoogstraat 38 Heesch: 93 m2 home, Bernheze average 162 m2, baseline EUR 622,300
    factor, applied = A["size_adjustment_factor"](93, 162)
    assert applied
    estimate = 622_300 * factor
    assert 370_000 < estimate < 390_000          # documented result: EUR 378,893
    assert abs(estimate - 450_000) / 450_000 < 0.20   # within 20% of asking, was +38%


def test_average_home_keeps_average_price():
    assert A["size_adjustment_factor"](120, 120) == (1.0, True)


def test_small_homes_cost_more_per_m2():
    factor, _ = A["size_adjustment_factor"](60, 120)
    assert factor > 0.5                           # sub-linear: half the size, more than half the price


@pytest.mark.parametrize("home, avg", [(None, 120), ("abc", 120), (0, 120), (-5, 120), (100, 0), (float("nan"), 120)])
def test_bad_input_falls_back_safely(home, avg):
    assert A["size_adjustment_factor"](home, avg) == (1.0, False)


def test_factor_is_clamped():
    low, _ = A["size_adjustment_factor"](5, 500)
    high, _ = A["size_adjustment_factor"](2000, 50)
    assert low == A["SIZE_FACTOR_MIN"] and high == A["SIZE_FACTOR_MAX"]


def test_unseen_postcode_does_not_get_utrecht_multiplier():
    factor, area, in_sample = A["apply_feature_factor_only_in_sample"](1.3, "5384BK", SAMPLE)
    assert (factor, area, in_sample) == (1.0, 5384, False)


def test_sample_postcode_keeps_multiplier():
    factor, area, in_sample = A["apply_feature_factor_only_in_sample"](1.3, "3528 AB", SAMPLE)
    assert (factor, area, in_sample) == (1.3, 3528, True)


@pytest.mark.parametrize("text, expected", [("5384BK", 5384), ("5384 bk", 5384), ("3528", 3528), ("", None), ("Heesch", None)])
def test_postcode_parsing(text, expected):
    assert A["postcode_area_from_value"](text) == expected
