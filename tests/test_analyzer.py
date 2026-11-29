from __future__ import annotations

import pytest

from src.analyzer import BTTSAnalyzer, _weights


def test_model_weights_parse_valid_entries() -> None:
    assert _weights("historical:0.2,bivariate_poisson:0.8,bad") == {
        "historical": 0.2,
        "bivariate_poisson": 0.8,
    }


def test_model_weights_ignore_negative_entries() -> None:
    assert _weights("historical:-1,xgboost:0.3") == {"xgboost": 0.3}


def test_weighted_ensemble_is_bounded() -> None:
    fetcher = type("Fetcher", (), {"client": None})()
    analyzer = BTTSAnalyzer(fetcher)
    analyzer.weights = {}
    assert analyzer._weighted_ensemble({"historical": 120, "xgboost": 80}) == 100.0
