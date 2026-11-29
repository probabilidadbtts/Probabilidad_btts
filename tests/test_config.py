from __future__ import annotations

import math

import pytest

from src.config import Settings


def test_settings_defaults_use_today() -> None:
    from datetime import datetime, timezone

    settings = Settings.from_dict({})
    assert settings.date_from == datetime.now(timezone.utc).date().isoformat()
    assert settings.date_to == settings.date_from
    assert settings.min_pct == 80.0
    assert settings.top_n == 20
    assert settings.log_level == "INFO"
    assert settings.api_base_url == "https://api.thestatsapi.com/api"


def test_settings_explicit_values_are_preserved() -> None:
    settings = Settings.from_dict({
        "date_from": "2026-10-10", "date_to": "2026-10-12",
        "min_pct": "90", "top_n": "5", "log_level": "debug",
    })
    assert settings.date_from == "2026-10-10"
    assert settings.date_to == "2026-10-12"
    assert settings.min_pct == 90.0
    assert settings.top_n == 5
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("values", [
    {"date_from": "not-a-date"},
    {"date_from": "2026-10-12", "date_to": "2026-10-10"},
    {"min_pct": float("nan")},
    {"min_edge": 1.1},
    {"bankroll": 0},
    {"api_base_url": "file:///tmp/api"},
])
def test_invalid_settings_are_rejected(values: dict) -> None:
    with pytest.raises(ValueError):
        Settings.from_dict(values)


def test_settings_read_date_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATE_FROM", "2026-10-10")
    monkeypatch.setenv("DATE_TO", "2026-10-11")
    assert Settings.from_dict({}).date_to == "2026-10-11"
