from __future__ import annotations

import csv

import pytest

from src.exporter import export_csv


def test_export_csv_preserves_existing_run(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = export_csv([{"match_id": 1, "home_team": "A"}], "2026-01-01", "2026-01-01")
    second = export_csv([{"match_id": 2, "away_team": "B"}], "2026-01-01", "2026-01-01")

    assert first == "btts_2026-01-01_to_2026-01-01.csv"
    assert second == "btts_2026-01-01_to_2026-01-01_001.csv"
    with open(first, newline="", encoding="utf-8") as file:
        assert list(csv.DictReader(file))[0]["match_id"] == "1"
    with open(second, newline="", encoding="utf-8") as file:
        assert list(csv.DictReader(file))[0]["match_id"] == "2"


def test_export_csv_unions_keys_across_rows(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    filename = export_csv([{"first": 1}, {"second": 2}], "a", "b")
    with open(filename, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows == [{"first": "1", "second": ""}, {"first": "", "second": "2"}]
