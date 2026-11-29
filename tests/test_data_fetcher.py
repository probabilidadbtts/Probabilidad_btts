from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.data_fetcher import DataFetcher


def test_data_fetcher_accepts_date_range_contract() -> None:
    client = MagicMock()
    client.get.return_value = {"data": [], "meta": {"total_pages": 1}}

    result = DataFetcher(client).get_upcoming_matches(
        date_from="2026-10-09", date_to="2026-10-10"
    )

    assert result == []
    client.get.assert_called_once()
    assert client.get.call_args.kwargs["params"]["date_from"] == "2026-10-09"
    assert client.get.call_args.kwargs["params"]["date_to"] == "2026-10-10"


def test_data_fetcher_rejects_reversed_range_without_request() -> None:
    client = MagicMock()
    with pytest.raises(ValueError, match="posterior"):
        DataFetcher(client).get_upcoming_matches("2026-10-10", "2026-10-09")
    client.get.assert_not_called()


def test_data_fetcher_handles_pagination_and_empty_page() -> None:
    client = MagicMock()
    client.get.side_effect = [
        {"data": [{"competition_id": "comp_3039"}], "meta": {"total_pages": 3}},
        {"data": [], "meta": {"total_pages": 3}},
    ]
    fetcher = DataFetcher(client)
    assert len(fetcher.get_upcoming_matches("2026-10-09", "2026-10-09")) == 1
    assert client.get.call_count == 2
