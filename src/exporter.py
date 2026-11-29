"""Formatting and non-destructive CSV export for prediction results."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def print_table(results: List[Dict[str, Any]], min_pct: float) -> None:
    """Print the results table, including injury and value-betting details."""
    if not results:
        print(f"\nNo hay partidos que cumplan el criterio (mín. {min_pct}%).\n")
        return

    headers = [
        "#", "Fecha UTC", "Local", "Visitante", "Hist%", "Pois%", "LSTM%",
        "XGB%", "Cat%", "Ens%", "Ajust%", "Chg", "Bajas L/V", "Odds",
        "Edge%", "EV", "Kelly",
    ]
    table = []
    for index, row in enumerate(results, 1):
        ensemble = row.get("ensemble_pct", 0)
        adjusted = row.get("adjusted_ensemble_pct", ensemble)
        table.append([
            index, (row.get("utc_date") or "")[:16].replace("T", " "),
            row.get("home_team", ""), row.get("away_team", ""),
            f"{row.get('prob_historical', 0):.1f}",
            f"{row.get('prob_bivariate_poisson', 0):.1f}",
            f"{row.get('prob_lstm_momentum', 0):.1f}",
            f"{row.get('prob_xgboost', 0):.1f}",
            f"{row.get('prob_catboost', 0):.1f}", f"{ensemble:.1f}",
            f"{adjusted:.1f}", "↓" if adjusted < ensemble else "=",
            f"{row.get('injuries_home', 0)}/{row.get('injuries_away', 0)}",
            row.get("odds_yes", ""),
            f"{row.get('edge', 0) * 100:.1f}" if row.get("edge") is not None else "",
            row.get("ev", ""), row.get("kelly_stake", ""),
        ])

    widths = [max(len(str(value)) for value in [header] + [row[i] for row in table])
              for i, header in enumerate(headers)]
    fmt = "  ".join(f"{{:<{width}}}" for width in widths)
    print("\n" + fmt.format(*headers))
    print(fmt.format(*["-" * width for width in widths]))
    for row in table:
        print(fmt.format(*[str(value) for value in row]))
    print()


def export_csv(
    results: List[Dict[str, Any]], date_from: str, date_to: str
) -> str:
    """Export all result fields without overwriting an earlier run's CSV."""
    if not results:
        logger.warning("No hay resultados para exportar a CSV.")
        return ""

    base = Path(f"btts_{date_from}_to_{date_to}")
    candidate = base.with_suffix(".csv")
    suffix = 1
    while candidate.exists():
        candidate = base.with_name(f"{base.name}_{suffix:03d}").with_suffix(".csv")
        suffix += 1

    fieldnames = list(dict.fromkeys(key for result in results for key in result))
    try:
        with candidate.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
    except OSError:
        logger.exception("No se pudo exportar CSV: %s", candidate)
        raise
    logger.info("CSV exportado → %s", candidate)
    return str(candidate)
