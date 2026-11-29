# BTTS Multi-Model Predictor

Herramienta de línea de comandos para estimar probabilidades **Both Teams To Score** a partir de TheStatsAPI. El proyecto conserva datos existentes, historiales locales y registros de predicciones.

## Características

- Configuración validada para fechas, umbrales y límites.
- Filtrado de competiciones mediante `LeagueFilter`.
- Descarga concurrente de historiales con límites seguros.
- Caché local con TTL y escritura atómica.
- Ensemble configurable mediante `MODEL_WEIGHTS`.
- Ajuste por lesiones y alineaciones disponibles.
- Cálculo de EV, vig, edge y Kelly fraccional.
- Exportación CSV incremental sin sobrescribir ejecuciones anteriores.
- Registro JSONL para seguimiento posterior y liquidación.

## Inicio rápido

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python main.py --date-from 2026-11-29 --date-to 2026-11-29 --min-pct 80 --top-n 20
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
copy .env.example .env
python main.py
```

## Variables principales

| Variable | Predeterminado | Descripción |
|---|---:|---|
| `THESTATS_API_KEY` | — | Clave API obligatoria |
| `THESTATS_BASE_URL` | API oficial | URL base |
| `DATE_FROM` / `DATE_TO` | Hoy / hoy | Rango UTC |
| `MIN_PCT` | `80` | Probabilidad ajustada mínima |
| `TOP_N` | `20` | Máximo de resultados |
| `MIN_EDGE` | `0` | Edge mínimo; `0` desactiva el filtro |
| `BANKROLL` | `100` | Referencia económica |
| `MAX_RPM` | `1000` | Velocidad máxima protegida |
| `HISTORY_WORKERS` | `20` | Máximo de descargas concurrentes |
| `MODEL_WEIGHTS` | Promedio | Pesos separados por comas |

Ejemplo:

```dotenv
THESTATS_API_KEY=tu_clave
MODEL_WEIGHTS=historical:0.15,bivariate_poisson:0.25,lstm_momentum:0.15,xgboost:0.25,catboost:0.20
MIN_PCT=80
TOP_N=20
```

## Uso

```bash
python main.py --date-from 2026-11-29 --date-to 2026-11-30
python main.py --min-edge 0.03 --top-n 30
python main.py --no-odds
python main.py --settle
```

- Los resultados se muestran en consola y se exportan a `btts_<desde>_to_<hasta>.csv`.
- Los CSV existentes se conservan; se crean sufijos `_001`, `_002`, etc.
- Las predicciones se registran en `predictions_log.jsonl`.
- `--settle` liquida las predicciones pendientes cuando los partidos terminan.

## Tests

```bash
pytest -q
```

## Nota responsable

Las probabilidades son estimaciones y no garantizan rentabilidad. Las decisiones de apuesta deben considerar riesgo, bankroll y límites personales.
