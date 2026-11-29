"""Robust HTTP client for TheStatsAPI with caching and rate limiting."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from requests.adapters import HTTPAdapter

from .config import Settings

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 30
MAX_RETRIES = 5
BACKOFF_BASE = 2.0
BACKOFF_MAX = 60.0
JITTER = 0.2
DEFAULT_MAX_RPM = int(os.environ.get("MAX_RPM", "1000"))
CACHE_TTL: dict[str, int] = {
    "/football/matches/": 3600,
    "/football/matches": 6 * 3600,
    "/football/teams": 24 * 3600,
    "/football/competitions": 7 * 24 * 3600,
    "/odds": 1800,
}
DEFAULT_TTL = 3600


class RateLimiter:
    """Serialize callers so concurrent workers respect the shared request rate."""

    def __init__(self, max_rpm: int = DEFAULT_MAX_RPM) -> None:
        self.max_rpm = max(1, int(max_rpm * 0.9))
        self.min_interval = 60.0 / self.max_rpm
        self._last_request = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self._last_request
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_request = time.monotonic()


class StatsAPIClient:
    """TheStatsAPI client with bounded retries, a disk cache, and rate limiting."""

    def __init__(
        self,
        settings: Settings,
        max_rpm: int = DEFAULT_MAX_RPM,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
    ) -> None:
        self.api_key = settings.api_key
        if not self.api_key:
            raise EnvironmentError(
                "api_key no está definida. Exporta THESTATS_API_KEY o pásala en Settings"
            )
        self.base_url = settings.api_base_url.rstrip("/")
        self.rate_limiter = RateLimiter(max_rpm=max_rpm)
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir or os.environ.get("CACHE_DIR", "./cache"))
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = self._create_session()
        self._requests_made = 0
        self._request_count_lock = threading.Lock()

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "BTTS-Predictor/2.1",
        })
        return session

    @staticmethod
    def _cache_key(endpoint: str, params: Optional[Dict]) -> str:
        raw = endpoint + json.dumps(params or {}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    @staticmethod
    def _ttl_for(endpoint: str) -> int:
        for prefix, ttl in CACHE_TTL.items():
            if endpoint.startswith(prefix):
                return ttl
        return DEFAULT_TTL

    def _cache_get(self, key: str, ttl: int) -> Optional[Dict[str, Any]]:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        try:
            if time.time() - path.stat().st_mtime > ttl:
                return None
            with path.open("r", encoding="utf-8") as file:
                value = json.load(file)
            return value if isinstance(value, dict) else None
        except (json.JSONDecodeError, OSError):
            return None

    def _cache_set(self, key: str, data: Dict[str, Any]) -> None:
        if not self.use_cache:
            return
        path = self._cache_path(key)
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.cache_dir,
                prefix=f".{key}.", suffix=".tmp", delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(data, file, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, path)
        except (OSError, TypeError, ValueError) as exc:
            logger.debug("No se pudo escribir caché %s: %s", key, exc)
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _normalize_endpoint(endpoint: str) -> str:
        endpoint = (endpoint or "/").strip()
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
        if endpoint.startswith("/api"):
            endpoint = endpoint[len("/api"):]
        return endpoint if endpoint.startswith("/") else f"/{endpoint}"

    def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        normalized = self._normalize_endpoint(endpoint)
        url = f"{self.base_url}{normalized}"
        cache_enabled = self.use_cache if use_cache is None else use_cache
        key = self._cache_key(normalized, params)
        if cache_enabled:
            cached = self._cache_get(key, self._ttl_for(normalized))
            if cached is not None:
                logger.debug("CACHE HIT: %s", normalized)
                return cached

        last_exc: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            self.rate_limiter.wait()
            try:
                response = self.session.get(
                    url, params=params or {}, timeout=REQUEST_TIMEOUT
                )
                with self._request_count_lock:
                    self._requests_made += 1

                if response.status_code == 429 or response.status_code in (500, 502, 503, 504):
                    if attempt == MAX_RETRIES:
                        response.raise_for_status()
                    retry_after = response.headers.get("Retry-After") if response.status_code == 429 else None
                    try:
                        wait = float(retry_after) if retry_after else BACKOFF_BASE ** attempt
                    except (TypeError, ValueError):
                        wait = BACKOFF_BASE ** attempt
                    wait = min(max(wait, 0.0), BACKOFF_MAX)
                    wait *= 1 + random.uniform(-JITTER, JITTER)
                    logger.warning(
                        "HTTP %d → retry en %.1fs (intento %d/%d)",
                        response.status_code, wait, attempt, MAX_RETRIES,
                    )
                    time.sleep(max(0.0, wait))
                    continue

                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("La respuesta de la API debe ser un objeto JSON")
                if cache_enabled:
                    self._cache_set(key, data)
                return data
            except requests.Timeout as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    time.sleep(min(BACKOFF_BASE ** attempt, BACKOFF_MAX))
            except requests.ConnectionError as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    time.sleep(min(BACKOFF_BASE ** attempt, BACKOFF_MAX))
            except requests.HTTPError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    time.sleep(min(BACKOFF_BASE * attempt, BACKOFF_MAX))
            except ValueError:
                raise

        raise RuntimeError(
            f"Fallo definitivo en {normalized} tras {MAX_RETRIES} intentos. "
            f"Último error: {last_exc}"
        ) from last_exc

    def get_all(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        per_page: int = 100,
    ) -> list[Dict[str, Any]]:
        if per_page < 1:
            raise ValueError("per_page debe ser >= 1")
        query = dict(params or {})
        query["per_page"] = per_page
        all_items: list[Dict[str, Any]] = []
        page = 1
        while True:
            query["page"] = page
            data = self.get(endpoint, query)
            items = data.get("data", [])
            if not isinstance(items, list):
                raise ValueError("El campo 'data' de la respuesta debe ser una lista")
            all_items.extend(items)
            meta = data.get("meta") or {}
            total_pages = max(1, int(meta.get("total_pages", 1)))
            if page >= total_pages:
                break
            page += 1
        return all_items

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "StatsAPIClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def requests_made(self) -> int:
        with self._request_count_lock:
            return self._requests_made

    def __repr__(self) -> str:
        return (
            f"StatsAPIClient(requests_made={self.requests_made}, "
            f"rpm_limit={self.rate_limiter.max_rpm})"
        )
