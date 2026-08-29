import os
import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import psycopg2
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")
logger = logging.getLogger(__name__)

_AVAILABILITY_CACHE: dict[str, Any] = {
    "checked_at": 0.0,
    "ok": None,
    "error": "",
}


def get_db_config() -> Dict[str, Any]:
    return {
        "dbname": os.getenv("POSTGRES_DBNAME", "sunday"),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", "postgres"),
        "host": os.getenv("POSTGRES_HOST", "127.0.0.1"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "connect_timeout": int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "2")),
    }


def get_connection(db_config: Optional[Dict[str, Any]] = None):
    return psycopg2.connect(**(db_config or get_db_config()))


def is_postgres_available(
    db_config: Optional[Dict[str, Any]] = None,
    *,
    max_age_seconds: float = 15.0,
    log_errors: bool = False,
) -> bool:
    now = time.time()
    cached = _AVAILABILITY_CACHE.get("ok")
    checked_at = float(_AVAILABILITY_CACHE.get("checked_at", 0.0) or 0.0)
    if cached is not None and (now - checked_at) < max_age_seconds:
        return bool(cached)

    try:
        conn = get_connection(db_config)
        conn.close()
        _AVAILABILITY_CACHE.update({"checked_at": now, "ok": True, "error": ""})
        return True
    except Exception as exc:
        _AVAILABILITY_CACHE.update({"checked_at": now, "ok": False, "error": str(exc)})
        if log_errors:
            logger.warning("PostgreSQL unavailable: %s", exc)
        return False
