"""Name-keyed cache for f000 / diffmap-weight estimates.

The key mirrors the legacy ``get_name_json`` identity — ``<basename>_<amp>_<dmin>``
— so a dark map's f000 is computed once and reused across runs and across every
triggered set that shares it. Policy comes from ``RunSettings.cache``:

    reuse     -> in-memory memo -> disk JSON -> compute + save
    recompute -> compute + save (ignore any existing value)
    off       -> compute only (no memo, no disk)

``read_cache`` / ``write_cache`` are the two-phase primitives (used where the
value is produced as a side effect of a larger computation, e.g. tv/k weights);
``cached_json`` is the one-shot convenience layered on top.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from .config import RunSettings
from .logger import setup_logger

logger = setup_logger()

# module-level within-run memo, keyed by (cache_folder, key)
_MEMO: dict[tuple[str, str], dict] = {}


def cache_key(
    source_name: str, amplitude_column: str, resolution: float, extra: str = ""
) -> str:
    """``<file-stem>_<amplitude_column>_<resolution:.4f>[_<extra>]``.

    ``extra`` encodes any additional inputs the cached value depends on (e.g. the
    f000 ``solvent_bounds``), so changing them invalidates the entry instead of
    serving a stale value under ``cache=reuse``.
    """
    key = f"{Path(source_name).stem}_{amplitude_column}_{resolution:.4f}"
    return f"{key}_{extra}" if extra else key


def _cache_path(naming: RunSettings, key: str) -> Path:
    return Path(naming.cache_folder) / f"{key}.json"


def clear_memo() -> None:
    """Drop the in-memory memo (test helper)."""
    _MEMO.clear()


def read_cache(
    naming: RunSettings, key: str, *, warn_on_reuse: bool = False, label: str = "cache"
) -> Optional[dict]:
    """Return a cached dict for ``key`` (memo then disk) under the ``reuse`` policy.

    Returns ``None`` on a miss or when the policy is not ``reuse``.
    """
    if naming.cache != "reuse":
        return None
    emit = logger.warning if warn_on_reuse else logger.info
    memo_key = (str(naming.cache_folder), key)
    if memo_key in _MEMO:
        emit("%s: in-memory hit for %s", label, key)
        return _MEMO[memo_key]
    path = _cache_path(naming, key)
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        emit("%s: disk hit %s", label, path)
        _MEMO[memo_key] = data
        return data
    return None


def write_cache(naming: RunSettings, key: str, data: dict, *, label: str = "cache") -> dict:
    """Coerce values to float and persist under ``key`` (unless policy is ``off``)."""
    data = {k: float(v) for k, v in data.items()}
    if naming.cache == "off":
        return data
    _MEMO[(str(naming.cache_folder), key)] = data
    path = _cache_path(naming, key)
    with open(path, "w") as f:
        json.dump(data, f)
    logger.info("%s: wrote %s", label, path)
    return data


def cached_json(
    naming: RunSettings,
    key: str,
    compute: Callable[[], dict],
    *,
    warn_on_reuse: bool = False,
    label: str = "cache",
) -> dict:
    """Return a cached JSON-able dict for ``key``, computing + saving on a miss."""
    hit = read_cache(naming, key, warn_on_reuse=warn_on_reuse, label=label)
    if hit is not None:
        return hit
    return write_cache(naming, key, compute(), label=label)
