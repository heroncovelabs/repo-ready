"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value into a :class:`CacheControl` record (directive names are matched
case-insensitively).  Malformed delta-seconds values (negative, signed or
non-integer) are never fatal: the directive is ignored and its name is recorded
in ``CacheControl.malformed``.

:func:`freshnessLifetime` gives the lifetime in seconds for shared or private
caches (``s-maxage`` overrides ``max-age`` only for shared caches),
:func:`currentAge` implements the RFC 9111 section 4.2.3 age calculation, and
:func:`decideCacheAction` returns one of :data:`ACTIONS`:

- ``bypass``: do not store, do not serve from cache (``no-store`` on either
  side, or a ``private`` response seen by a shared cache);
- ``store_fresh``: the stored response is fresh and may be served;
- ``serve_stale``: the response is stale but ``stale-while-revalidate`` allows
  serving it while revalidation happens in the background;
- ``revalidate``: the response must be validated with the origin first.

``no-store`` always wins over every other directive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "currentAge",
    "decideCacheAction",
    "freshnessLifetime",
    "parseCacheControl",
    "parse_cache_control",
    "decide_cache_action",
    "current_age",
    "freshness_lifetime",
]

BYPASS = "bypass"
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
ACTIONS: tuple[str, ...] = (BYPASS, STORE_FRESH, SERVE_STALE, REVALIDATE)

_DELTA_RE = re.compile(r"[0-9]+")
_KNOWN_FLAGS = frozenset({"no-cache", "no-store", "must-revalidate", "proxy-revalidate", "immutable", "private", "public"})
_DELTA_NAMES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; absent delta directives are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decideCacheAction`: the ``action`` and a short ``reason``."""

    action: str
    reason: str


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def _check_delta(name: str, raw: str | None, values: dict[str, int | None], malformed: list[str]) -> None:
    text = _strip_quotes(raw.strip()) if raw is not None else ""
    if not _DELTA_RE.fullmatch(text):
        malformed.append(name)
        return
    values[name] = int(text)


def parseCacheControl(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or blank yields no directives.

    Raises :class:`TypeError` when ``value`` is neither a string nor ``None``.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control value must be a string or None, got {type(value).__name__}")
    flags: set[str] = set()
    deltas: dict[str, int | None] = {}
    malformed: list[str] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_NAMES:
            _check_delta(name, arg if sep else None, deltas, malformed)
        elif name in _KNOWN_FLAGS:
            flags.add(name)
        else:
            continue
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        stale_if_error=deltas.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


parse_cache_control = parseCacheControl


def freshnessLifetime(control: CacheControl, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds.

    ``s-maxage`` applies only to shared caches and overrides ``max-age`` there.
    Without either directive the lifetime is ``0`` (no heuristic freshness).
    """
    if not isinstance(control, CacheControl):
        raise TypeError(f"control must be a CacheControl, got {type(control).__name__}")
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    return 0


def _non_negative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    return value


def _parse_age_header(age: str | int | None) -> int:
    """Return the Age header as seconds; malformed or negative values count as 0."""
    if age is None:
        return 0
    if isinstance(age, bool):
        return 0
    if isinstance(age, int):
        return age if age >= 0 else 0
    if isinstance(age, str) and _DELTA_RE.fullmatch(age.strip()):
        return int(age.strip())
    return 0


def currentAge(
    requestTime: float,
    responseTime: float,
    now: float,
    dateValue: float | None = None,
    ageHeader: str | int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``requestTime``, ``responseTime`` and ``now`` are epoch seconds; ``dateValue``
    is the origin ``Date`` as epoch seconds (``None`` when absent).  A malformed
    ``ageHeader`` (negative or non-integer text) is ignored and counts as ``0``.
    """
    request_time = _non_negative("requestTime", requestTime)
    response_time = _non_negative("responseTime", responseTime)
    current = _non_negative("now", now)
    if response_time < request_time:
        raise ValueError("responseTime must not be earlier than requestTime")
    if current < response_time:
        raise ValueError("now must not be earlier than responseTime")
    apparent_age = 0.0
    if dateValue is not None:
        apparent_age = max(0.0, response_time - _non_negative("dateValue", dateValue))
    response_delay = response_time - request_time
    corrected_age_value = _parse_age_header(ageHeader) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = current - response_time
    return int(corrected_initial_age + resident_time)


def decideCacheAction(
    response: CacheControl,
    request: CacheControl | None = None,
    shared: bool = False,
    age: int = 0,
) -> CacheDecision:
    """Decide what a cache does with a stored response of ``age`` seconds.

    ``no-store`` on the request or response always gives ``bypass``; a
    ``private`` response is bypassed by a shared cache.  ``no-cache`` forces
    ``revalidate``.  A fresh response gives ``store_fresh``; a stale one gives
    ``serve_stale`` while within ``stale-while-revalidate`` (never when the
    response says ``must-revalidate``), otherwise ``revalidate``.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheControl):
        raise TypeError(f"request must be a CacheControl or None, got {type(request).__name__}")
    if isinstance(age, bool) or not isinstance(age, int):
        raise TypeError(f"age must be an integer, got {type(age).__name__}")
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age}")
    if (request is not None and request.no_store) or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if (request is not None and request.no_cache) or response.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")
    lifetime = freshnessLifetime(response, shared)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and not response.must_revalidate and age - lifetime <= swr:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")


decide_cache_action = decideCacheAction
current_age = currentAge
freshness_lifetime = freshnessLifetime
