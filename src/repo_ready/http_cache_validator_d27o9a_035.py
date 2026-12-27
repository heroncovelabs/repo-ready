"""Parse HTTP ``Cache-Control`` directives and decide how a cache should act.

Pure standard library, modelled on RFC 9111.  :func:`parse_cache_control`
turns a header value into a :class:`CacheControl` record; directive names are
case-insensitive.  :func:`freshness_lifetime`, :func:`current_age` and
:func:`decide` then compute, for a stored response, its freshness lifetime,
its current age and one of the actions in :data:`ACTIONS`:

- ``store_fresh``: the response is fresh and may be stored and served;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``revalidate``: the response must be revalidated before use;
- ``bypass``: the response must not be stored or served from the cache.

Malformed delta-seconds values (negative, non-integer, empty, or conflicting
duplicates) are never fatal: the directive is ignored and its name is recorded
in :attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA` are clamped to
it.  Only explicit freshness (``max-age`` / ``s-maxage``) is modelled; ``Expires``
and heuristic freshness are out of scope.  Times are integer seconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Cache actions, in documentation order.
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

#: Largest delta-seconds value accepted; larger values are clamped to it.
MAX_DELTA = 2147483648

_DELTA_RE = re.compile(r"[0-9]+")
_CHUNK_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[^,]+')
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "proxy-revalidate", "immutable", "public", "private"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent delta-seconds are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide` and a short machine-readable reason."""

    action: str
    reason: str


def _delta(value: str) -> int | None:
    """Return ``value`` as clamped delta-seconds, or ``None`` when malformed."""
    if not _DELTA_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value (request or response).

    ``None`` or an empty string yields a record with no directives set.  Unknown
    directives are ignored.  Malformed or conflicting delta-seconds directives
    are ignored and listed, lower-cased, in ``invalid``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(header).__name__}")
    values: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for chunk in _CHUNK_RE.findall(header):
        name, has_value, value = chunk.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            parsed = _delta(value) if has_value else None
            if parsed is None or (name in values and values[name] != parsed):
                if name not in invalid:
                    invalid.append(name)
                values.pop(name, None)
                continue
            values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        public="public" in flags,
        private="private" in flags,
        invalid=tuple(invalid),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when absent or malformed.

    Negative, non-integer and empty values are malformed and return ``None``
    rather than raising, so callers can treat them as an absent header.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age must be a string or None, got {type(value).__name__}")
    return _delta(value.strip())


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds of a response.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  With neither directive the lifetime is
    ``0``, so the response is stale on arrival.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
    age: int | None = None,
) -> int:
    """Return the current age in seconds, following RFC 9111 section 4.2.3.

    ``date`` is the origin ``Date`` as epoch seconds, ``request_time`` and
    ``response_time`` are when the request was sent and the response received,
    ``now`` is the current time, and ``age`` is the parsed ``Age`` header (or
    ``None``).  Requires ``request_time <= response_time <= now``.
    """
    date = _check_seconds("date", date)
    request_time = _check_seconds("request_time", request_time)
    response_time = _check_seconds("response_time", response_time)
    now = _check_seconds("now", now)
    if age is not None:
        age = _check_seconds("age", age)
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool = False,
    age: int = 0,
) -> CacheDecision:
    """Decide what a cache does with a stored response of the given age.

    Precedence: ``no-store`` on either message gives ``bypass``; a ``private``
    response is bypassed by a shared cache; ``no-cache`` on either message gives
    ``revalidate``.  Otherwise the response is fresh while ``age`` is below its
    freshness lifetime, and a request ``max-age`` below ``age`` forces
    ``revalidate``.  A stale response within its ``stale-while-revalidate``
    window is ``serve_stale`` unless the response is ``must-revalidate`` or
    ``proxy-revalidate`` (shared only); anything else is ``revalidate``.
    """
    age = _check_seconds("age", age)
    request = request if request is not None else CacheControl()
    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private")
    if request.no_cache or response.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "request-max-age")
    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate or 0
    if window and not must_revalidate and age < lifetime + window:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")
