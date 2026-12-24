"""Parse RFC 9111 ``Cache-Control`` directives and decide how to use a cached response.

Pure standard library.  :func:`parse_cache_control` turns a header value into a
:class:`CacheControl` record (directive names are case-insensitive).  Malformed
delta-second directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``stale-if-error``) are never trusted: they are dropped and their names are
listed in :attr:`CacheControl.malformed`.

:func:`freshness_lifetime` picks the lifetime for a shared or private cache,
:func:`current_age` implements the RFC 9111 section 4.2.3 age calculation and
:func:`decide` returns one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused at all;
- ``store_fresh``: the stored response is fresh and may be served;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``;
- ``revalidate``: the cache must revalidate with the origin before use.

Times are integer or float seconds (epoch for ``date``/``now``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

#: Possible cache actions, in no particular order.
BYPASS = "bypass"
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
ACTIONS: tuple[str, ...] = (BYPASS, STORE_FRESH, SERVE_STALE, REVALIDATE)

#: RFC 9111 section 1.2.2: delta-seconds larger than this are clamped.
MAX_DELTA_SECONDS = 2147483648

_DELTA_RE = re.compile(r"[0-9]+")
_DELAY_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "no-transform": "no_transform",
    "only-if-cached": "only_if_cached",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent delta directives are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    unknown: tuple[str, ...] = ()
    malformed: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: the ``action`` and a short ``reason``."""

    action: str
    reason: str


def _parse_delta(raw: str) -> int | None:
    """Return the clamped delta-seconds for ``raw`` or ``None`` when malformed."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` yield no directives.

    The first occurrence of a directive wins; a repeated or malformed delta
    directive is recorded in ``malformed`` instead of being used.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, object] = {}
    unknown: list[str] = []
    malformed: list[str] = []
    for item in header.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in values or name in unknown or name in malformed:
            continue
        if name in _DELAY_DIRECTIVES:
            delta = _parse_delta(raw) if sep else None
            if delta is None:
                malformed.append(name)
            else:
                values[name] = delta
        elif name in _FLAG_DIRECTIVES and not sep:
            values[name] = True
        else:
            unknown.append(name)
    fields = {
        "max_age": values.get("max-age"),
        "s_maxage": values.get("s-maxage"),
        "stale_while_revalidate": values.get("stale-while-revalidate"),
        "stale_if_error": values.get("stale-if-error"),
    }
    for directive, attribute in _FLAG_DIRECTIVES.items():
        fields[attribute] = bool(values.get(directive, False))
    return CacheControl(
        **fields,  # type: ignore[arg-type]
        unknown=tuple(unknown),
        malformed=tuple(malformed),
    )


def parse_age_header(header: str | None) -> int | None:
    """Return the ``Age`` header as clamped seconds, or ``None`` when absent or malformed."""
    if header is None:
        return None
    if not isinstance(header, str):
        raise TypeError(f"Age header must be a string or None, got {type(header).__name__}")
    return _parse_delta(header)


def freshness_lifetime(control: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a shared or private cache.

    ``s-maxage`` overrides ``max-age`` only for a shared cache.  Without either
    delta directive the lifetime is ``0`` (no heuristic freshness is applied).
    """
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` as epoch seconds (``None`` uses the response
    time), ``age`` is the ``Age`` header value as text (malformed text counts as
    0) or a non-negative integer (``None`` means 0).
    Every time must be a number and ``request_time <= response_time <= now``.
    """
    for label, value in (("request_time", request_time), ("response_time", response_time), ("now", now)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if request_time > response_time or response_time > now:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    if date is not None and (isinstance(date, bool) or not isinstance(date, (int, float))):
        raise TypeError(f"date must be a number or None, got {type(date).__name__}")
    if isinstance(age, str):
        age = parse_age_header(age)
    if age is not None and (isinstance(age, bool) or not isinstance(age, int) or age < 0):
        raise ValueError("age must be a non-negative integer, an Age header string or None")
    origin_date = response_time if date is None else date
    apparent_age = max(0.0, response_time - origin_date)
    corrected_age_value = (age or 0) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    *,
    shared: bool,
    age: float,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache should use a stored response of the given ``age``.

    ``no-store`` on either side bypasses the cache, as does ``private`` for a
    shared cache.  A request ``no-cache`` or a ``max-age`` the response is older
    than forces revalidation.  A stale response may be served only within its
    ``stale-while-revalidate`` window and only when ``must-revalidate`` is absent.
    """
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        raise TypeError(f"age must be a number, got {type(age).__name__}")
    if age < 0:
        raise ValueError("age must not be negative")
    if response.no_store or (request is not None and request.no_store):
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if request is not None and request.no_cache:
        return CacheDecision(REVALIDATE, "request no-cache")
    if response.no_cache:
        return CacheDecision(REVALIDATE, "response no-cache")
    lifetime = freshness_lifetime(response, shared=shared)
    if request is not None and request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")
    overdue = age - lifetime
    if (
        response.stale_while_revalidate is not None
        and not response.must_revalidate
        and overdue <= response.stale_while_revalidate
    ):
        return CacheDecision(SERVE_STALE, "within stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")
