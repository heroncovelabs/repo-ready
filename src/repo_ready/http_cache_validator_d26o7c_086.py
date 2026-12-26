"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` field value into an immutable
:class:`CacheControl`.  Directive names are matched case-insensitively.  Known
directives with an invalid argument (for example a negative or non-integer
``max-age``) are recorded in ``malformed`` and ignored instead of raising.

``freshness_lifetime`` returns the explicit lifetime of a response, using
``s-maxage`` only for shared caches.  ``current_age`` implements the age
calculation of RFC 9111 section 4.2.3.  ``decide_cache_action`` returns one of
the :data:`ACTIONS` strings for a request/response pair.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Absent directives are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple = field(default_factory=tuple)


def _delta_seconds(value: str) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if it is not one."""
    text = value.strip().strip('"').strip()
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    return int(text)


def parse_age(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value.  Return ``None`` if it is missing or invalid."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("Age value must be a str or None")
    return _delta_seconds(value)


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` field value.  ``None`` or empty yields no directives.

    Unknown directives are ignored.  Malformed delta-seconds are reported in
    ``malformed`` and do not set their directive.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control value must be a str or None")

    fields: dict = {}
    malformed: list = []
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        if name in ("max-age", "s-maxage", "stale-while-revalidate"):
            seconds = _delta_seconds(arg) if sep else None
            if seconds is None:
                malformed.append(item)
                continue
            key = {
                "max-age": "max_age",
                "s-maxage": "s_maxage",
                "stale-while-revalidate": "stale_while_revalidate",
            }[name]
            fields.setdefault(key, seconds)
        elif name in ("no-cache", "private"):
            # An optional field-name list is accepted and not interpreted.
            fields[name.replace("-", "_")] = True
        elif name in ("no-store", "must-revalidate", "immutable", "public"):
            fields[name.replace("-", "_")] = True
    return CacheControl(malformed=tuple(malformed), **fields)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (0 if none is given).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore it.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[int] = None,
) -> float:
    """Return the current age per RFC 9111 section 4.2.3.

    All times are epoch seconds.  ``date`` defaults to ``response_time`` when the
    origin sent no ``Date``.  ``age_header`` is the parsed ``Age`` value; pass
    ``None`` when it is missing or invalid.
    """
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = (age_header or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: float,
) -> str:
    """Return ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

    Precedence: ``no-store`` on either side bypasses the cache.  A shared cache
    also bypasses ``private`` responses.  ``no-cache`` forces revalidation.  A
    request ``max-age`` caps the acceptable age.  Stale responses may be served
    only within ``stale-while-revalidate`` and never when the response says
    ``must-revalidate``.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if request.max_age is not None and current_age > request.max_age:
        return REVALIDATE
    lifetime = freshness_lifetime(response, shared=shared)
    if current_age < lifetime:
        return STORE_FRESH
    window = response.stale_while_revalidate or 0
    if window > 0 and not response.must_revalidate and current_age - lifetime <= window:
        return SERVE_STALE
    return REVALIDATE
