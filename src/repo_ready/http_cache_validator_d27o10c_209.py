"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into an immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be plain ASCII digits; negative, non-integer
or otherwise malformed values are dropped and reported in
:attr:`CacheControl.invalid` instead of raising.  Conflicting duplicates are
treated the same way.

``freshness_lifetime`` picks the lifetime for a shared or private cache
(``s-maxage`` overrides ``max-age`` only for shared caches), ``current_age``
implements the RFC 9111 section 4.2.3 age calculation, and ``decide_action``
returns one of the deterministic actions in :data:`ACTIONS`.  Only the
standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds values above 2^31 are clamped.
MAX_DELTA_SECONDS = 2147483648

_DELTA_RE = re.compile(r"[0-9]+")
_ITEM_RE = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,"])+')
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` lists the directive names whose values were malformed or
    conflicting and therefore ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = field(default=())


def _parse_delta(value: str | None) -> int | None:
    """Return a delta-seconds value, or ``None`` if it is not valid."""
    if value is None or not _DELTA_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when missing or malformed."""
    if not isinstance(value, str):
        return None
    return _parse_delta(value.strip())


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None``, empty input and non-string input yield an empty
    :class:`CacheControl`.  Malformed input never raises.
    """
    if not isinstance(header, str):
        return CacheControl()

    values: dict[str, str | None] = {}
    invalid: list[str] = []
    for raw in _ITEM_RE.findall(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value = value.strip() if sep else None
        if value is not None and len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in values and values[name] != value:
            invalid.append(name)
            values[name] = None
            continue
        values[name] = value

    delta: dict[str, int | None] = {}
    for name in _DELTA_DIRECTIVES:
        if name not in values:
            continue
        parsed = _parse_delta(values[name])
        if parsed is None:
            invalid.append(name)
        delta[name] = parsed

    return CacheControl(
        max_age=delta.get("max-age"),
        s_maxage=delta.get("s-maxage"),
        stale_while_revalidate=delta.get("stale-while-revalidate"),
        no_cache="no-cache" in values,
        no_store="no-store" in values,
        immutable="immutable" in values,
        private="private" in values,
        public="public" in values,
        invalid=tuple(dict.fromkeys(invalid)),
    )


def freshness_lifetime(cc: CacheControl, shared: bool) -> int | None:
    """Return the freshness lifetime in seconds, or ``None`` if unknown.

    A shared cache uses ``s-maxage`` when present and otherwise ``max-age``.
    A private cache ignores ``s-maxage``.
    """
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    return cc.max_age


def current_age(
    age_value: int | None,
    date_value: float,
    response_time: float,
    request_time: float,
    now: float,
) -> float:
    """Compute the current age of a stored response (RFC 9111 section 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` if absent), while
    ``date_value``, ``response_time``, ``request_time`` and ``now`` are epoch
    seconds.  Clock skew that would make the age negative is clamped to zero.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    response: CacheControl,
    age: float,
    *,
    shared: bool,
    request: CacheControl | None = None,
) -> str:
    """Return the cache action for a stored response of the given ``age``.

    Precedence: ``no-store`` (request or response) and, for shared caches, a
    ``private`` response yield ``bypass``.  ``no-cache`` on either side yields
    ``revalidate``.  A fresh response is ``store_fresh``.  A stale response is
    ``serve_stale`` while within its ``stale-while-revalidate`` window,
    otherwise ``revalidate``.  The request ``max-age`` caps the acceptable age.
    """
    request = request or CacheControl()

    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE

    within_request_limit = request.max_age is None or age <= request.max_age
    lifetime = freshness_lifetime(response, shared)
    if lifetime is not None and age < lifetime and within_request_limit:
        return STORE_FRESH

    swr = response.stale_while_revalidate
    if (
        swr is not None
        and lifetime is not None
        and within_request_limit
        and age - lifetime <= swr
    ):
        return SERVE_STALE
    return REVALIDATE
