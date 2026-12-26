"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value into a :class:`CacheControl` record; directive names are matched
case-insensitively.  Malformed delta-seconds (negative, non-integer, quoted or
empty) never raise: the directive is ignored and its name is recorded in
``CacheControl.invalid``.  :func:`parse_age` applies the same rule to the
``Age`` header.  :func:`current_age` implements the RFC 9111 section 4.2.3
age calculation and :func:`decide` returns a :class:`CacheDecision` whose
``action`` is one of :data:`ACTIONS`.

Simplifications
---------------
- Field-specific arguments of ``no-cache`` and ``private`` are treated as
  applying to the whole response (the conservative reading).
- Duplicate delta directives keep the first valid value.
- Delta-seconds larger than ``2**31 - 1`` are clamped to that value, as
  RFC 9111 section 1.2.1 requires.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Cache actions, in the order they are documented.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_MAX_DELTA = 2**31 - 1
_DELTA_RE = re.compile(r"[0-9]+")
_DIRECTIVE_RE = re.compile(r'(?:"[^"]*"|[^,"])+')
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "no-store",
        "no-cache",
        "must-revalidate",
        "proxy-revalidate",
        "immutable",
        "private",
        "public",
        "no-transform",
        "only-if-cached",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent delta directives are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    invalid: tuple[str, ...] = field(default=())


def _to_delta(text: str) -> int | None:
    """Return the clamped delta-seconds value, or ``None`` when malformed."""
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), _MAX_DELTA)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or blank gives defaults.

    Raises :class:`TypeError` when ``header`` is neither ``None`` nor a string.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for raw in _DIRECTIVE_RE.findall(header):
        name, sep, arg = raw.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if name in _DELTA_DIRECTIVES:
            value = _to_delta(arg) if sep else None
            if value is None:
                invalid.append(name)
            elif name not in deltas:
                deltas[name] = value
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        invalid=tuple(invalid),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when absent or malformed.

    Only plain decimal digits are accepted, so negative, fractional, signed or
    empty values yield ``None`` instead of raising.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age value must be a string or None, got {type(value).__name__}")
    return _to_delta(value.strip())


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds; ``reason`` is a
    short stable identifier explaining the action.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without either directive the lifetime is ``0``.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return float(value)


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` header as epoch seconds, ``age`` the parsed
    ``Age`` header, and the three times are the request and response times and
    the current time, all as epoch seconds.  A missing ``date`` gives an
    apparent age of zero.  Times must be finite, ``now`` must not precede
    ``response_time`` and ``response_time`` must not precede ``request_time``;
    a negative ``age`` is rejected with :class:`ValueError`.
    """
    request_time = _check_number("request_time", request_time)
    response_time = _check_number("response_time", response_time)
    now = _check_number("now", now)
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    if now < response_time:
        raise ValueError("now must not precede response_time")
    apparent_age = 0.0
    if date is not None:
        apparent_age = max(0.0, response_time - _check_number("date", date))
    corrected_age_value = 0.0
    if age is not None:
        if isinstance(age, bool) or not isinstance(age, int):
            raise TypeError(f"age must be an integer or None, got {type(age).__name__}")
        if age < 0:
            raise ValueError("age must not be negative")
        corrected_age_value = float(age) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    *,
    age: float,
    shared: bool = False,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache should treat a stored or incoming response.

    Precedence, first match wins:

    1. ``no-store`` on the request or response, or ``private`` for a shared
       cache: ``bypass``.
    2. ``no-cache`` on the request or response: ``revalidate``.
    3. Fresh (``age`` strictly below the lifetime, and within any request
       ``max-age``): ``store_fresh``.
    4. Stale, but within ``stale-while-revalidate`` and not
       ``must-revalidate``/``proxy-revalidate`` for a shared cache: ``serve_stale``.
    5. Otherwise: ``revalidate``.

    ``age`` must be a finite, non-negative number of seconds.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheControl):
        raise TypeError(f"request must be a CacheControl or None, got {type(request).__name__}")
    age_value = _check_number("age", age)
    if age_value < 0:
        raise ValueError("age must not be negative")
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_value)

    if (request is not None and request.no_store) or response.no_store:
        return result(BYPASS, "no_store")
    if shared and response.private:
        return result(BYPASS, "private_in_shared_cache")
    if (request is not None and request.no_cache) or response.no_cache:
        return result(REVALIDATE, "no_cache")
    request_limit = request.max_age if request is not None else None
    if age_value < lifetime and (request_limit is None or age_value <= request_limit):
        return result(STORE_FRESH, "fresh")
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "must_revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and request_limit is None and age_value - lifetime <= swr:
        return result(SERVE_STALE, "stale_while_revalidate")
    return result(REVALIDATE, "stale")
