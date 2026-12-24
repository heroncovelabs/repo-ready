"""Parse ``Cache-Control`` headers and decide what a cache may do (RFC 9111).

Pure standard library and deterministic: every timestamp is supplied by the
caller as whole seconds since the epoch.

Parsing
-------
Directive names are case-insensitive and unknown directives are ignored.  Age
values (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be ASCII
digits, optionally quoted.  A negative, non-integer or missing value is
rejected: the directive is treated as absent and its name is listed in
:attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS` are read
as that limit (RFC 9111 section 1.2.2).  The first occurrence of a repeated
directive wins.  The field-name forms ``no-cache="..."`` and ``private="..."``
are treated conservatively as the unqualified directive.

Decisions
---------
:func:`decide_cache_action` applies these rules, first match wins:

1. ``no-store`` on either side, or ``private`` in a shared cache: ``bypass``.
2. ``no-cache`` on either side: ``revalidate``.
3. The age exceeds the request ``max-age``: ``revalidate``.  A fresh
   ``immutable`` response ignores a request ``max-age=0`` (RFC 8246).
4. The age is below the freshness lifetime: ``store_fresh``.
5. Stale by less than ``stale-while-revalidate`` seconds (RFC 5861):
   ``serve_stale``, unless the request has ``max-age``, or the response has
   ``must-revalidate`` or, for shared caches, ``proxy-revalidate`` or
   ``s-maxage``.
6. Otherwise: ``revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
# A list member: quoted strings may hold commas; a lone quote is an ordinary
# character, so it cannot swallow the directives that follow it.
_MEMBER_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache may take, with the figures it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as delta-seconds, or ``None`` if it is malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Compare lengths first so that huge inputs are never converted.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    ``None`` or an empty string yields no directives.  Raises
    :class:`TypeError` for any other non-string.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    values: dict[str, int | bool] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for member in _MEMBER_RE.findall(header):
        name, _, argument = member.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        field = name.replace("-", "_")
        if name in _FLAG_DIRECTIVES:
            values[field] = True
        elif name in _AGE_DIRECTIVES:
            argument = argument.strip()
            if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                argument = argument[1:-1]
            seconds = _delta_seconds(argument)
            if seconds is None:
                invalid.append(name)
            else:
                values[field] = seconds
    return CacheControl(invalid=tuple(invalid), **values)


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires - date``.  Without any of these the lifetime is ``0``; no
    heuristic freshness is applied.
    """
    for name, value in (("expires", expires), ("date", date)):
        if value is not None:
            _require_int(name, value)
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def compute_current_age(
    *,
    now: int,
    response_time: int,
    request_time: int | None = None,
    date_value: int | None = None,
    age_value: int | str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``request_time`` defaults to ``response_time``.  ``age_value`` is the
    ``Age`` header; a negative or non-integer value is ignored.  Negative
    intervals caused by clock skew count as ``0``.  Raises :class:`TypeError`
    if a timestamp is not an integer.
    """
    if request_time is None:
        request_time = response_time
    _require_int("now", now)
    _require_int("response_time", response_time)
    _require_int("request_time", request_time)
    apparent_age = 0
    if date_value is not None:
        _require_int("date_value", date_value)
        apparent_age = max(0, response_time - date_value)

    age = 0
    if isinstance(age_value, str):
        age = _delta_seconds(age_value.strip()) or 0
    elif isinstance(age_value, int) and not isinstance(age_value, bool):
        age = min(max(0, age_value), MAX_DELTA_SECONDS)

    corrected_age = age + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def decide_cache_action(
    request_header: str | None,
    response_header: str | None,
    *,
    current_age: int,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache may use a response.

    See the module docstring for the rules.  Raises :class:`TypeError` for
    wrongly typed input and :class:`ValueError` if ``current_age`` is negative.
    """
    _require_int("current_age", current_age)
    if current_age < 0:
        raise ValueError("current_age must not be negative")
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = compute_freshness_lifetime(
        response, shared=shared, expires=expires, date=date
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return decision(REVALIDATE, "no-cache")

    fresh = current_age < lifetime
    reload_of_immutable = fresh and response.immutable and request.max_age == 0
    if (
        request.max_age is not None
        and current_age > request.max_age
        and not reload_of_immutable
    ):
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    stale_forbidden = (
        request.max_age is not None
        or response.must_revalidate
        or (shared and (response.proxy_revalidate or response.s_maxage is not None))
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None:
        if current_age - lifetime < window:
            return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")
