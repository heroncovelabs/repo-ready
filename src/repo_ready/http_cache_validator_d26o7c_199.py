"""Parse HTTP ``Cache-Control`` and decide freshness per RFC 9111.

Pure standard library and deterministic: every time value is supplied by the
caller.  :func:`parse_cache_control` turns header text into a
:class:`CacheControl`, :func:`freshness_lifetime` and
:func:`compute_current_age` do the age arithmetic, and :func:`evaluate_cache`
combines them into a :class:`CacheDecision`.

Parsing
-------
Directive names are case-insensitive and values may be quoted.  Unknown
directives are ignored.  Delta-seconds must be ASCII digits; values above
:data:`MAX_DELTA_SECONDS` are capped to it (RFC 9111 section 1.2.2).  A
negative, non-integer or missing delta is not applied and its directive name is
listed in :attr:`CacheControl.invalid`.  The first occurrence of a delta
directive wins, even when it is malformed.

Decisions
---------
The first matching rule applies:

1. ``no-store`` on either side, or a ``private`` response in a shared cache:
   :data:`BYPASS`.
2. ``no-cache`` on either side: :data:`REVALIDATE`.
3. The age exceeds the request ``max-age``: :data:`REVALIDATE`.  A private
   cache ignores a request ``max-age=0`` (a reload) for a fresh ``immutable``
   response (RFC 8246).
4. The age is below the freshness lifetime: :data:`STORE_FRESH`.
5. The age is below lifetime plus ``stale-while-revalidate``:
   :data:`SERVE_STALE`, unless the request has ``max-age``, the response has
   ``must-revalidate``, or the cache is shared and the response has
   ``proxy-revalidate`` or ``s-maxage``.
6. Otherwise :data:`REVALIDATE`.

A response without an applicable ``max-age`` or ``s-maxage`` has a freshness
lifetime of ``0``; ``Expires`` and heuristic freshness are not considered.
Field-name arguments to ``private`` and ``no-cache`` are treated as applying to
the whole response.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value; larger values are capped to it.
MAX_DELTA_SECONDS = 2_147_483_648

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
# A list member: quoted strings keep their commas; a lone quote is literal, so
# an unterminated string cannot swallow the directives that follow it.
_MEMBER_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Recognised ``Cache-Control`` directives of one message."""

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
    """The action for a stored response, with the figures behind it."""

    action: str
    freshness_lifetime: int
    current_age: int | float
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header.

    ``header`` is one field value, an iterable of field values (repeated header
    lines, in order) or ``None`` for an absent header.  Malformed content never
    raises; a non-string field value raises :class:`TypeError`.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")

    flags: set[str] = set()
    deltas: dict[str, int | None] = {}
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("header field values must be strings")
        for member in _MEMBER_RE.findall(line):
            name, _, value = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_DIRECTIVES:
                flags.add(name)
            elif name in _DELTA_DIRECTIVES and name not in deltas:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                deltas[name] = _delta_seconds(value)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(name for name in _DELTA_DIRECTIVES if name in deltas and deltas[name] is None),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age if response.max_age is not None else 0


def _seconds(name: str, value: object) -> int | float:
    """Return ``value`` if it is a finite number of seconds, else raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def compute_current_age(
    *,
    now: int | float,
    response_time: int | float,
    request_time: int | float | None = None,
    date_value: int | float | None = None,
    age_value: int | str | None = None,
) -> int | float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds on one scale, such as the Unix epoch.  ``request_time``
    defaults to ``response_time`` and ``date_value`` (the parsed ``Date``
    header) may be omitted.  ``age_value`` is the ``Age`` header; a negative or
    non-integer value is ignored.  Negative intervals caused by clock skew
    count as zero.  Non-numeric times raise :class:`TypeError`, non-finite ones
    :class:`ValueError`.
    """
    now = _seconds("now", now)
    response_time = _seconds("response_time", response_time)
    if request_time is None:
        request_time = response_time
    else:
        request_time = _seconds("request_time", request_time)
    apparent_age: int | float = 0
    if date_value is not None:
        apparent_age = max(0, response_time - _seconds("date_value", date_value))
    age = None
    if isinstance(age_value, str):
        age = _delta_seconds(age_value.strip())
    elif isinstance(age_value, int) and not isinstance(age_value, bool) and age_value >= 0:
        age = min(age_value, MAX_DELTA_SECONDS)
    corrected_age = (age or 0) + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def evaluate_cache(
    response_header: str | Iterable[str] | None,
    request_header: str | Iterable[str] | None = None,
    *,
    current_age: int | float = 0,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache should treat a response of age ``current_age``.

    ``shared`` selects shared-cache (proxy, CDN) rather than private-cache
    rules.  A non-numeric ``current_age`` raises :class:`TypeError`; a negative
    or non-finite one raises :class:`ValueError`.
    """
    age = _seconds("current_age", current_age)
    if age < 0:
        raise ValueError("current_age must not be negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decide(BYPASS, "private response in a shared cache")
    if response.no_cache or request.no_cache:
        return decide(REVALIDATE, "no-cache requires validation")

    fresh = age < lifetime
    reload_immutable = not shared and fresh and response.immutable and request.max_age == 0
    if request.max_age is not None and age > request.max_age and not reload_immutable:
        return decide(REVALIDATE, "age exceeds the request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")

    stale_forbidden = (
        request.max_age is not None
        or response.must_revalidate
        or (shared and (response.proxy_revalidate or response.s_maxage is not None))
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and age < lifetime + window:
        return decide(SERVE_STALE, "within the stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
