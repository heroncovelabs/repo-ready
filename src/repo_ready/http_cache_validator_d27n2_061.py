"""Parse ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header -- a string, an iterable of header lines, or ``None`` -- into a
:class:`CacheControl`.  Directive names are matched case-insensitively,
commas inside quoted strings are respected, and quoted values are unquoted.
The understood directives are ``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``no-cache``, ``no-store``, ``must-revalidate``,
``proxy-revalidate``, ``immutable``, ``private`` and ``public``; others are
ignored.  The qualified forms ``no-cache="field"`` and ``private="field"``
are treated as their unqualified forms, the conservative reading.  When a
directive repeats, its first occurrence wins.

The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must hold a non-negative integer.  A missing,
negative or non-integer value never raises: the directive is recorded in
:attr:`CacheControl.invalid` with a message in :attr:`CacheControl.errors`
and its value stays ``None``.  Values beyond ``2**31`` are capped at
``2**31`` (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide` combines them into one of four
deterministic :data:`ACTIONS`:

``bypass``
    The response must not be stored: ``no-store`` on the request or the
    response, or ``private`` in a shared cache.
``revalidate``
    The stored response must be validated with the origin first: response or
    request ``no-cache``, an age above the request ``max-age``, or a stale
    response with no applicable ``stale-while-revalidate`` window.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.  Not allowed
    when ``must-revalidate`` applies, nor in a shared cache when
    ``proxy-revalidate`` or ``s-maxage`` applies.
``store_fresh``
    The response is fresh and may be stored and served as is.

A response whose applicable ``max-age`` or ``s-maxage`` is malformed is
considered stale (RFC 9111 section 4.2.1).  A fresh ``immutable`` response is
served without revalidation even when the request ``max-age`` is exceeded,
which is how user agents send a plain reload.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Iterable, Optional, Union

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

DELTA_SECONDS_CAP = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)
_DIGITS = re.compile(r"[0-9]+")

HeaderValue = Union[str, Iterable[str], None]


@dataclasses.dataclass(frozen=True)
class CacheControl:
    """The understood directives of one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset = frozenset()
    errors: tuple = ()


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """What a cache may do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple


def parse_delta_seconds(value: object) -> Optional[int]:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid.

    Accepts a non-negative ``int`` or a string of ASCII digits; results are
    capped at ``2**31``.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        seconds = value if value >= 0 else None
    elif isinstance(value, str) and _DIGITS.fullmatch(value.strip()):
        seconds = int(value.strip())
    else:
        return None
    return None if seconds is None else min(seconds, DELTA_SECONDS_CAP)


def _split_directives(header: str) -> list:
    """Split a header on commas that are not inside a quoted string."""
    parts, current = [], []
    in_quotes = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` header; malformed directives never raise."""
    if header is None:
        lines: Iterable[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    else:
        lines = header

    seen: dict = {}
    invalid: set = set()
    errors: list = []
    for line in lines:
        for part in _split_directives(line):
            name, sep, raw_value = part.partition("=")
            name = name.strip().lower()
            if not name or name in seen or name in invalid:
                continue
            if name in _FLAG_DIRECTIVES:
                seen[name] = True
            elif name in _DELTA_DIRECTIVES:
                value = _unquote(raw_value.strip()) if sep else None
                seconds = parse_delta_seconds(value) if value is not None else None
                if seconds is None:
                    invalid.add(name)
                    errors.append(f"{name}: invalid delta-seconds {raw_value.strip()!r}")
                else:
                    seen[name] = seconds

    return CacheControl(
        max_age=seen.get("max-age"),
        s_maxage=seen.get("s-maxage"),
        stale_while_revalidate=seen.get("stale-while-revalidate"),
        no_cache="no-cache" in seen,
        no_store="no-store" in seen,
        must_revalidate="must-revalidate" in seen,
        proxy_revalidate="proxy-revalidate" in seen,
        immutable="immutable" in seen,
        private="private" in seen,
        public="public" in seen,
        invalid=frozenset(invalid),
        errors=tuple(errors),
    )


def _as_cache_control(value: Union[CacheControl, HeaderValue]) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(
    response: Union[CacheControl, HeaderValue],
    *,
    shared: bool,
    expires: Optional[float] = None,
    date: Optional[float] = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``, then any cache uses ``max-age``,
    then ``expires - date`` (both in epoch seconds).  A malformed applicable
    directive, or no freshness information at all, gives ``0``.
    """
    cc = _as_cache_control(response)
    if shared and (cc.s_maxage is not None or "s-maxage" in cc.invalid):
        return cc.s_maxage or 0
    if cc.max_age is not None or "max-age" in cc.invalid:
        return cc.max_age or 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age: object = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds: when the request was sent, when the response
    arrived, the current time and the response ``Date``.  ``age`` is the
    ``Age`` header value; an invalid one is ignored (RFC 9111 section 5.1).
    """
    if isinstance(age, str):
        age = age.split(",")[0]
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: Union[CacheControl, HeaderValue],
    response: Union[CacheControl, HeaderValue],
    *,
    shared: bool,
    age: int,
    expires: Optional[float] = None,
    date: Optional[float] = None,
) -> CacheDecision:
    """Decide what a private or shared cache may do with a stored response.

    ``age`` is the response's current age in seconds, e.g. from
    :func:`current_age`; ``expires`` and ``date`` feed
    :func:`freshness_lifetime`.
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared, expires=expires, date=date)
    reasons = [f"response {error}" for error in resp.errors]
    reasons += [f"request {error}" for error in req.errors]

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, tuple(reasons + [reason]))

    if resp.no_store or req.no_store:
        side = "response" if resp.no_store else "request"
        return result(BYPASS, f"{side} no-store forbids storing")
    if shared and resp.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if req.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")

    if age < lifetime:
        if req.max_age is not None and age > req.max_age and not resp.immutable:
            return result(REVALIDATE, f"age {age}s exceeds request max-age {req.max_age}s")
        return result(STORE_FRESH, f"fresh: age {age}s < lifetime {lifetime}s")

    revalidation_required = resp.must_revalidate or (
        shared and (resp.proxy_revalidate or resp.s_maxage is not None)
    )
    window = resp.stale_while_revalidate
    if window is not None and not revalidation_required and age < lifetime + window:
        return result(
            SERVE_STALE,
            f"stale by {age - lifetime}s, within stale-while-revalidate {window}s",
        )
    return result(REVALIDATE, f"stale: age {age}s >= lifetime {lifetime}s")
