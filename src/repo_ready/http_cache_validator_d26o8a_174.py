"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are matched case-insensitively and the directives
``max-age``, ``s-maxage``, ``no-cache``, ``no-store``,
``stale-while-revalidate`` (RFC 5861), ``immutable`` (RFC 8246),
``private`` and ``public`` are recognised; other directives are ignored.
When a directive repeats, the first occurrence wins (RFC 9111 section 4.2.1).

Age-like directives take ``delta-seconds``: one or more ASCII digits,
optionally in quoted-string form (``max-age="60"``).  A missing, negative or
non-integer value (``max-age=-1``, ``max-age=1.5``, ``max-age=soon``) is
never raised as an error: the directive is left unset and its name is listed
in :attr:`CacheControl.malformed`.  Values above 2**31 are clamped to 2**31
(RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them into one of four
actions for a shared or private cache:

``bypass``
    Do not store or serve from cache: ``no-store`` on the request or the
    response, or ``private`` on a response seen by a shared cache.
``revalidate``
    Validate with the origin before use: ``no-cache``, a request ``max-age``
    the stored response is older than, or a stale response with no usable
    ``stale-while-revalidate`` window.
``serve_stale``
    Serve the stale response while revalidating in the background; it is
    still within its ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh and may be stored and served as is.  A fresh
    ``immutable`` response ignores request ``no-cache`` and ``max-age``.

A response whose applicable ``max-age`` or ``s-maxage`` is malformed has
invalid freshness information and is treated as stale (RFC 9111 section
4.2.1), so its freshness lifetime is 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
_DIRECTIVE = re.compile(
    r"""\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)""",
)


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` field value."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` when it is not valid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` field value; malformed parts never raise."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    for match in _DIRECTIVE.finditer(header or ""):
        name, raw = match.group(1).lower(), match.group(2)
        if name in values or name in malformed:
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw)
            if seconds is None:
                malformed.append(name)
            else:
                values[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[name] = True
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        immutable=bool(values.get("immutable")),
        private=bool(values.get("private")),
        public=bool(values.get("public")),
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age``; then ``Expires``
    minus ``Date`` (both as epoch seconds).  Without any of these, or when
    the applicable directive is malformed, the lifetime is 0.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  A missing or malformed ``Age`` header counts
    as 0, and a missing ``Date`` falls back to ``response_time``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> CacheDecision:
    """Return the cache action for ``response`` aged ``age`` seconds."""
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if not (fresh and response.immutable):
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
