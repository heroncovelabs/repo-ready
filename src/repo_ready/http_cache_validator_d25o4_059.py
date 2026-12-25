"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are matched case-insensitively, commas inside quoted strings
(``private="Set-Cookie, X-Token"``) do not split directives, and when a
directive appears more than once the first occurrence wins (RFC 9111
section 4.2.1).  The qualified forms ``no-cache="field"`` and
``private="field"`` are treated like their unqualified forms, the
conservative reading RFC 9111 permits.

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) take
delta-seconds: a non-negative integer, optionally quoted.  Values above
2**31 are clamped to 2**31 (section 1.2.2).  A missing, negative or
non-integer value never raises; the directive name is recorded in
:attr:`CacheControl.invalid` and its value becomes ``0``, so the response is
considered stale as section 4.2.1 encourages.

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide_cache_action` combines them into one of four
deterministic actions:

``bypass``
    Do not use or store the cached response: ``no-store`` on the request or
    response, ``private`` in a shared cache, or a shared cache answering an
    authorized request without ``public``, ``s-maxage`` or
    ``must-revalidate`` (section 3.5).
``revalidate``
    Validate with the origin before use: ``no-cache`` on the response, or on
    the request unless the response is fresh and ``immutable``; a request
    ``max-age`` the current age exceeds; or a stale response outside its
    ``stale-while-revalidate`` window or bound by ``must-revalidate``
    (``proxy-revalidate`` and ``s-maxage`` also bind shared caches).
``serve_stale``
    Serve the stale response while revalidating in the background, because
    the current age is within ``stale-while-revalidate`` seconds past the
    freshness lifetime (RFC 5861).
``store_fresh``
    The response is fresh: store it and serve it without contacting the
    origin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` field value."""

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
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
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
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on malformed input."""
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            attr = _AGE_DIRECTIVES[name]
            if attr in fields:
                continue
            seconds = _parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.add(name)
                seconds = 0
            fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))


def _coerce(directives: str | CacheControl | None) -> CacheControl:
    if isinstance(directives, CacheControl):
        return directives
    return parse_cache_control(directives)


def freshness_lifetime(
    response: str | CacheControl | None,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (section 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age``; then ``expires``
    minus ``date`` (both in epoch seconds).  Without any of them the
    lifetime is ``0``: heuristic freshness is not applied.
    """
    directives = _coerce(response)
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def parse_age(value: str | int | None) -> int:
    """Return the ``Age`` header as seconds; an invalid value is ignored as ``0``.

    A list-valued field uses its first member (RFC 9111 section 5.1).
    """
    if isinstance(value, int):
        return value if value >= 0 else 0
    if value is None:
        return 0
    seconds = _parse_delta_seconds(value.split(",", 1)[0])
    return 0 if seconds is None else seconds


def current_age(
    *,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
    age: str | int | None = None,
) -> int:
    """Return the response's current age in seconds (section 4.2.3).

    All times are epoch seconds: ``date`` from the ``Date`` header,
    ``request_time`` and ``response_time`` when the request was sent and the
    response received, and ``now``.  ``age`` is the ``Age`` header.
    """
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = parse_age(age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, corrected_initial_age + resident_time)


def decide_cache_action(
    response: str | CacheControl | None,
    request: str | CacheControl | None = None,
    *,
    age: int,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Decide how a shared or private cache handles a response of ``age`` seconds.

    ``response`` and ``request`` are ``Cache-Control`` field values or parsed
    :class:`CacheControl` objects; ``authorized`` marks a request carrying
    an ``Authorization`` header.  ``date`` and ``expires`` feed
    :func:`freshness_lifetime`.
    """
    res = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(res, shared=shared, date=date, expires=expires)
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if res.no_store or req.no_store:
        return decision(BYPASS, "no-store forbids storing the response")
    if shared and res.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    if (
        shared
        and authorized
        and not (res.public or res.must_revalidate or res.s_maxage is not None)
    ):
        return decision(BYPASS, "shared cache cannot reuse an authorized response")
    if res.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if fresh and res.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if req.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if req.max_age is not None and age > req.max_age:
        return decision(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    if res.must_revalidate or (
        shared and (res.proxy_revalidate or res.s_maxage is not None)
    ):
        return decision(REVALIDATE, "stale response must be revalidated")
    swr = res.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(SERVE_STALE, "within the stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
