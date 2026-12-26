"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111.  :func:`parse_cache_control`
reads a request or response ``Cache-Control`` header into a
:class:`CacheControl`.  Directive names are matched case-insensitively and
unknown directives are ignored.  The delta-seconds directives (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers,
optionally quoted; a malformed value (``max-age=-1``, ``max-age=soon``, a
missing value) is never raised as an error -- the directive is dropped and
its name recorded in :attr:`CacheControl.invalid`.  When a directive is
repeated, the first occurrence wins.  Values beyond 2**31 are capped at
2**31 (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide` combines them into one of four actions:

``bypass``
    Do not use or store the cached response: ``no-store`` on the request or
    the response, or a ``private`` response held by a shared cache.
``revalidate``
    Validate with the origin before use: ``no-cache`` on the request or the
    response, a request ``max-age`` the response is older than, or a stale
    response outside its ``stale-while-revalidate`` window (always, when it
    carries ``must-revalidate``, or ``proxy-revalidate`` in a shared cache).
``store_fresh``
    The response is fresh and may be served as is.  A fresh ``immutable``
    response is served even when the request asks for revalidation.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.

The checks run in that order, so ``no-store`` takes precedence over every
other directive.  A shared cache uses ``s-maxage`` in place of ``max-age``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

MAX_DELTA_SECONDS = 2**31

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
_DIRECTIVE_RE = re.compile(r'\s*([^=,\s]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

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
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        value = match.group(2)
        if value is not None:
            value = value.strip()
        attr = name.replace("-", "_")
        if name in _DELTA_DIRECTIVES:
            if attr in fields or name in invalid:
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[attr] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when absent or malformed."""
    return _parse_delta_seconds(value.strip() if value is not None else None)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response whose
    governing directive is malformed, or that has none, has lifetime 0.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    return response.max_age or 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> int:
    """Return the response's current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch; ``age_value`` is the parsed ``Age``
    header, if any.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` at ``age`` seconds old."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store:
        return result("bypass", "response is no-store")
    if request.no_store:
        return result("bypass", "request is no-store")
    if shared and response.private:
        return result("bypass", "private response in a shared cache")
    if response.no_cache:
        return result("revalidate", "response is no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result("store_fresh", "fresh immutable response")
    if request.no_cache:
        return result("revalidate", "request is no-cache")
    if request.max_age is not None and age > request.max_age:
        return result("revalidate", "older than request max-age")
    if fresh:
        return result("store_fresh", "response is fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result("revalidate", "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result("serve_stale", "within stale-while-revalidate window")
    return result("revalidate", "response is stale")


def evaluate(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Parse both headers and :func:`decide` in one call."""
    return decide(
        parse_cache_control(response_header),
        parse_cache_control(request_header),
        age=age,
        shared=shared,
    )
