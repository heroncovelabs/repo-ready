"""Parse ``Cache-Control`` headers and decide what a cache does with a response.

Pure standard library, following RFC 9111 (HTTP Caching) plus the
``stale-while-revalidate`` (RFC 5861) and ``immutable`` (RFC 8246) extensions.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments are unquoted, and unknown directives are
ignored.  Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; values above
``2**31`` are capped at ``2**31`` (RFC 9111 section 1.2.2).  A missing,
negative or non-integer argument never raises: the directive is left unset and
its name is recorded in :attr:`CacheControl.invalid`.

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3.  :func:`decide_cache_action` combines them into one of four
actions, checked in this order:

``bypass``
    ``no-store`` on the request or response, or a ``private`` response in a
    shared cache.  The response must not be stored or served from cache.
``revalidate``
    A ``no-cache`` response, a request ``no-cache`` or a request ``max-age``
    the cached response is older than (both ignored for a fresh ``immutable``
    response), or a stale response that may not be served stale.
``store_fresh``
    The response is fresh and may be stored and served without contacting
    the origin.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window and no directive forbids serving it stale (``must-revalidate``,
    or ``proxy-revalidate``/``s-maxage`` in a shared cache).

A malformed ``max-age`` (or ``s-maxage`` in a shared cache) on the response
makes it stale, as RFC 9111 section 4.2.1 recommends for invalid freshness
information.
"""

from __future__ import annotations

import dataclasses
import re

DELTA_SECONDS_CAP = 2**31

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = {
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
_DIGITS = re.compile(r"[0-9]+")
_DIRECTIVE_SPLIT = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')


@dataclasses.dataclass(frozen=True)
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


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """The action a cache takes, with the numbers that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = _unquote(value)
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), DELTA_SECONDS_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` or ``""`` gives defaults."""
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    for part in _DIRECTIVE_SPLIT.split(header or ""):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw if sep else None)
            if seconds is None:
                invalid.add(name)
            else:
                fields.setdefault(_DELTA_DIRECTIVES[name], seconds)
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(response: CacheControl | str | None, *, shared: bool) -> int:
    """Seconds a response stays fresh; ``s-maxage`` wins in shared caches."""
    response = _as_cache_control(response)
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    return response.max_age or 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: str | int | None = None,
) -> int:
    """Current age in whole seconds per RFC 9111 section 4.2.3.

    Times are seconds since the epoch.  ``date_value`` defaults to
    ``response_time``; an absent or malformed ``Age`` header counts as 0.
    """
    if date_value is None:
        date_value = response_time
    if isinstance(age_value, int):
        age = max(age_value, 0)
    else:
        age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide what a shared or private cache does with a cached ``response``."""
    request = _as_cache_control(request)
    response = _as_cache_control(response)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(age, 0)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return decision("bypass", "no-store")
    if shared and response.private:
        return decision("bypass", "private response in shared cache")

    fresh = lifetime > age
    if response.no_cache:
        return decision("revalidate", "response no-cache")
    if not (fresh and response.immutable):
        if request.no_cache:
            return decision("revalidate", "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision("revalidate", "older than request max-age")
    if fresh:
        return decision("store_fresh", "fresh")

    stale_forbidden = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and age - lifetime <= window:
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
