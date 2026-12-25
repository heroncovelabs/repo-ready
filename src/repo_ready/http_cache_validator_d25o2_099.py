"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching) plus the
``stale-while-revalidate`` (RFC 5861) and ``immutable`` (RFC 8246) extensions.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments may contain commas, and the first
occurrence of a repeated directive wins (RFC 9111 section 4.2.1).  An age
directive (``max-age``, ``s-maxage``, ``stale-while-revalidate``) whose
argument is missing, negative or not an integer is never raised as an error:
its value is left as ``None`` and its name is listed in
:attr:`CacheControl.invalid`.  Values above 2**31 are capped at 2**31
(RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide_cache_action` combines them into
one of four actions:

``bypass``
    ``no-store`` on the request or the response, or ``private`` on a response
    seen by a shared cache.  ``no-store`` takes precedence over every other
    directive.
``revalidate``
    The stored response must be validated with the origin: the response has
    ``no-cache``, the request has ``no-cache`` or a ``max-age`` the current
    age exceeds, or the response is stale and may not be served stale.
``store_fresh``
    The response is fresh and may be used without contacting the origin.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window, so
    it may be served while a background revalidation runs.  This is refused
    when the age exceeds a request ``max-age`` or ``must-revalidate`` applies,
    and for shared caches also when ``proxy-revalidate`` or ``s-maxage`` is
    present (RFC 9111 section 4.2.4).

A malformed response freshness directive makes the response stale
(RFC 9111 section 4.2.1); a malformed request directive is ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "DELTA_SECONDS_CAP",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
DELTA_SECONDS_CAP = 2**31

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
_DIGITS = re.compile(r"[0-9]+")
# One list member: anything up to the next comma outside a quoted string.
_MEMBER = re.compile(r'(?:"(?:[^"\\]|\\.)*"?|[^,"])+')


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
    """The action a cache should take, with the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed.

    Accepts an ``int`` or a string of ASCII digits, optionally quoted.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, DELTA_SECONDS_CAP) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), DELTA_SECONDS_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; unknown directives are ignored."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for member in _MEMBER.findall(header or ""):
        name, has_argument, argument = member.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            if name in ages or name in invalid:
                continue
            value = parse_delta_seconds(argument) if has_argument else None
            if value is None:
                invalid.append(name)
            else:
                ages[name] = value
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` in preference to ``max-age``.  A
    malformed directive that would have applied makes the lifetime 0.
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    age_header: object = None,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the stored response's current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  A malformed ``Age`` header is ignored
    (RFC 9111 section 5.1).
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_cache_action(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should answer ``request`` with a stored ``response``.

    ``request`` and ``response`` may be parsed :class:`CacheControl` values or
    raw header strings.  ``age`` is the response's current age in seconds.
    """
    if not isinstance(request, CacheControl):
        request = parse_cache_control(request)
    if not isinstance(response, CacheControl):
        response = parse_cache_control(response)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return decision("bypass", "no-store forbids caching")
    if shared and response.private:
        return decision("bypass", "private response in a shared cache")
    if response.no_cache:
        return decision("revalidate", "response no-cache requires validation")
    if request.no_cache:
        return decision("revalidate", "request no-cache requires validation")

    if age < lifetime and response.immutable:
        return decision("store_fresh", "immutable response is fresh")
    if request.max_age is not None and age > request.max_age:
        return decision("revalidate", "age exceeds request max-age")
    if age < lifetime:
        return decision("store_fresh", "response is fresh")

    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return decision("revalidate", "stale response must be revalidated")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return decision("serve_stale", "within stale-while-revalidate window")
    return decision("revalidate", "response is stale")
