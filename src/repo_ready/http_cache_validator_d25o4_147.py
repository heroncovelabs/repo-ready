"""Parse HTTP ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header (a string, an iterable of header lines, or ``None``) into a
:class:`CacheControl`.  Directive names are matched case-insensitively,
commas inside quoted strings do not split directives, and when a directive
repeats the first occurrence wins (RFC 9111 section 4.2.1).  The age
directives ``max-age``, ``s-maxage`` and ``stale-while-revalidate`` take
delta-seconds: a non-negative decimal integer, optionally quoted.  A missing,
negative or non-integer value never raises; the directive is left unset and
its name is listed in :attr:`CacheControl.invalid`.  Values above
:data:`MAX_DELTA_SECONDS` are clamped to it (RFC 9111 section 1.2.2).  The
qualified forms ``private="..."`` and ``no-cache="..."`` are treated as
their unqualified forms, which RFC 9111 permits and is the safe choice.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide_cache_action` combines them into
one of :data:`ACTIONS`, checked in this order:

``bypass``
    The request or response carries ``no-store`` (which beats every other
    directive), or a shared cache sees a ``private`` response.
``store_fresh``
    The stored response is fresh and may be served without contacting the
    origin.  A fresh ``immutable`` response is served even when the request
    asks for ``no-cache`` or a lower ``max-age``.
``revalidate``
    The response says ``no-cache``, the request says ``no-cache``, or the
    request's ``max-age`` is below the current age.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window: serve it now and revalidate in the background.

Anything else is ``revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Largest delta-seconds value kept; larger values are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# One directive: unquoted characters or whole quoted strings, up to a comma.
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:\\.|[^"\\])*"?)+')
_DIGITS_RE = re.compile(r"[0-9]+")

HeaderValue = Union[str, Iterable[str], None]


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header.

    Age directives are ``None`` when absent or malformed; ``invalid`` names
    the malformed ones in header order.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` header; unknown directives are ignored."""
    if header is None:
        lines: Iterable[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    else:
        lines = header

    seen: set[str] = set()
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for line in lines:
        for match in _DIRECTIVE_RE.finditer(line):
            name, has_value, value = match.group().partition("=")
            name = name.strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            attr = name.replace("-", "_")
            if name in _DELTA_DIRECTIVES:
                seconds = parse_delta_seconds(value if has_value else None)
                if seconds is None:
                    invalid.append(name)
                else:
                    fields[attr] = seconds
            elif name in _FLAG_DIRECTIVES:
                fields[attr] = True
    return CacheControl(invalid=tuple(invalid), **fields)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response with
    no explicit lifetime, or whose governing directive is malformed, gets a
    lifetime of 0 and is therefore stale (RFC 9111 section 4.2.1).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> int:
    """Return the response's current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch: ``date_value`` from the ``Date``
    header, ``request_time`` and ``response_time`` when the request was sent
    and the response received, and ``age_value`` from the ``Age`` header.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should answer ``request`` from a stored ``response``.

    ``age`` is the stored response's current age (see :func:`current_age`)
    and ``shared`` selects shared-cache rules (``s-maxage``, ``private``).
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return decision("bypass", "response no-store")
    if request.no_store:
        return decision("bypass", "request no-store")
    if shared and response.private:
        return decision("bypass", "private response in shared cache")

    fresh = age < lifetime
    if fresh and response.immutable and not response.no_cache:
        return decision("store_fresh", "fresh immutable response")
    if response.no_cache:
        return decision("revalidate", "response no-cache")
    if request.no_cache:
        return decision("revalidate", "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return decision("revalidate", "older than request max-age")
    if fresh:
        return decision("store_fresh", "fresh response")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return decision("serve_stale", "within stale-while-revalidate window")
    return decision("revalidate", "stale response")
