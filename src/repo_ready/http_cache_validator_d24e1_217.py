"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` header -- a string, an iterable of field lines, or
``None`` -- into a :class:`CacheControl`.  Directive names are matched
case-insensitively, values may be tokens or quoted strings, and the first
occurrence of a repeated directive wins (RFC 9111 section 4.2.1).

Age-like directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
take delta-seconds: one or more ASCII digits, capped at 2147483648 (section
1.2.2).  A missing, negative, fractional or otherwise non-integer value is
never raised; the directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  A response whose freshness directive is
invalid is treated as stale, as section 4.2.1 recommends.

:func:`freshness_lifetime` implements section 4.2.1 from Cache-Control only:
a shared cache prefers ``s-maxage`` over ``max-age``; with neither the
lifetime is 0 (``Expires`` and heuristic freshness are out of scope).
:func:`current_age` implements the age calculation of section 4.2.3.

:func:`decide_cache_action` returns one of :data:`ACTIONS`, checked in this
order:

``bypass``
    ``no-store`` in the request or response, or ``private`` in a shared cache.
``revalidate``
    ``no-cache`` in the request or response, or the request's ``max-age`` is
    older than the current age (ignored for a fresh ``immutable`` response,
    RFC 8246).
``store_fresh``
    The response is fresh: its current age is below its freshness lifetime.
``serve_stale``
    The response is stale by at most its ``stale-while-revalidate`` window
    (RFC 5861) and serving stale is allowed: not ``must-revalidate``, and in a
    shared cache neither ``proxy-revalidate`` nor ``s-maxage``, which implies
    it (section 5.2.2.10).
``revalidate``
    Any other stale response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Union

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
DELTA_SECONDS_CAP = 2147483648
DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = (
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


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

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
    invalid: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` when it is not one."""
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), DELTA_SECONDS_CAP)


def _split_elements(header: str) -> List[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    elements: List[str] = []
    current: List[str] = []
    in_quotes = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            elements.append("".join(current))
            current = []
            continue
        current.append(char)
    elements.append("".join(current))
    return elements


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header."""
    if header is None:
        lines: Iterable[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    else:
        lines = header

    fields: dict = {}
    invalid: List[str] = []
    seen = set()
    for line in lines:
        for element in _split_elements(line):
            name, has_value, raw_value = element.partition("=")
            name = name.strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            if name in DELTA_DIRECTIVES:
                seconds = parse_delta_seconds(
                    _unquote(raw_value.strip()) if has_value else None
                )
                if seconds is None:
                    invalid.append(name)
                else:
                    fields[name.replace("-", "_")] = seconds
            elif name in FLAG_DIRECTIVES:
                fields[name.replace("-", "_")] = True
    return CacheControl(invalid=tuple(invalid), **fields)


def _as_cache_control(value: Union[CacheControl, HeaderValue]) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (section 4.2.1)."""
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid or response.max_age is None:
        return 0
    return response.max_age


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_header: Optional[str] = None,
) -> int:
    """Return the stored response's current age in seconds (section 4.2.3).

    Times are seconds since the epoch.  A missing or malformed ``Age`` header
    counts as 0, and a missing ``Date`` gives an apparent age of 0.
    """
    age_value = parse_delta_seconds(age_header.strip() if age_header else None) or 0
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: Union[CacheControl, HeaderValue],
    request: Union[CacheControl, HeaderValue] = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response."""
    response = _as_cache_control(response)
    request = _as_cache_control(request)
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision("bypass", "no-store forbids storing the response")
    if shared and response.private:
        return decision("bypass", "private response in a shared cache")
    if response.no_cache:
        return decision("revalidate", "response no-cache requires revalidation")
    if request.no_cache:
        return decision("revalidate", "request no-cache requires revalidation")

    fresh = age < lifetime
    if (
        request.max_age is not None
        and age > request.max_age
        and not (fresh and response.immutable)
    ):
        return decision("revalidate", "older than the request max-age")
    if fresh:
        return decision("store_fresh", "response is fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and age - lifetime <= window:
        return decision("serve_stale", "within stale-while-revalidate window")
    return decision("revalidate", "response is stale")
