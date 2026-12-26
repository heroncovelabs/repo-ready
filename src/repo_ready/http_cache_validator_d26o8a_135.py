"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments are unquoted, and the first occurrence of
a repeated directive wins.  Malformed delta-seconds arguments (missing,
negative, fractional or otherwise non-integer) never raise: the directive is
dropped and its name is recorded in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: the response must be validated with the origin first;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating.

Responses with invalid freshness information are treated as stale, as RFC
9111 section 4.2.1 encourages.  No heuristic freshness is applied.  Qualified
``private="..."`` and ``no-cache="..."`` forms are handled like their
unqualified forms, which is the conservative reading the RFC allows.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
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

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2**31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to caching decisions."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if invalid.

    Only a non-empty run of ASCII digits is accepted (optionally quoted);
    values beyond ``2**31`` are capped to ``2**31``.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a header value on commas that are not inside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    Several header lines may be passed as an iterable; they are combined as
    if joined with commas.  Unknown directives are ignored.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    else:
        lines = list(header)

    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, raw_value = directive.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _DELTA_DIRECTIVES:
                seconds = parse_delta_seconds(raw_value if has_value else None)
                if seconds is None:
                    malformed.append(name)
                else:
                    deltas[name] = seconds
            elif name in _FLAG_DIRECTIVES:
                flags.add(name)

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
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both take precedence
    over ``Expires`` minus ``Date`` (given as epoch seconds).  A malformed
    directive that would have applied yields a lifetime of zero.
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
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    ``age`` is the parsed ``Age`` header value; ``date`` is the ``Date``
    header as epoch seconds.  Clock skew never produces a negative age.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    age: float,
    lifetime: int,
) -> CacheDecision:
    """Choose a cache action for a stored response.

    ``age`` is the response's current age and ``lifetime`` its freshness
    lifetime, typically from :func:`current_age` and
    :func:`freshness_lifetime`.  Directives are honoured most restrictive
    first: ``no-store``, then ``private`` (shared caches), then ``no-cache``.
    """
    if isinstance(age, bool) or not math.isfinite(age) or age < 0:
        raise ValueError("age must be a finite non-negative number")
    if isinstance(lifetime, bool) or lifetime < 0:
        raise ValueError("lifetime must be a non-negative integer")
    request = request or CacheControl()

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    pinned = fresh and response.immutable
    if request.no_cache and not pinned:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age and not pinned:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if window is not None and not must_revalidate and age < lifetime + window:
        return result(SERVE_STALE, "stale response within stale-while-revalidate")
    return result(REVALIDATE, "response is stale")
