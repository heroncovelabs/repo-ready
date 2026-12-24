"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively;
unknown directives are ignored. Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers,
optionally quoted; anything else is recorded in ``CacheControl.errors``
instead of raising. Values above 2**31 are capped as RFC 9111 section 1.2.2
requires, and the first occurrence of a repeated directive wins.

``decide`` combines a parsed response (and optionally request) with the
response's current age and picks one deterministic action:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache``, a malformed freshness directive, a request
  ``max-age`` the age exceeds, or a stale response with no usable
  ``stale-while-revalidate`` window;
- ``store_fresh``: the response is still fresh;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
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
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are treated as 2**31.
_MAX_DELTA_SECONDS = 2**31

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
}

# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE = re.compile(
    r'\s*([^\s,=]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)'
)
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives relevant to freshness decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = ()

    def is_malformed(self, directive: str) -> bool:
        """Return True if ``directive`` appeared with an invalid argument."""
        prefix = f"{directive}:"
        return any(error.startswith(prefix) for error in self.errors)


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action and the numbers it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _parse_delta_seconds(raw: str | None) -> int | None:
    if raw is None:
        return None
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not _DIGITS.fullmatch(raw):
        return None
    return min(int(raw), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    values: dict[str, object] = {}
    errors: list[str] = []
    text = header or ""
    position = 0
    while position < len(text):
        match = _DIRECTIVE.match(text, position)
        if match is None or match.end() == position:
            # Skip an unparseable fragment up to the next comma.
            comma = text.find(",", position)
            position = len(text) if comma < 0 else comma + 1
            continue
        position = match.end()
        name, raw = match.group(1).lower(), match.group(2)
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            seconds = _parse_delta_seconds(raw)
            if seconds is None:
                errors.append(f"{name}: invalid delta-seconds {raw!r}")
            elif field not in values:
                values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, errors=tuple(errors))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``expires - date`` (epoch seconds). A malformed directive that would
    otherwise apply makes the response stale (lifetime 0).
    """
    if shared and response.is_malformed("s-maxage"):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.is_malformed("max-age"):
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: float = 0,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3)."""
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = max(0.0, response_time - date_value)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    response: CacheControl,
    age: float,
    *,
    shared: bool,
    request: CacheControl | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose a cache action for a response of the given current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.is_malformed("max-age"):
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
