"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted values are unquoted (commas inside quotes do not
split directives), and the first occurrence of a repeated directive wins.
Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) with a missing, negative or non-integer value are
never raised as errors: the directive is treated as absent and its name is
recorded in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``compute_current_age`` follow RFC 9111 sections
4.2.1 and 4.2.3, and ``decide`` folds everything into one deterministic
action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: the response says ``no-cache``, the request demands
  validation, or the response is stale beyond any stale-while-revalidate
  window;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861);
- ``store_fresh``: the stored response is fresh and may be served as is.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: values too large to represent become 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES: tuple[str, ...] = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES: tuple[str, ...] = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen for a stored response, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` if it is malformed.

    Surrounding double quotes are tolerated; values beyond
    :data:`MAX_DELTA_SECONDS` are capped to it.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored. Qualified ``private="..."`` and
    ``no-cache="..."`` forms are treated as their unqualified, more
    restrictive forms.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string, got {type(header).__name__}")

    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for part in _split_directives(header):
        name, has_value, value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in malformed:
                continue
            seconds = parse_delta_seconds(value if has_value else None)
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
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``. A malformed applicable directive makes the response
    stale (lifetime 0), as does the absence of explicit freshness information.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    *,
    age_header: str | None,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age of a stored response in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch. A missing or malformed ``Age`` header
    counts as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0.0, corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    current_age: float,
    shared: bool,
) -> CacheDecision:
    """Choose how a cache should handle a stored ``response`` for ``request``.

    Rules are applied in a fixed order, so equal inputs always yield the same
    decision. While fresh, an ``immutable`` response is served without
    honouring request-driven revalidation (RFC 8246).
    """
    if current_age < 0:
        raise ValueError("current_age must be non-negative")
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return verdict(BYPASS, "no-store directive forbids using the cache")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be used by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires validation")

    request_demands_validation = request.no_cache or (
        request.max_age is not None and current_age > request.max_age
    )
    if current_age < lifetime:
        if request_demands_validation and not response.immutable:
            return verdict(REVALIDATE, "request requires validation of a fresh response")
        return verdict(STORE_FRESH, "response is fresh")
    if request_demands_validation:
        return verdict(REVALIDATE, "request requires validation of a stale response")
    window = response.stale_while_revalidate
    if window is not None and current_age < lifetime + window:
        return verdict(SERVE_STALE, "stale response within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
