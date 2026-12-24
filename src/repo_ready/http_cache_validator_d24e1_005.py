"""RFC 9111 ``Cache-Control`` parsing and cache reuse decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl` record.  Directive names are matched
case-insensitively and quoted arguments are accepted alongside tokens
(RFC 9111 section 5.2).  When a directive repeats, the first occurrence wins.

Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers.  Malformed values,
such as ``-5``, ``1.5`` or ``soon``, never raise: the directive is treated as
absent and its name is recorded in :attr:`CacheControl.malformed`.  Following
RFC 9111 section 4.2.1, a response with malformed freshness information is
considered stale.

``decide_cache_action`` combines the freshness lifetime (section 4.2.1) and
current age (section 4.2.3) of a stored response into one of four actions:

- ``bypass``: the response must not be stored or reused (``no-store`` on
  either message, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin first;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while it is
  revalidated in the background;
- ``store_fresh``: the stored response is fresh and may be served as is.

Qualified ``no-cache`` and ``private`` directives (those listing field names)
are handled as their unqualified, more restrictive forms.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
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


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to reuse decisions."""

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
    """The action chosen for a stored response, with the inputs behind it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not ``1*DIGIT``."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside quoted strings."""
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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` means no header."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, has_argument, argument = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(argument) if has_argument else None
            if seconds is None:
                malformed.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the parsed ``Date`` and ``Expires`` header
    values as epoch seconds.  Without explicit freshness information the
    lifetime is 0; no heuristic freshness is applied.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    An invalid ``Age`` header is ignored, as section 5.1 requires; for a
    list-valued one only the first member is used.
    """
    age_value = 0
    if age_header is not None:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    current_age: float,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a new request.

    ``shared`` selects shared-cache rules (``s-maxage``, ``private``).  An
    ``immutable`` response that is still fresh is served without honouring a
    request ``no-cache`` or ``max-age`` (RFC 8246).
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decision(BYPASS, "private responses must not be stored by a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation before reuse")

    fresh = current_age < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and current_age > request.max_age:
        return decision(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    # s-maxage carries proxy-revalidate semantics (RFC 9111 section 5.2.2.10).
    must_revalidate = shared and response.s_maxage is not None
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and current_age < lifetime + window:
        return decision(SERVE_STALE, "stale response is within stale-while-revalidate")
    return decision(REVALIDATE, "response is stale")
