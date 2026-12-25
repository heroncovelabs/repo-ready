"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted values are honoured, unknown directives are ignored
and the first occurrence of a repeated directive wins (RFC 9111 §4.2.1).
Malformed delta-seconds values (negative, fractional, non-numeric or missing)
never raise; the directive is left unset and its name is recorded in
``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 §4.2.1 and
§4.2.3, and ``decide`` combines them into one of four deterministic actions:

* ``bypass`` -- the response must not be stored or served from this cache;
* ``store_fresh`` -- the stored response is fresh and may be served as is;
* ``serve_stale`` -- the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861);
* ``revalidate`` -- the cache must validate with the origin before serving.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: delta-seconds too large to represent are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"^[0-9]+$")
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


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``invalid`` lists rejected ones."""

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
    """Outcome of :func:`decide` with the inputs that justified it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_SECONDS_RE.match(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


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
    """Parse a Cache-Control field value without ever raising."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                invalid.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (e.g. private="Set-Cookie") are
            # treated conservatively as the unqualified directive.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **values)  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 §4.2.1).

    Responses without explicit freshness, or with an invalid ``max-age`` /
    applicable ``s-maxage``, are treated as already stale (lifetime 0).
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_header: str | None,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111 §4.2.3).

    Times are seconds since the epoch.  An invalid ``Age`` field is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given ``age``."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    request_wants_validation = request.no_cache or (
        request.max_age is not None and age > request.max_age
    )
    if request_wants_validation:
        if fresh and response.immutable:
            return result(STORE_FRESH, "immutable response is fresh")
        return result(REVALIDATE, "request requires validation")
    if fresh:
        return result(STORE_FRESH, "fresh")

    stale_forbidden = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    swr = response.stale_while_revalidate
    if swr is not None and not stale_forbidden and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
