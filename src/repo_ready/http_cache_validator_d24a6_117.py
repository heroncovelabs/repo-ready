"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted arguments are accepted, and malformed
delta-seconds values (negative, non-integer or missing) are never raised as
errors: the directive is left unset and its name is recorded in
``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3.  ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response (this always wins), a
  ``private`` response in a shared cache, or an authorized request whose
  response a shared cache may not reuse (section 3.5);
- ``revalidate``: the response must be validated with the origin first;
- ``store_fresh``: the stored response is fresh and can be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating.

A malformed freshness directive on the response makes it stale (lifetime 0),
which is the conservative reading allowed by section 4.2.1.  Malformed
request directives are ignored.  Only the Python standard library is used.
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

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2**31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``invalid``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        if char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored.

    When a directive repeats, its first occurrence is used.
    """
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    invalid: list[str] = []
    for part in _split_directives(header):
        name, has_value, raw = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            if field in values or name in invalid:
                continue
            seconds = parse_delta_seconds(raw) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms such as no-cache="Set-Cookie" are
            # treated like the unqualified directive, which is conservative.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **values)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date``.  No heuristic freshness is applied, so a response
    without explicit freshness information has a lifetime of 0.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps.  ``age`` is the raw ``Age`` header value; a
    malformed value is ignored.  ``request_time`` defaults to
    ``response_time`` and ``date`` to ``response_time``.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (parse_delta_seconds(age) or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | None = None,
    expires: float | None = None,
    shared: bool = False,
    authorized: bool = False,
) -> CacheDecision:
    """Decide how a cache should answer a request from a stored response.

    ``shared`` selects shared-cache rules (``s-maxage``, ``private``);
    ``authorized`` means the request carried an ``Authorization`` header.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_now = current_age(
        now=now, response_time=response_time, request_time=request_time, date=date, age=age
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_now)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids using a cache")
    if shared and response.private:
        return result(BYPASS, "private response cannot be used by a shared cache")
    if shared and authorized and not (response.public or response.s_maxage is not None):
        return result(BYPASS, "authorized response is not explicitly shareable")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age_now < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age_now > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age_now < lifetime + window:
        return result(SERVE_STALE, "stale response within stale-while-revalidate")
    return result(REVALIDATE, "response is stale")
