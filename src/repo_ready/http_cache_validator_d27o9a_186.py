"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively and unknown extension directives are ignored. Malformed
delta-seconds values (negative, non-integer, missing or duplicated) never
raise: the directive is recorded in ``CacheControl.malformed`` and, following
RFC 9111 section 4.2.1, the response is treated as having no usable freshness
(it is stale and must be revalidated).

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache; nothing may be stored or reused;
- ``revalidate``: ``no-cache``, a request ``max-age`` exceeded, or a stale
  response outside its ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window (serve it, revalidate in background);
- ``store_fresh``: the response is fresh and may be stored and reused.

Shared caches prefer ``s-maxage`` over ``max-age`` and, because ``s-maxage``
implies ``proxy-revalidate``, never serve stale responses that carry it.
Only the Python standard library is used.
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
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2**31.
_DELTA_SECONDS_CAP = 2**31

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
    """Directives parsed from one ``Cache-Control`` header."""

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
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer delta-seconds value, or ``None`` if invalid.

    The quoted-string form (``"60"``) is accepted, as RFC 9111 section 5.2
    recommends; values above 2**31 are capped to 2**31.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _DELTA_SECONDS_CAP)


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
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
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None or name in seen:
                # Invalid or conflicting duplicates void the directive entirely.
                malformed.append(name)
                fields.pop(attr, None)
            else:
                fields[attr] = seconds
            seen.add(name)
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" are treated as the
            # unqualified directive, which is the conservative reading.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(malformed=tuple(dict.fromkeys(malformed)), **fields)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Malformed ``s-maxage`` (shared caches) or ``max-age`` directives make the
    response stale, so the lifetime is 0. No heuristic freshness is applied.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the raw ``Age`` header; an invalid value is ignored. A missing
    ``date`` falls back to ``response_time``, giving an apparent age of 0.
    """
    age_value = parse_delta_seconds(age) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: int,
    age: int,
) -> CacheDecision:
    """Choose the cache action for a response of the given lifetime and age."""

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (reason,))

    if response.no_store:
        return result(BYPASS, "response carries no-store")
    if request.no_store:
        return result(BYPASS, "request carries no-store")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response carries no-cache")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request carries no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "current age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    if shared and response.s_maxage is not None:
        return result(REVALIDATE, "s-maxage forbids serving stale from a shared cache")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")


def evaluate(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age: str | None = None,
) -> CacheDecision:
    """Parse both headers, compute lifetime and age, and decide the action."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_seconds = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )
    return decide(request, response, shared=shared, lifetime=lifetime, age=age_seconds)
