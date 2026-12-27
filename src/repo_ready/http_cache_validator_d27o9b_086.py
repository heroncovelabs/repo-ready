"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins and
unknown directives are ignored. A delta-seconds directive (``max-age``,
``s-maxage``, ``stale-while-revalidate``) whose value is missing, negative or
not an integer is never raised as an error: it is recorded in
:attr:`CacheControl.invalid` and treated as absent.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: the response must not be stored or reused (``no-store`` on either
  side, ``private`` in a shared cache, or an authorized request that the
  response does not explicitly allow a shared cache to store);
- ``revalidate``: the stored response must be validated with the origin first;
- ``store_fresh``: the stored response is fresh and can be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it can be served while revalidating in
  the background.

Freshness only comes from ``max-age``/``s-maxage``; ``Expires`` and heuristic
freshness are out of scope, so a response without either is always stale. A
malformed ``max-age``/``s-maxage`` makes the response stale, as RFC 9111
section 4.2.1 encourages. Only the Python standard library is used.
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
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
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

# One directive: anything up to the next comma that is not inside a quoted string.
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:\\.|[^"\\])*")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means the directive is absent."""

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
    """The action for a stored response together with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or ``""`` means no directives."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for raw in _DIRECTIVE_RE.findall(header or ""):
        name, sep, value = raw.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value.strip() if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms (no-cache="Set-Cookie") are honoured for
            # the whole response, which is the conservative reading.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header; return ``None`` when it is absent or malformed."""
    if header is None:
        return None
    return _parse_delta_seconds(header.strip())


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds a response stays fresh (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``. A malformed governing directive yields ``0``.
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
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch: when the request was sent, when the
    response arrived, the present, and the response ``Date`` header (if any).
    ``age_value`` is the parsed ``Age`` header (``None`` counts as ``0``).
    """
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    if age_value is not None and age_value < 0:
        raise ValueError("age_value must be non-negative")
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` that is ``age`` seconds old.

    ``request`` holds the request's directives and ``authorized`` says whether
    the request carried an ``Authorization`` header.
    """
    if age < 0:
        raise ValueError("age must be non-negative")
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return verdict(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return verdict(BYPASS, "private response in a shared cache")
    if shared and authorized and not (response.public or response.s_maxage is not None):
        return verdict(BYPASS, "authorized response not marked public for a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return verdict(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "response older than request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
