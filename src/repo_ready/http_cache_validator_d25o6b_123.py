"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
both token and quoted-string arguments are accepted (RFC 9111 §5.2).
Delta-seconds arguments that are missing, negative or not integers are never
raised as errors: the directive is left unset and its name is recorded in
``CacheControl.invalid``.

``current_age`` implements the age calculation of RFC 9111 §4.2.3 and
``decide_cache_action`` folds everything into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache; nothing may be stored or reused;
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but may be served while it is
  revalidated in the background (``stale-while-revalidate``, RFC 5861);
- ``store_fresh``: the response is fresh and may be reused as is.

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated like
their unqualified forms, which is the conservative reading. Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: larger delta-seconds values are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
_DIGITS = re.compile(r"[0-9]+")
# Comma-separated list members; commas inside quoted strings do not split.
_MEMBER = re.compile(r'(?:"(?:[^"\\]|\\.)*"?|[^,"])+')


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or invalid."""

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
    """The action a cache should take, with the inputs that produced it."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | int | None) -> int | None:
    """Return a non-negative delta-seconds value, or ``None`` if malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control field value without ever raising on bad input."""
    if not isinstance(header, str):
        return CacheControl()
    seen: set[str] = set()
    fields: dict[str, int | bool] = {}
    invalid: list[str] = []
    for member in _MEMBER.findall(header):
        name, has_value, value = member.partition("=")
        name = name.strip().lower()
        if not name:
            if member.strip():
                invalid.append(member.strip())
            continue
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_lifetime: float | None = None,
) -> float:
    """Freshness lifetime in seconds per RFC 9111 §4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``; ``expires_lifetime``
    (Expires minus Date, computed by the caller) is the fallback. A malformed
    applicable directive makes the response stale (lifetime 0).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires_lifetime is not None and expires_lifetime > 0:
        return expires_lifetime
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | int | None = None,
    date_value: float | None = None,
) -> float:
    """Current age in seconds per RFC 9111 §4.2.3.

    An invalid ``Age`` value is ignored (RFC 9111 §5.1); a missing ``Date``
    contributes no apparent age.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool = False,
    age: float = 0,
    expires_lifetime: float | None = None,
) -> CacheDecision:
    """Decide how a cache handles a stored response of the given ``age``."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(
        response, shared=shared, expires_lifetime=expires_lifetime
    )
    age = max(0.0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    fresh = lifetime > age
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache and not (fresh and response.immutable):
        return decision(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "response is older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    may_serve_stale = not (
        response.must_revalidate
        or (shared and (response.proxy_revalidate or response.s_maxage is not None))
    )
    swr = response.stale_while_revalidate
    if may_serve_stale and swr is not None and age < lifetime + swr:
        return decision(SERVE_STALE, "stale response within stale-while-revalidate")
    return decision(REVALIDATE, "response is stale")
