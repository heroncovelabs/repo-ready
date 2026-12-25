"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl`.  Directive names are matched case-insensitively and
quoted arguments are accepted as well as tokens (RFC 9111 section 5.2).  Age
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; malformed values are never raised as errors but are
dropped and listed in :attr:`CacheControl.invalid`.  When a directive is
repeated, the first occurrence wins.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``decide`` folds both into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache`` on the response or request, a request
  ``max-age`` the stored age exceeds, a malformed response age directive, or
  a stale response outside its ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response inside its ``stale-while-revalidate``
  window;
- ``store_fresh``: a fresh response that can be served from cache.

A fresh ``immutable`` response (RFC 8246) is served even when the request
asks for revalidation with ``no-cache`` or ``max-age``.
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
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES: dict[str, str] = {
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
    """Parsed ``Cache-Control`` directives.

    Age fields are ``None`` when the directive is absent or malformed.
    ``invalid`` names the directives whose arguments were rejected.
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
    """Outcome of :func:`decide` with the figures that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    fields: dict[str, int | bool] = {}
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        argument = value.strip() if sep else None
        if name in _AGE_DIRECTIVES:
            attr = _AGE_DIRECTIVES[name]
            if attr in fields or name in invalid:
                continue
            seconds = _parse_delta_seconds(argument)
            if seconds is None:
                invalid.append(name)
            else:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (e.g. private="Set-Cookie") are
            # treated as the unqualified directive, which is more restrictive.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def _coerce(cache_control: CacheControl | str | None) -> CacheControl:
    if isinstance(cache_control, CacheControl):
        return cache_control
    return parse_cache_control(cache_control)


def _has_malformed_lifetime(cc: CacheControl, shared: bool) -> bool:
    relevant = {"max-age", "s-maxage"} if shared else {"max-age"}
    return bool(relevant.intersection(cc.invalid))


def freshness_lifetime(
    response: CacheControl | str | None, *, shared: bool
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response with a
    malformed ``max-age`` (or ``s-maxage`` in a shared cache) is treated as
    already stale.
    """
    cc = _coerce(response)
    if _has_malformed_lifetime(cc, shared):
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    All times are seconds since the epoch; ``age_value`` is the ``Age``
    header (0 when absent).  A negative ``age_value`` is rejected.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given ``age``."""
    if age < 0:
        raise ValueError("age must be non-negative")
    response_cc = _coerce(response)
    request_cc = _coerce(request)
    lifetime = freshness_lifetime(response_cc, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response_cc.no_store or request_cc.no_store:
        return result(BYPASS, "no-store")
    if shared and response_cc.private:
        return result(BYPASS, "private response in shared cache")
    if response_cc.no_cache:
        return result(REVALIDATE, "response no-cache")
    if _has_malformed_lifetime(response_cc, shared):
        return result(REVALIDATE, "malformed response age directive")

    fresh = age < lifetime
    if fresh and response_cc.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request_cc.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request_cc.max_age is not None and age > request_cc.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    swr = response_cc.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
