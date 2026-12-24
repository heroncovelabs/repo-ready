"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` field
values into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted arguments are honoured, and the first occurrence
of a repeated directive wins (RFC 9111 section 4.2.1).  Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; malformed values never raise, they are recorded in
:attr:`CacheControl.invalid` instead.

``freshness_lifetime`` and ``current_age`` implement sections 4.2.1 and
4.2.3, and ``decide_cache_action`` folds them into one deterministic action,
checked in this order:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache`` on the response or request;
- ``store_fresh``: the response is still fresh (and satisfies the request
  ``max-age``, unless the response is ``immutable``);
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window;
- ``revalidate``: stale otherwise.

A malformed ``max-age`` or ``s-maxage`` makes the response stale, as RFC
9111 recommends for invalid freshness information.  The qualified form
``private="field"`` is treated like plain ``private``, the conservative
reading for shared caches.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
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
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Age fields are ``None`` when the directive is absent or malformed;
    ``invalid`` holds the names of directives whose values were rejected.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed.

    A single pair of surrounding double quotes is tolerated, as recipients
    are asked to accept the quoted form.  Signs, decimals and empty values
    are rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def _split_directives(field_value: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in field_value:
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


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value, or several field lines, safely."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)

    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, value = directive.partition("=")
            name = name.strip().lower()
            if name in _AGE_DIRECTIVES:
                if name in ages or name in invalid:
                    continue
                seconds = parse_delta_seconds(value) if has_value else None
                if seconds is None:
                    invalid.add(name)
                else:
                    ages[name] = seconds
            elif name in _FLAG_DIRECTIVES:
                flags.add(name)

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date`` (epoch seconds) and finally to zero.  A malformed
    directive that would have taken precedence yields zero (stale).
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
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  ``age`` is the Age header value; a malformed
    or negative value is ignored rather than raising.
    """
    if isinstance(age, str):
        age_value = parse_delta_seconds(age) or 0
    elif isinstance(age, int) and not isinstance(age, bool) and age >= 0:
        age_value = age
    else:
        age_value = 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` for ``request``."""
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store directive present")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if age < lifetime:
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return decision(REVALIDATE, "older than request max-age")
        return decision(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
