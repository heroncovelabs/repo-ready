"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser accepts request and response ``Cache-Control`` field values,
matching directive names case-insensitively. Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) with a negative,
non-integer or missing value are recorded in ``CacheControl.invalid``
instead of raising. Following RFC 9111 section 4.2.1, a response with an
invalid freshness directive is treated as stale.
"""

from __future__ import annotations

import dataclasses
import enum
import re

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

# RFC 9111 section 1.2.2: delta-seconds larger than this are capped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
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
_FRESHNESS_DIRECTIVES = frozenset({"max-age", "s-maxage"})


class CacheAction(str, enum.Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclasses.dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()

    @property
    def has_invalid_freshness(self) -> bool:
        return any(name in _FRESHNESS_DIRECTIVES for name in self.invalid)


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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
    """Parse a ``Cache-Control`` field value; unknown directives are ignored.

    When a delta-seconds directive repeats, the first occurrence is used.
    """
    if not header:
        return CacheControl()
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                fields.setdefault(_DELTA_DIRECTIVES[name], seconds)
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as no-cache="Set-Cookie" are treated as
            # applying to the whole response, which is the conservative choice.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. Responses without explicit freshness, or with an invalid
    freshness directive, get a lifetime of zero.
    """
    if response.has_invalid_freshness:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date_value: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch. A missing ``Date`` is taken to be the
    response time, and a missing or malformed ``Age`` header counts as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age.

    Precedence: ``no-store`` (request or response) and ``private`` in a
    shared cache bypass the cache; a fresh ``immutable`` response is reused
    even if the request asks for ``no-cache``; otherwise any ``no-cache``
    forces revalidation. A fresh response is reused, and a stale one within
    its ``stale-while-revalidate`` window is served stale.
    """
    if age < 0:
        raise ValueError("age must be non-negative")
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return result(CacheAction.REVALIDATE, "invalid request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    if response.has_invalid_freshness:
        return result(CacheAction.REVALIDATE, "invalid response freshness")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
