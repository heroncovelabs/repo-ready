"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` field
values into a :class:`CacheControl`. Directive names are matched
case-insensitively, quoted arguments are accepted, and the first occurrence
of a duplicated directive wins. A delta-seconds argument that is missing,
negative or not an integer is never raised as an error: the directive is
dropped and its name recorded in ``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1
and 4.2.3. ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: ``no-cache`` on either side, the request ``max-age`` is
  exceeded, or the response is stale beyond ``stale-while-revalidate``;
- ``serve_stale``: stale, but still inside the ``stale-while-revalidate``
  window;
- ``store_fresh``: the stored response is fresh and may be served as is.

Field-qualified ``private`` and ``no-cache`` are treated like their
unqualified forms, which is the conservative reading. Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2**31.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")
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
    """Parsed Cache-Control directives; ``invalid`` lists malformed ones."""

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
    """The chosen action with the freshness figures that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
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


def _parse_delta_seconds(argument: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed."""
    if argument is None:
        return None
    argument = argument.strip()
    if len(argument) >= 2 and argument[0] == argument[-1] == '"':
        argument = argument[1:-1]
    if not _DELTA_SECONDS.fullmatch(argument):
        return None
    return min(int(argument), _MAX_DELTA_SECONDS)


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value or several field lines."""
    if value is None:
        lines: list[str] = []
    elif isinstance(value, str):
        lines = [value]
    else:
        lines = list(value)

    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for directive in _split_directives(line):
            name, sep, argument = directive.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _DELTA_DIRECTIVES:
                seconds = _parse_delta_seconds(argument if sep else None)
                if seconds is None:
                    invalid.append(name)
                else:
                    fields[_DELTA_DIRECTIVES[name]] = seconds
            elif name in _FLAG_DIRECTIVES:
                fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the response's Date and Expires header
    values as epoch seconds. Invalid freshness information means stale (0).
    """
    cc = _as_cache_control(response)
    names = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in names:
        if name in cc.invalid:
            return 0
        seconds = getattr(cc, _DELTA_DIRECTIVES[name])
        if seconds is not None:
            return seconds
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    All times are epoch seconds; ``date`` defaults to ``response_time``. A
    malformed Age header is ignored.
    """
    age_value = _parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl | str | None,
    *,
    request: CacheControl | str | None = None,
    shared: bool,
    current_age: int,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose how a cache should handle a stored response for a request."""
    response_cc = _as_cache_control(response)
    request_cc = _as_cache_control(request)
    lifetime = freshness_lifetime(
        response_cc, shared=shared, date=date, expires=expires
    )
    age = current_age
    fresh = lifetime > age

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request_cc.no_store or response_cc.no_store:
        return verdict(BYPASS, "no-store forbids storing the response")
    if shared and response_cc.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response_cc.no_cache:
        return verdict(REVALIDATE, "response no-cache requires validation")
    if request_cc.no_cache:
        return verdict(REVALIDATE, "request no-cache requires validation")
    if fresh and response_cc.immutable:
        # RFC 8246: a fresh immutable response is not revalidated on reload.
        return verdict(STORE_FRESH, "fresh immutable response")
    if request_cc.max_age is not None and age > request_cc.max_age:
        return verdict(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    swr = response_cc.stale_while_revalidate
    if swr is not None and age <= lifetime + swr:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
