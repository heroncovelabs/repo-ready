"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

:func:`parse_cache_control` turns request or response ``Cache-Control``
field values into a :class:`CacheControl`.  Directive names are matched
case-insensitively, commas inside quoted strings do not split directives and
both the token and quoted-string forms of an argument are accepted.  When a
directive repeats, the first occurrence wins (RFC 9111 section 4.2.1).

Delta-seconds arguments (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) must be ``1*DIGIT``.  Missing, negative or
non-integer values are rejected: the directive is left unset and its name is
recorded in :attr:`CacheControl.invalid`.  Values above ``2**31`` are capped
at ``2**31`` (RFC 9111 section 1.2.2).  Unknown directives are ignored.

:func:`current_age` implements the age calculation of RFC 9111 section
4.2.3, :func:`freshness_lifetime` the lifetime selection of section 4.2.1
and :func:`decide` combines both into one of four deterministic actions:

``bypass``
    Do not use or store a cached response: ``no-store`` on the request or
    response, or a ``private`` response in a shared cache.
``revalidate``
    Validate with the origin before use: response or request ``no-cache``,
    a request ``max-age`` the current age exceeds, or a stale response
    outside its ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh and may be stored and served as is.
``serve_stale``
    The response is stale but within ``stale-while-revalidate``; serve it
    while revalidating in the background.

Qualified ``private="field"`` and ``no-cache="field"`` forms are treated like
their unqualified forms, which is the conservative reading.

Only the Python standard library is used.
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
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

DELTA_SECONDS_CAP = 2**31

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


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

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
    """Outcome of :func:`decide`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return *value* as delta-seconds, or ``None`` if it is malformed."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), DELTA_SECONDS_CAP)


def _split_directives(header: str) -> list[str]:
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


def _unquote(value: str) -> str | None:
    if not value.startswith('"'):
        return value
    if len(value) < 2 or not value.endswith('"'):
        return None
    return re.sub(r"\\(.)", r"\1", value[1:-1])


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values.

    Several field lines may be passed as an iterable; they are combined as if
    joined with commas.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    fields: dict[str, object] = {}
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            if attr in fields or name in invalid:
                continue
            value = _unquote(raw_value.strip()) if has_value else None
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps.  A missing or malformed ``Age`` value counts
    as ``0``.
    """
    age_value = parse_delta_seconds(age_header.strip() if age_header else None) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both fall back to
    ``Expires`` minus ``Date``.  A response whose applicable ``max-age`` or
    ``s-maxage`` is malformed is treated as stale (lifetime ``0``), as is a
    response without explicit freshness information.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for *response* answering *request*.

    *age* is the response's current age, e.g. from :func:`current_age`.
    Rules are applied in a fixed order, so ``no-store`` always wins.
    """
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
