"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

The module follows RFC 9111 (HTTP Caching) plus the ``stale-while-revalidate``
(RFC 5861) and ``immutable`` (RFC 8246) extensions:

* :func:`parse_cache_control` turns request or response header values into a
  :class:`CacheControl`.  Directive names are case-insensitive, quoted values
  are accepted, the first occurrence of a repeated directive wins, and
  delta-seconds values that are not non-negative integers are recorded in
  :attr:`CacheControl.invalid` instead of raising.
* :func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
  and 4.2.3.
* :func:`decide_cache_action` combines both into one :class:`CacheAction`
  for either a shared or a private cache.

A malformed lifetime directive makes the response stale (section 4.2.1), and a
malformed ``stale-while-revalidate`` never permits serving stale content.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

# RFC 9111 section 1.2.2: values too large to represent are replaced by 2**31.
MAX_DELTA_SECONDS = 2**31

_DIRECTIVE_RE = re.compile(
    r"""\s*(?P<name>[^\s=,]+)\s*
        (?:=\s*(?P<value>"(?:[^"\\]|\\.)*"|[^,]*?))?
        \s*(?:,|$)""",
    re.VERBOSE,
)
_DELTA_SECONDS_RE = re.compile(r"\d+")
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
}


class CacheAction(StrEnum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives from one request or response ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    invalid: tuple[str, ...] = ()
    """Names of delta-seconds directives whose value was malformed."""


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _unquote(value: str | None) -> str | None:
    if value is not None and len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values.

    Unknown directives are ignored.  Qualified ``no-cache="field"`` and
    ``private="field"`` forms are treated as their unqualified, stricter form.
    """
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)

    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(text):
        name = match["name"].lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(_unquote(match["value"]))
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``expires`` and ``date`` are the parsed ``Expires`` and ``Date`` header
    values as POSIX timestamps; they are used only when no lifetime directive
    is present.  A malformed applicable directive yields ``0`` (stale).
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


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored (section 5.1); a missing ``Date`` is
    treated as the response time.
    """
    age_value = 0
    if age_header is not None:
        age_value = _parse_delta_seconds(str(age_header).split(",")[0].strip()) or 0
    date_value = response_time if date is None else date

    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_cache_action(
    response: CacheControl,
    age: int,
    *,
    request: CacheControl | None = None,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache may use a stored ``response`` whose age is ``age``.

    ``no-store`` on either side takes precedence over every other directive.
    A fresh ``immutable`` response is reused even when the request asks for
    revalidation (RFC 8246 section 2).
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return decision(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return decision(CacheAction.REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return decision(CacheAction.STORE_FRESH, "fresh and immutable")
    if request.no_cache:
        return decision(CacheAction.REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return decision(CacheAction.REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return decision(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return decision(CacheAction.STORE_FRESH, "fresh")

    # s-maxage implies proxy-revalidate for shared caches (section 5.2.2.10).
    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return decision(CacheAction.REVALIDATE, "stale and must revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decision(CacheAction.REVALIDATE, "stale")
