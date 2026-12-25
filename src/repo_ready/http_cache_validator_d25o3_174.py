"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Implements the parts of RFC 9111 needed to evaluate a stored response:

* :func:`parse_cache_control` turns a request or response ``Cache-Control``
  field value into a :class:`CacheControl`.  Directive names are matched
  case-insensitively, quoted arguments are unquoted and unknown directives are
  ignored.  Delta-seconds arguments (``max-age``, ``s-maxage``,
  ``stale-while-revalidate``) that are missing, negative or non-integer are
  never raised as errors; the directive name is recorded in
  :attr:`CacheControl.invalid` instead.
* :func:`freshness_lifetime` and :func:`current_age` follow RFC 9111
  sections 4.2.1 and 4.2.3.  An invalid ``max-age``/``s-maxage`` makes the
  response stale, as section 4.2.1 encourages.
* :func:`decide` maps those values to a :class:`CacheAction`;
  :func:`evaluate` does the whole computation from raw header fields.

All times are POSIX timestamps in seconds, so results are deterministic.
Qualified ``private="..."`` and ``no-cache="..."`` forms are treated like
their unqualified, more restrictive forms.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from enum import Enum

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "evaluate",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_DELTA_SECONDS_CAP = 2**31
_DELTA_SECONDS_RE = re.compile(r"\d+")
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*"?)+')
_QUOTED_PAIR_RE = re.compile(r"\\(.)")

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
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


class CacheAction(str, Enum):
    """What a cache should do with a stored (or storable) response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`evaluate`."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), _DELTA_SECONDS_CAP)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _QUOTED_PAIR_RE.sub(r"\1", value[1:-1])
    return value


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(value or ""):
        name, has_argument, argument = match.group().partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            # RFC 9111 section 4.2.1: the first occurrence of a directive wins.
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(_unquote(argument.strip()) if has_argument else None)
            if seconds is None:
                invalid.add(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))  # type: ignore[arg-type]


def parse_age(value: str | None) -> int:
    """Return the ``Age`` header value, or 0 when absent or invalid (RFC 9111 5.1)."""
    if value is None:
        return 0
    seconds = _parse_delta_seconds(value.split(",", 1)[0].strip())
    return 0 if seconds is None else seconds


def freshness_lifetime(
    cc: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches; ``Expires`` is only
    used when neither applies and ``date`` is known.  Responses with invalid
    freshness directives, or no explicit freshness at all, get 0.
    """
    if shared:
        if "s-maxage" in cc.invalid:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.invalid:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response_cc: CacheControl,
    *,
    shared: bool,
    freshness_lifetime: int,
    current_age: int,
    request_cc: CacheControl | None = None,
) -> CacheAction:
    """Choose the cache action for a response, most restrictive rule first."""
    request_cc = request_cc or CacheControl()
    if response_cc.no_store or request_cc.no_store:
        return CacheAction.BYPASS
    if shared and response_cc.private:
        return CacheAction.BYPASS
    if response_cc.no_cache:
        return CacheAction.REVALIDATE

    if current_age < freshness_lifetime:
        # RFC 8246: a fresh immutable response is not revalidated on reload.
        if response_cc.immutable:
            return CacheAction.STORE_FRESH
        if request_cc.no_cache:
            return CacheAction.REVALIDATE
        if request_cc.max_age is not None and current_age > request_cc.max_age:
            return CacheAction.REVALIDATE
        return CacheAction.STORE_FRESH

    # s-maxage implies proxy-revalidate (RFC 9111 section 5.2.2.10).
    shared_must_revalidate = shared and (
        response_cc.proxy_revalidate or response_cc.s_maxage is not None
    )
    if response_cc.must_revalidate or shared_must_revalidate or request_cc.no_cache:
        return CacheAction.REVALIDATE
    swr = response_cc.stale_while_revalidate
    if swr is not None and current_age - freshness_lifetime <= swr:
        return CacheAction.SERVE_STALE
    return CacheAction.REVALIDATE


def _parse_http_date(value: str) -> float | None:
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    # HTTP-dates are always UTC; "-0000" zones parse as naive datetimes.
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).timestamp()


def evaluate(
    response_headers: Mapping[str, str],
    *,
    request_time: float,
    response_time: float,
    now: float,
    shared: bool,
    request_cache_control: str | None = None,
) -> CacheDecision:
    """Evaluate a stored response from its raw header fields.

    ``response_headers`` is matched case-insensitively for ``Cache-Control``,
    ``Date``, ``Expires`` and ``Age``.  A missing or invalid ``Date`` is
    replaced by ``response_time``; an invalid ``Expires`` means "already
    expired" (RFC 9111 section 5.3).
    """
    headers = {name.lower(): value for name, value in response_headers.items()}
    response_cc = parse_cache_control(headers.get("cache-control"))
    date = _parse_http_date(headers.get("date", ""))
    if date is None:
        date = float(response_time)
    expires = None
    if "expires" in headers:
        expires = _parse_http_date(headers["expires"])
        if expires is None:
            expires = date
    lifetime = freshness_lifetime(response_cc, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=parse_age(headers.get("age")),
    )
    action = decide(
        response_cc,
        shared=shared,
        freshness_lifetime=lifetime,
        current_age=age,
        request_cc=parse_cache_control(request_cache_control),
    )
    return CacheDecision(action=action, freshness_lifetime=lifetime, current_age=age)
