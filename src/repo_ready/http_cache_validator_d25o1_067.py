"""HTTP ``Cache-Control`` parsing and freshness decisions (RFC 9111).

``parse_cache_control`` reads request or response field values,
``freshness_lifetime`` and ``current_age`` implement RFC 9111 section 4.2, and
``decide`` returns one of four actions:

- ``bypass``: the response must not be stored or reused by this cache;
- ``store_fresh``: the response is fresh and may be stored and reused;
- ``serve_stale``: the response is stale but inside ``stale-while-revalidate``
  (RFC 5861), so it may be served while it is revalidated;
- ``revalidate``: the origin must be consulted before the response is reused.

Malformed delta-seconds never raise: the directive is dropped and its name is
recorded in :attr:`CacheControl.invalid`.  A response whose applicable
``max-age`` or ``s-maxage`` is malformed is treated as stale.  No clock is read;
all times are supplied by the caller.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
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
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds are capped at this value.
MAX_DELTA_SECONDS = 2**31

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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
# List members: commas inside a quoted string do not separate; a lone quote is literal.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS = re.compile(r"[0-9]+")

Header = str | Iterable[str] | None


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` field.

    Delta-seconds are ``None`` when absent or malformed; ``invalid`` holds the
    sorted names of the malformed ones.  The qualified forms of ``no-cache`` and
    ``private`` are conservatively treated as unqualified.
    """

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
    """An action from :data:`ACTIONS`, why it was chosen, and the numbers used."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _delta_seconds(text: str) -> int | None:
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Length check first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_cache_control(header: Header) -> CacheControl:
    """Parse a request or response ``Cache-Control`` value.

    ``header`` is one field value, an iterable of field lines, or ``None``.
    Names are case-insensitive, unknown directives are ignored, and the first
    occurrence of a repeated directive wins.

    Raises:
        TypeError: if ``header`` or one of its lines is not a string.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")

    values: dict[str, int | bool | None] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("header lines must be strings")
        for member in _MEMBER.findall(line):
            name, _, raw = member.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _FLAG_DIRECTIVES:
                values[_FLAG_DIRECTIVES[name]] = True
            elif name in _DELTA_DIRECTIVES:
                seconds = _delta_seconds(_unquote(raw.strip()))
                values[_DELTA_DIRECTIVES[name]] = seconds
                if seconds is None:
                    invalid.add(name)
    return CacheControl(**values, invalid=tuple(sorted(invalid)))


def parse_age(value: str | int | None) -> int | None:
    """Parse an ``Age`` field value, returning ``None`` if absent or malformed.

    Only the first member of a comma-separated value is used (RFC 9111 5.1).

    Raises:
        TypeError: if ``value`` is not a string, integer or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError("age must be a string, an integer or None")
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    return _delta_seconds(value.split(",", 1)[0].strip())


def _check_time(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_header: str | int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds on one common scale.  ``request_time`` and ``date_value``
    default to ``response_time``.  A malformed ``age_header`` counts as zero,
    and negative intervals caused by clock skew are clamped to zero.

    Raises:
        TypeError: if a time is not a number or ``age_header`` has a bad type.
        ValueError: if a time is not finite.
    """
    now = _check_time(now, "now")
    response_time = _check_time(response_time, "response_time")
    if request_time is None:
        request_time = response_time
    if date_value is None:
        date_value = response_time
    request_time = _check_time(request_time, "request_time")
    date_value = _check_time(date_value, "date_value")

    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (parse_age(age_header) or 0) + response_delay
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age_value) + resident_time


def _http_date(value: str) -> datetime | None:
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _as_cache_control(value: CacheControl | Header) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | Header,
    *,
    shared: bool = False,
    expires: str | None = None,
    date: str | None = None,
) -> int:
    """Return the explicit freshness lifetime in seconds (RFC 9111 4.2.1).

    Precedence is ``s-maxage`` (shared caches only), then ``max-age``, then
    ``expires`` minus ``date``.  No heuristic freshness is applied, so the
    result is ``0`` without usable information.
    """
    control = _as_cache_control(response)
    if shared:
        if "s-maxage" in control.invalid:
            return 0
        if control.s_maxage is not None:
            return control.s_maxage
    if "max-age" in control.invalid:
        return 0
    if control.max_age is not None:
        return control.max_age
    if expires is None or date is None:
        return 0
    expires_at, date_at = _http_date(expires), _http_date(date)
    if expires_at is None or date_at is None:
        return 0
    seconds = int((expires_at - date_at).total_seconds())
    return min(max(seconds, 0), MAX_DELTA_SECONDS)


def decide(
    response: CacheControl | Header,
    request: CacheControl | Header = None,
    *,
    age: float = 0,
    shared: bool = False,
    expires: str | None = None,
    date: str | None = None,
) -> CacheDecision:
    """Choose the cache action for a response of the given current ``age``.

    Rules apply in order: ``no-store`` (either side); ``private`` in a shared
    cache; ``no-cache`` (either side); request ``max-age`` exceeded; freshness;
    then staleness.  A stale response is served only within
    ``stale-while-revalidate`` and only if neither the request's ``max-age`` nor
    ``must-revalidate`` (or, for shared caches, ``proxy-revalidate`` or
    ``s-maxage``) forbids it.  ``immutable`` overrides none of these rules.

    Raises:
        TypeError: if ``age`` is not a number or a header has a bad type.
        ValueError: if ``age`` is negative or not finite.
    """
    age = _check_time(age, "age")
    if age < 0:
        raise ValueError("age must be non-negative")
    res = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(res, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if res.no_store or req.no_store:
        return result(BYPASS, "no-store")
    if shared and res.private:
        return result(BYPASS, "private response in shared cache")
    if res.no_cache or req.no_cache:
        return result(REVALIDATE, "no-cache")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")
    if req.max_age is not None:
        return result(REVALIDATE, "request max-age does not accept stale")
    forbids_stale = res.must_revalidate or (
        shared
        and (res.proxy_revalidate or res.s_maxage is not None or "s-maxage" in res.invalid)
    )
    if forbids_stale:
        return result(REVALIDATE, "stale response must be revalidated")
    window = res.stale_while_revalidate
    if window is not None and age - lifetime < window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
