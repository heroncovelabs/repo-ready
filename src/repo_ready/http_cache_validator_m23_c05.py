"""Parse RFC 9111 Cache-Control headers and decide how a cache should act.

Pure standard library. No clock is read: every timestamp and age is supplied by
the caller as whole seconds.

- ``parse_cache_control`` reads request or response directives, matching names
  case-insensitively. Unknown directives are ignored.
- ``compute_freshness_lifetime`` and ``compute_current_age`` implement
  RFC 9111 sections 4.2.1 and 4.2.3 (``Expires`` and heuristics are not used,
  so a response without a usable lifetime directive has a lifetime of 0).
- ``decide_cache_action`` returns one of ``store_fresh``, ``revalidate``,
  ``serve_stale`` or ``bypass``.

A negative or non-integer delta-seconds value never raises: the directive is
left unset and its text is listed in ``CacheDirectives.malformed``. When a
delta-seconds directive is repeated, the first occurrence wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheDecision",
    "CacheDirectives",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_age_value",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds are treated as 2**31.
_MAX_DELTA = 2**31

# One list member; commas inside a terminated quoted-string do not split it.
_MEMBER_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS_RE = re.compile(r"[0-9]+")
_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"')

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


@dataclass(frozen=True)
class CacheDirectives:
    """Recognised Cache-Control directives.

    The qualified forms ``no-cache="..."`` and ``private="..."`` set the flag
    for the whole response, which is the conservative reading.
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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action and the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_age_value(value: object) -> int | None:
    """Return delta-seconds from an int or digit string, else ``None``.

    Negative, fractional, signed, empty and non-numeric values give ``None``.
    Values above 2**31 are capped at 2**31.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, _MAX_DELTA) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip(" \t")
    if _DIGITS_RE.fullmatch(text) is None:
        return None
    # Length check first: int() refuses extremely long digit strings.
    digits = text.lstrip("0") or "0"
    if len(digits) > len(str(_MAX_DELTA)):
        return _MAX_DELTA
    return min(int(digits), _MAX_DELTA)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheDirectives:
    """Parse a Cache-Control value, or several header lines, into directives.

    Raises ``TypeError`` if ``header`` or one of its lines is not a string.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable) and not isinstance(header, bytes):
        lines = list(header)
    else:
        raise TypeError("header must be a str, an iterable of str or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("every header line must be a str")

    values: dict[str, int | None] = {}
    flags: dict[str, bool] = {}
    malformed: list[str] = []
    for line in lines:
        for member in _MEMBER_RE.findall(line):
            member = member.strip(" \t")
            if not member:
                continue
            raw_name, _, raw_value = member.partition("=")
            name = raw_name.strip(" \t").lower()
            if name in _FLAG_DIRECTIVES:
                flags[_FLAG_DIRECTIVES[name]] = True
            elif name in _DELTA_DIRECTIVES:
                text = raw_value.strip(" \t")
                quoted = _QUOTED_RE.fullmatch(text)
                if quoted is not None:
                    text = quoted.group(1)
                seconds = parse_age_value(text)
                if seconds is None:
                    malformed.append(member)
                values.setdefault(_DELTA_DIRECTIVES[name], seconds)

    return CacheDirectives(**values, **flags, malformed=tuple(malformed))


def compute_freshness_lifetime(
    response: CacheDirectives, *, shared: bool
) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def _require_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def compute_current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: object = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``date_value`` is the ``Date`` header as epoch seconds; when absent it is
    taken to be ``response_time``. ``age_value`` is the raw ``Age`` header;
    a missing or malformed one counts as 0.

    Raises ``TypeError`` for a non-int time and ``ValueError`` for a negative
    time or unless ``request_time <= response_time <= now``.
    """
    _require_seconds("request_time", request_time)
    _require_seconds("response_time", response_time)
    _require_seconds("now", now)
    if date_value is None:
        date_value = response_time
    else:
        _require_seconds("date_value", date_value)
    if not request_time <= response_time <= now:
        raise ValueError("require request_time <= response_time <= now")

    apparent_age = max(0, response_time - date_value)
    age_header = parse_age_value(age_value) or 0
    corrected_age_value = age_header + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide_cache_action(
    response_header: str | Iterable[str] | None,
    request_header: str | Iterable[str] | None = None,
    *,
    current_age: int,
    shared: bool,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    Precedence, highest first:

    1. ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache.
    2. ``revalidate``: ``no-cache`` on either side, or an age above the request
       ``max-age`` (a fresh ``immutable`` response ignores ``max-age=0``).
    3. ``store_fresh``: age is below the freshness lifetime.
    4. ``serve_stale``: staleness is below ``stale-while-revalidate``. Not
       allowed with a request ``max-age``, with ``must-revalidate``, or in a
       shared cache with ``proxy-revalidate`` or ``s-maxage``.
    5. ``revalidate``: everything else.

    Raises ``TypeError`` or ``ValueError`` for a bad ``current_age`` and
    ``TypeError`` for a header that is not text.
    """
    _require_seconds("current_age", current_age)
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = compute_freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return decision(REVALIDATE, "no-cache")

    fresh = current_age < lifetime
    if request.max_age is not None and current_age > request.max_age:
        if not (fresh and response.immutable and request.max_age == 0):
            return decision(REVALIDATE, "request max-age exceeded")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    stale_forbidden = (
        request.max_age is not None
        or response.must_revalidate
        or (
            shared
            and (response.proxy_revalidate or response.s_maxage is not None)
        )
    )
    window = response.stale_while_revalidate
    if (
        not stale_forbidden
        and window is not None
        and current_age - lifetime < window
    ):
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")
