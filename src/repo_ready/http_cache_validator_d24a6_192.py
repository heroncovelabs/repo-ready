"""Parse HTTP ``Cache-Control`` and decide freshness and revalidation (RFC 9111).

Pure standard library and deterministic: no clock is read, so every time is
passed in by the caller as integer seconds.

:func:`parse_cache_control` reads request or response headers.  Directive names
are case-insensitive and the first occurrence of a delta-seconds directive
wins.  A delta-seconds value that is not a non-negative integer never raises:
it is left as ``None`` and the directive name is listed in
:attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS` are capped
to it, and unknown directives are ignored.

:func:`decide_cache_action` applies these rules in order:

1. ``no-store`` (request or response) -> ``bypass``.
2. A shared cache meeting ``private``, or an authorized request whose response
   lacks ``public``, ``s-maxage`` and ``must-revalidate`` -> ``bypass``.
3. ``no-cache`` (request or response) -> ``revalidate``.
4. A response older than the request's ``max-age`` -> ``revalidate``.  A
   reload (``max-age=0``) of a fresh ``immutable`` response is exempt
   (RFC 8246).
5. Fresh (age below the freshness lifetime) -> ``store_fresh``.
6. Stale but inside the ``stale-while-revalidate`` window (RFC 5861) ->
   ``serve_stale``, unless stale reuse is forbidden by ``must-revalidate``, a
   request ``max-age``, malformed freshness information or, for shared caches,
   ``proxy-revalidate`` or ``s-maxage``.
7. Otherwise -> ``revalidate``.

``no-cache`` and ``private`` with field names are treated as unqualified, which
is the conservative reading.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
]

#: Largest delta-seconds value; greater values are capped (RFC 9111 1.2.2).
MAX_DELTA_SECONDS = 2147483648

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
# A list member: commas inside a complete quoted string do not split it, while
# an unmatched quote is an ordinary character so later directives survive.
_MEMBER = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,])+')
_DIGITS = re.compile(r"[0-9]+")


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives read from a ``Cache-Control`` header."""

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
    """The chosen action and the numbers it was based on."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


HeaderValue = str | Iterable[str] | CacheControl | None


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` when malformed."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Checking the length first avoids converting arbitrarily long numbers.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse one header value, several header lines, or ``None``.

    A :class:`CacheControl` is returned unchanged.

    Raises:
        TypeError: if ``header`` or one of its lines is of another type.
    """
    if isinstance(header, CacheControl):
        return header
    if header is None:
        return CacheControl()
    if isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")

    seconds: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: dict[str, None] = {}
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("header lines must be strings")
        for member in _MEMBER.findall(line):
            name, _, value = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_DIRECTIVES:
                flags.add(name)
            elif name in _SECONDS_DIRECTIVES:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                parsed = _delta_seconds(value)
                if parsed is None:
                    invalid[name] = None
                seconds.setdefault(name, parsed)

    return CacheControl(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        invalid=tuple(invalid),
        **{name.replace("-", "_"): True for name in flags},
    )


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def compute_freshness_lifetime(
    response: HeaderValue,
    *,
    shared: bool,
    expires: int | None = None,
    date_value: int | None = None,
) -> int:
    """Return the freshness lifetime of a response in seconds (RFC 9111 4.2.1).

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires - date_value``.  A malformed directive that would apply makes the
    lifetime 0, as does the absence of any freshness information.  No heuristic
    freshness is assigned.

    Raises:
        TypeError: if an argument has the wrong type.
    """
    control = parse_cache_control(response)
    _require_bool("shared", shared)
    for name, value in (("expires", expires), ("date_value", date_value)):
        if value is not None:
            _require_int(name, value)

    if shared:
        if "s-maxage" in control.invalid:
            return 0
        if control.s_maxage is not None:
            return control.s_maxage
    if "max-age" in control.invalid:
        return 0
    if control.max_age is not None:
        return control.max_age
    if expires is not None and date_value is not None:
        return max(0, expires - date_value)
    return 0


def compute_current_age(
    *,
    now: int,
    response_time: int,
    request_time: int | None = None,
    date_value: int | None = None,
    age_header: str | int | None = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    ``request_time`` defaults to ``response_time`` and ``date_value`` adds no
    apparent age when omitted.  Negative intervals caused by clock skew count
    as 0.  A malformed or negative ``age_header`` is ignored; of a
    comma-separated list only the first member is used.

    Raises:
        TypeError: if an argument has the wrong type.
    """
    _require_int("now", now)
    _require_int("response_time", response_time)
    for name, value in (("request_time", request_time), ("date_value", date_value)):
        if value is not None:
            _require_int(name, value)

    age_value = 0
    if isinstance(age_header, str):
        parsed = _delta_seconds(age_header.split(",")[0].strip())
        age_value = 0 if parsed is None else parsed
    elif age_header is not None:
        _require_int("age_header", age_header)
        age_value = min(max(0, age_header), MAX_DELTA_SECONDS)

    apparent_age = 0 if date_value is None else max(0, response_time - date_value)
    response_delay = 0 if request_time is None else max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    return corrected_initial_age + max(0, now - response_time)


def decide_cache_action(
    response: HeaderValue,
    request: HeaderValue = None,
    *,
    shared: bool,
    current_age: int = 0,
    expires: int | None = None,
    date_value: int | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a response.

    ``authorized`` says the request carried an ``Authorization`` header.  See
    the module docstring for the order of the rules.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if ``current_age`` is negative.
    """
    stored = parse_cache_control(response)
    wanted = parse_cache_control(request)
    _require_int("current_age", current_age)
    if current_age < 0:
        raise ValueError("current_age must not be negative")
    _require_bool("authorized", authorized)
    lifetime = compute_freshness_lifetime(
        stored, shared=shared, expires=expires, date_value=date_value
    )

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if stored.no_store or wanted.no_store:
        return decision(CacheAction.BYPASS, "no-store")
    if shared and stored.private:
        return decision(CacheAction.BYPASS, "private response in shared cache")
    has_s_maxage = stored.s_maxage is not None or "s-maxage" in stored.invalid
    if shared and authorized:
        if not (stored.public or stored.s_maxage is not None or stored.must_revalidate):
            return decision(CacheAction.BYPASS, "authorized request in shared cache")
    if stored.no_cache or wanted.no_cache:
        return decision(CacheAction.REVALIDATE, "no-cache")

    fresh = current_age < lifetime
    if wanted.max_age is not None and current_age > wanted.max_age:
        if not (fresh and stored.immutable and wanted.max_age == 0):
            return decision(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return decision(CacheAction.STORE_FRESH, "fresh")

    stale_forbidden = (
        stored.must_revalidate
        or wanted.max_age is not None
        or "max-age" in stored.invalid
        or (shared and (stored.proxy_revalidate or has_s_maxage))
    )
    window = stored.stale_while_revalidate
    if not stale_forbidden and window is not None and current_age - lifetime < window:
        return decision(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decision(CacheAction.REVALIDATE, "stale")
