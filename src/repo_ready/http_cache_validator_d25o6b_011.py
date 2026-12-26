"""Parse HTTP ``Cache-Control`` and decide how a cache may use a response.

:func:`parse_cache_control` handles request and response headers alike and
never raises on malformed header text.  :class:`StoredResponse` holds the
metadata needed for RFC 9111 freshness maths, and :func:`decide` maps it, plus
the request directives, to one :class:`CacheAction`:

* ``store_fresh``: the response may be stored and reused without validation,
* ``revalidate``: it may be stored but must be validated before this use,
* ``serve_stale``: it is stale but may be used within an allowed window,
* ``bypass``: this cache must not store or reuse it.

Where RFC 9111 leaves room, the conservative reading is used: malformed
freshness information means stale, the qualified forms ``no-cache="..."`` and
``private="..."`` act like the unqualified ones, and no heuristic freshness is
assigned.  As section 4.2.4 requires, ``must-revalidate`` and, for shared
caches, ``proxy-revalidate`` and ``s-maxage`` forbid serving stale responses,
even when ``stale-while-revalidate`` is present.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from enum import Enum

# RFC 9111 section 1.2.2: larger delta-seconds are treated as this value.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
    }
)
_REQUEST_AGE_DIRECTIVES = frozenset({"max-age", "max-stale", "min-fresh"})

# Commas inside a quoted string do not separate directives.  An unterminated
# quote is an ordinary character, so it cannot hide a later ``no-store``.
_ITEM = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,])+', re.DOTALL)
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


class CacheAction(str, Enum):
    """What the cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed directives; an absent or rejected age directive is ``None``.

    ``malformed`` lists the rejected directives as written and
    ``invalid_ages`` the names of the age directives among them.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()
    invalid_ages: frozenset[str] = frozenset()


@dataclass(frozen=True)
class StoredResponse:
    """Response metadata; all times are seconds since the Unix epoch.

    ``age_value`` is the received ``Age``.  ``date_value`` falls back to
    ``response_time`` when the origin sent no usable ``Date``.
    """

    cache_control: CacheControl
    request_time: float
    response_time: float
    age_value: int = 0
    date_value: float | None = None
    expires_value: float | None = None

    def __post_init__(self) -> None:
        _check_time(self.request_time, "request_time")
        _check_time(self.response_time, "response_time")
        _check_time(self.age_value, "age_value")
        if self.age_value < 0:
            raise ValueError("age_value must be non-negative")
        if self.date_value is not None:
            _check_time(self.date_value, "date_value")

    @classmethod
    def from_headers(
        cls,
        headers: Mapping[str, str | Iterable[str]],
        *,
        request_time: float,
        response_time: float,
    ) -> StoredResponse:
        """Build from response headers, whose names are case-insensitive.

        An invalid ``Age`` or ``Date`` is ignored; an invalid ``Expires``
        (such as ``0``) means already expired.
        """
        fields: dict[str, list[str]] = {}
        for name, value in headers.items():
            values = [value] if isinstance(value, str) else list(value)
            if values:
                fields.setdefault(name.lower(), []).extend(values)
        age = fields.get("age", [""])[0].split(",")[0].strip()
        expires_value = None
        if "expires" in fields:
            expires_value = _parse_http_date(fields["expires"])
            if expires_value is None:
                expires_value = -math.inf
        return cls(
            cache_control=parse_cache_control(fields.get("cache-control")),
            request_time=request_time,
            response_time=response_time,
            age_value=_parse_delta_seconds(age) or 0,
            date_value=_parse_http_date(fields.get("date", [])),
            expires_value=expires_value,
        )


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action, why it was chosen and the numbers behind it."""

    action: CacheAction
    reason: str
    freshness_lifetime: float
    current_age: float

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "freshness_lifetime": self.freshness_lifetime,
            "current_age": self.current_age,
        }


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one ``Cache-Control`` value, or one per repeated header line.

    Names are case-insensitive and unknown directives are ignored.  Ages must
    be non-negative ASCII integers, optionally quoted.  The first of repeated
    valid ages wins, but any malformed occurrence rejects that directive.
    """
    if header is None:
        lines: Iterable[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    else:
        lines = header

    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    invalid_ages: set[str] = set()
    for line in lines:
        for item in _ITEM.findall(line):
            raw = item.strip()
            if not raw:
                continue
            raw_name, separator, value = raw.partition("=")
            name = raw_name.rstrip().lower()
            if not _TOKEN.fullmatch(name):
                malformed.append(raw)
            elif name in _FLAG_DIRECTIVES:
                # An unexpected argument never weakens a directive.
                flags.add(name)
            elif name in _AGE_DIRECTIVES:
                if name == "max-stale" and not separator:
                    # Without an argument any staleness is acceptable.
                    seconds: int | None = MAX_DELTA_SECONDS
                elif raw_name != raw_name.rstrip():
                    seconds = None
                else:
                    seconds = _parse_delta_seconds(_unquote(value))
                if seconds is None:
                    malformed.append(raw)
                    invalid_ages.add(name)
                else:
                    ages.setdefault(name, seconds)
    for name in invalid_ages:
        ages[name] = None

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        max_stale=ages.get("max-stale"),
        min_fresh=ages.get("min-fresh"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=tuple(malformed),
        invalid_ages=frozenset(invalid_ages),
    )


def freshness_lifetime(response: StoredResponse, *, shared: bool) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Precedence is ``s-maxage`` (shared caches only), ``max-age``, then
    ``Expires`` minus ``Date``.  Missing or malformed information gives 0.
    """
    directives = response.cache_control
    if _has_invalid_lifetime(directives, shared):
        return 0
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    if response.expires_value is not None:
        return max(0, response.expires_value - _date_or_received(response))
    return 0


def current_age(response: StoredResponse, *, now: float) -> float:
    """Return the response's age at ``now`` (RFC 9111 section 4.2.3).

    Intervals made negative by clock adjustments count as 0.
    """
    _check_time(now, "now")
    apparent_age = max(0, response.response_time - _date_or_received(response))
    response_delay = max(0, response.response_time - response.request_time)
    corrected_age_value = response.age_value + response_delay
    resident_time = max(0, now - response.response_time)
    return max(apparent_age, corrected_age_value) + resident_time


def decide(
    response: StoredResponse,
    *,
    now: float,
    shared: bool,
    request: CacheControl | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Choose the cache action for ``response`` at time ``now``.

    ``shared`` selects shared-cache (proxy, CDN) rather than private-cache
    (browser) rules.  ``request`` holds the request's directives and
    ``authorized`` says whether it carried an ``Authorization`` header.
    """
    asked = request if request is not None else CacheControl()
    directives = response.cache_control
    lifetime = freshness_lifetime(response, shared=shared)
    age = current_age(response, now=now)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if directives.no_store:
        return result(CacheAction.BYPASS, "response no-store")
    if asked.no_store:
        return result(CacheAction.BYPASS, "request no-store")
    if shared and directives.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if shared and authorized and not (
        directives.public or directives.must_revalidate or directives.s_maxage is not None
    ):
        return result(CacheAction.BYPASS, "authorized response in shared cache")

    if directives.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")
    if asked.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if asked.invalid_ages & _REQUEST_AGE_DIRECTIVES:
        return result(CacheAction.REVALIDATE, "malformed request age directive")
    if asked.min_fresh is not None and lifetime - age < asked.min_fresh:
        return result(CacheAction.REVALIDATE, "request min-fresh not met")

    fresh = lifetime > age
    # RFC 8246: a reload (max-age=0) need not revalidate a fresh immutable
    # response; only an explicit no-cache does.
    if asked.max_age is not None and age > asked.max_age and not (fresh and directives.immutable):
        return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    if _has_invalid_lifetime(directives, shared):
        return result(CacheAction.REVALIDATE, "malformed response freshness")
    if directives.must_revalidate or (
        shared and (directives.proxy_revalidate or directives.s_maxage is not None)
    ):
        return result(CacheAction.REVALIDATE, "stale use forbidden by response")
    staleness = age - lifetime
    if asked.max_stale is not None:
        # The client's own limit replaces the origin's window.
        if 0 < asked.max_stale and staleness <= asked.max_stale:
            return result(CacheAction.SERVE_STALE, "within request max-stale")
    elif asked.max_age is None:
        # A request max-age without max-stale means stale is unwelcome.
        window = directives.stale_while_revalidate or 0
        if 0 < window and staleness <= window:
            return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def _has_invalid_lifetime(directives: CacheControl, shared: bool) -> bool:
    if shared:
        if "s-maxage" in directives.invalid_ages:
            return True
        if directives.s_maxage is not None:
            return False
    return "max-age" in directives.invalid_ages


def _date_or_received(response: StoredResponse) -> float:
    return response.response_time if response.date_value is None else response.date_value


def _parse_delta_seconds(text: str) -> int | None:
    if not (text.isascii() and text.isdigit()):
        return None
    digits = text.lstrip("0") or "0"
    # Checking the length first avoids int()'s limit on huge digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def _parse_http_date(values: list[str]) -> float | None:
    if not values:
        return None
    try:
        parsed = parsedate_to_datetime(values[0])
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def _check_time(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
