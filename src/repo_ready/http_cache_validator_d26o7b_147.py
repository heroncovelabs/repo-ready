"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`.  Directive names are case-insensitive.
Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must hold only the digits ``0``-``9``, optionally
inside double quotes.  A value that is missing, negative, or otherwise
non-numeric is *malformed*: its name is recorded in ``CacheControl.malformed``
and the directive is treated as absent-but-invalid.  Values above 2**31 are
clamped to 2**31 (RFC 9111, 1.2.2).

``freshness_lifetime`` and ``current_age`` follow RFC 9111 section 4.2.  For a
malformed ``max-age`` the lifetime is 0.  In a shared cache a malformed
``s-maxage`` also gives lifetime 0 and never falls back to ``max-age``; a
private cache ignores ``s-maxage`` entirely.

``decide`` returns one of the actions in :data:`ACTIONS`:

* ``bypass`` - do not store or serve from cache (``no-store`` on either side,
  or ``private`` in a shared cache);
* ``revalidate`` - contact the origin before use (``no-cache``, a stale or
  unknown-freshness response, or a request ``max-age`` the age exceeds);
* ``serve_stale`` - serve a stale response while revalidating in the background
  because ``stale-while-revalidate`` covers the staleness;
* ``store_fresh`` - store the response and serve it as fresh.

The module uses only the standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Iterable, Mapping, Optional, Union

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
    "parse_http_date",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_DIGITS_RE = re.compile(r"[0-9]+")
_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL)

HeaderValue = Optional[Union[str, Iterable[str]]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``directives`` maps each lower-cased directive name to its raw value
    (``None`` when the directive had no ``=``).  ``malformed`` lists the names
    whose value was invalid.  Delta-seconds fields are ``None`` when the
    directive is absent or malformed; check ``malformed`` to tell them apart.
    """

    directives: dict = field(default_factory=dict)
    malformed: frozenset = frozenset()
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False

    def has(self, name: str) -> bool:
        return name.lower() in self.directives


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return a delta-seconds value, or ``None`` if ``raw`` is malformed.

    ``raw`` must be digits only, optionally wrapped in double quotes.  The
    result is clamped to :data:`MAX_DELTA_SECONDS`.
    """
    if raw is None:
        return None
    value = raw
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    digits = value.lstrip("0") or "0"
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _split_directives(value: str) -> list:
    """Split on commas that are outside double-quoted strings."""
    parts = []
    buf = []
    in_quote = False
    escaped = False
    for ch in value:
        if in_quote:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
        elif ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _iter_values(value: HeaderValue) -> Iterable[str]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return (v for v in value if isinstance(v, str))


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse one ``Cache-Control`` header value or a list of header lines.

    Never raises for malformed input; problems are recorded in ``malformed``.
    """
    # name -> list of (raw_value_or_None, value_was_invalid)
    occurrences: dict = {}
    for line in _iter_values(value):
        for part in _split_directives(line):
            part = part.strip(" \t")
            if not part:
                continue
            name, sep, raw = part.partition("=")
            name = name.strip(" \t").lower()
            if not _TOKEN_RE.fullmatch(name):
                continue
            if not sep:
                occurrences.setdefault(name, []).append((None, False))
                continue
            raw = raw.strip(" \t")
            invalid = False
            if raw.startswith('"'):
                match = _QUOTED_RE.fullmatch(raw)
                if match:
                    raw = match.group(1)
                else:
                    invalid = True
            occurrences.setdefault(name, []).append((raw, invalid))

    directives: dict = {}
    malformed = set()
    numbers: dict = {}
    for name, items in occurrences.items():
        directives[name] = items[0][0]
        if name in _DELTA_DIRECTIVES:
            parsed = [parse_delta_seconds(raw) if not bad else None for raw, bad in items]
            if any(p is None for p in parsed) or len(set(parsed)) != 1:
                malformed.add(name)
            else:
                numbers[name] = parsed[0]

    def num(name: str) -> Optional[int]:
        return numbers.get(name)

    def flag(name: str) -> bool:
        return name in directives

    return CacheControl(
        directives=directives,
        malformed=frozenset(malformed),
        max_age=num("max-age"),
        s_maxage=num("s-maxage"),
        stale_while_revalidate=num("stale-while-revalidate"),
        no_cache=flag("no-cache"),
        no_store=flag("no-store"),
        private=flag("private"),
        public=flag("public"),
        immutable=flag("immutable"),
        must_revalidate=flag("must-revalidate"),
    )


def parse_http_date(value: Optional[str]) -> Optional[float]:
    """Return the epoch timestamp of an HTTP-date, or ``None`` if invalid."""
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def freshness_lifetime(
    response: Union[CacheControl, HeaderValue],
    *,
    shared: bool,
    date: Optional[str] = None,
    expires: Optional[str] = None,
) -> int:
    """Return the freshness lifetime of a response in whole seconds.

    Order: ``s-maxage`` (shared only), then ``max-age``, then ``Expires``
    minus ``Date``.  A malformed ``s-maxage`` (shared) or ``max-age`` yields 0.
    With no explicit lifetime and no usable ``Expires``, the lifetime is 0;
    heuristic freshness is not computed.
    """
    cc = _as_cache_control(response)
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    expires_ts = parse_http_date(expires)
    date_ts = parse_http_date(date)
    if expires_ts is None or date_ts is None:
        return 0
    return max(0, int(expires_ts - date_ts))


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[str] = None,
    age: Optional[str] = None,
) -> float:
    """Return the current age in seconds (RFC 9111, section 4.2.3).

    A missing ``Age`` header counts as 0.  A malformed one counts as
    :data:`MAX_DELTA_SECONDS`, so the response is treated as very old.  A
    missing or invalid ``Date`` uses ``response_time``.
    """
    if age is None:
        age_value = 0
    else:
        age_value = parse_delta_seconds(age)
        if age_value is None:
            age_value = MAX_DELTA_SECONDS
    date_ts = parse_http_date(date)
    if date_ts is None:
        date_ts = response_time
    apparent_age = max(0.0, response_time - date_ts)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _as_cache_control(value: Union[CacheControl, HeaderValue]) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def decide(
    request: Union[CacheControl, HeaderValue],
    response: Union[CacheControl, HeaderValue],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[str] = None,
    expires: Optional[str] = None,
    age: Optional[str] = None,
) -> CacheDecision:
    """Decide what a cache should do with a response for a request.

    Checks run in this order and the first match wins:

    1. ``no-store`` on the request or the response: ``bypass``.
    2. ``private`` on the response, in a shared cache: ``bypass``.
    3. ``no-cache`` on the request: ``revalidate``.
    4. A malformed request ``max-age``, or a request ``max-age`` the current
       age exceeds: ``revalidate``.
    5. ``no-cache`` on the response: ``revalidate``.
    6. Current age below freshness lifetime: ``store_fresh``.
    7. Stale, but ``stale-while-revalidate`` covers the staleness and
       ``must-revalidate`` is absent: ``serve_stale``.
    8. Otherwise: ``revalidate``.
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared, date=date, expires=expires)
    age_s = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_s)

    if req.no_store:
        return result(BYPASS, "request no-store")
    if resp.no_store:
        return result(BYPASS, "response no-store")
    if shared and resp.private:
        return result(BYPASS, "private response in shared cache")
    if req.no_cache:
        return result(REVALIDATE, "request no-cache")
    if "max-age" in req.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age_s > req.max_age:
        return result(REVALIDATE, "request max-age exceeded")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache")
    if age_s < lifetime:
        return result(STORE_FRESH, "fresh")
    staleness = age_s - lifetime
    if (
        not resp.must_revalidate
        and resp.stale_while_revalidate is not None
        and staleness <= resp.stale_while_revalidate
    ):
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    return result(REVALIDATE, "stale")
