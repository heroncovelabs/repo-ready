"""RFC 9111 Cache-Control parsing and freshness / revalidation decisions.

Pure standard library.  The public entry points are:

``parse_cache_control(value)``
    Parse one ``Cache-Control`` field value (a string, several field lines
    given as a sequence, or ``None``) into a :class:`CacheControl`.  Directive
    names are case-insensitive.  Recognised directives are ``max-age``,
    ``s-maxage``, ``stale-while-revalidate``, ``no-cache``, ``no-store``,
    ``private``, ``public``, ``immutable``, ``must-revalidate`` and
    ``proxy-revalidate``; any other directive is kept in ``present`` and
    otherwise ignored.

``parse_delta_seconds(raw)``
    Parse a delta-seconds value.  Only the digits ``0`` to ``9`` are valid,
    optionally surrounded by double quotes.  Values above ``2**31`` count as
    ``2**31``.  Anything else (missing, negative, fractional, empty, padded,
    non-ASCII digits) is malformed and returns ``None``.

``freshness_lifetime(...)`` and ``current_age(...)``
    Freshness lifetime (RFC 9111 4.2.1) and current age (RFC 9111 4.2.3) of a
    stored response.

``decide_cache_action(...)``
    Returns a :class:`CacheDecision` whose ``action`` is one of:

    ``store_fresh``
        The response may be stored and served as fresh.
    ``revalidate``
        The response must not be served without contacting the origin
        (it is stale, or it carries ``no-cache``).
    ``serve_stale``
        The response is stale but inside its ``stale-while-revalidate``
        window, so it may be served while a revalidation runs.
    ``bypass``
        The response must not be stored or served from the cache
        (``no-store`` on either side, or a ``private`` response in a shared
        cache).

Malformed freshness directives are treated as a lifetime of zero, so the
response is stale.  A malformed ``s-maxage`` in a shared cache does not fall
back to ``max-age``; a private cache ignores ``s-maxage`` altogether.  A
malformed ``stale-while-revalidate`` opens no stale window.  A malformed
``Age`` header is treated as the maximum age, so the response is stale.
Heuristic freshness is not computed: without ``max-age``, ``s-maxage`` or
``Expires`` the lifetime is zero.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from email.utils import mktime_tz, parsedate_tz

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "private",
        "public",
        "immutable",
        "must-revalidate",
        "proxy-revalidate",
    }
)

_DIGITS_RE = re.compile(r"[0-9]+")
_OWS = " \t"


def parse_delta_seconds(raw: str | None) -> int | None:
    """Return the delta-seconds value of ``raw``, or ``None`` if malformed."""
    if raw is None:
        return None
    text = raw.strip(_OWS)
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Compare by length first: a very long digit string must not be turned
    # into an int (which would also be slow and hits Python's int size limit).
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _split_top_level(value: str, sep: str = ",") -> list[str]:
    """Split ``value`` on ``sep`` outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _join_values(value: str | Iterable[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return ", ".join(value)


@dataclass(frozen=True)
class CacheControl:
    """The parsed directives of one ``Cache-Control`` field value.

    ``present`` holds every directive name seen (lower-cased).  ``values``
    holds the valid delta-seconds values.  ``malformed`` holds the names whose
    value is missing or invalid, or that appear with conflicting values.
    """

    present: frozenset[str] = frozenset()
    values: Mapping[str, int] = field(default_factory=dict)
    malformed: frozenset[str] = frozenset()

    def has(self, name: str) -> bool:
        return name in self.present

    def delta(self, name: str) -> int | None:
        """Valid value of a delta directive, or ``None`` if absent or malformed."""
        return self.values.get(name)

    @property
    def max_age(self) -> int | None:
        return self.delta("max-age")

    @property
    def s_maxage(self) -> int | None:
        return self.delta("s-maxage")

    @property
    def stale_while_revalidate(self) -> int | None:
        return self.delta("stale-while-revalidate")

    @property
    def no_cache(self) -> bool:
        return self.has("no-cache")

    @property
    def no_store(self) -> bool:
        return self.has("no-store")

    @property
    def private(self) -> bool:
        return self.has("private")

    @property
    def public(self) -> bool:
        return self.has("public")

    @property
    def immutable(self) -> bool:
        return self.has("immutable")

    @property
    def must_revalidate(self) -> bool:
        return self.has("must-revalidate")

    @property
    def proxy_revalidate(self) -> bool:
        return self.has("proxy-revalidate")


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value.  Never raises on bad input."""
    text = _join_values(value)
    if not text:
        return CacheControl()

    present: set[str] = set()
    values: dict[str, int] = {}
    malformed: set[str] = set()
    for item in _split_top_level(text):
        item = item.strip(_OWS)
        if not item:
            continue
        name_raw, eq, arg = item.partition("=")
        name = name_raw.strip(_OWS).lower()
        if not name:
            continue
        present.add(name)
        if name not in DELTA_DIRECTIVES:
            continue
        parsed = parse_delta_seconds(arg) if eq else None
        if parsed is None or name in malformed:
            malformed.add(name)
            values.pop(name, None)
        elif name in values and values[name] != parsed:
            # Conflicting duplicates are invalid (RFC 9111 4.2.1).
            malformed.add(name)
            values.pop(name, None)
        else:
            values[name] = parsed
    return CacheControl(frozenset(present), values, frozenset(malformed))


def _headers(headers: Mapping[str, object] | None) -> dict[str, str]:
    """Lower-case the header names and join multi-line values."""
    result: dict[str, str] = {}
    if not headers:
        return result
    for key, value in headers.items():
        if value is None:
            continue
        if isinstance(value, str):
            text = value
        else:
            text = ", ".join(str(v) for v in value)  # type: ignore[union-attr]
        name = str(key).lower()
        result[name] = f"{result[name]}, {text}" if name in result else text
    return result


def _http_date(value: str | None) -> float | None:
    if value is None:
        return None
    parsed = parsedate_tz(value)
    if parsed is None:
        return None
    try:
        return float(mktime_tz(parsed))
    except (OverflowError, ValueError, TypeError):
        return None


def _date_value(headers: Mapping[str, str], response_time: float) -> float:
    date = _http_date(headers.get("date"))
    return response_time if date is None else date


def freshness_lifetime(
    cache_control: CacheControl,
    headers: Mapping[str, object] | None,
    *,
    shared: bool,
) -> int:
    """Freshness lifetime in whole seconds (RFC 9111 4.2.1).

    ``headers`` supplies ``Date`` and ``Expires``.  A shared cache uses
    ``s-maxage`` first, a private cache ignores it.  A malformed freshness
    directive gives zero, and it does not fall back to a lower-priority one.
    """
    hdrs = _headers(headers)
    for name in ("s-maxage", "max-age"):
        if name == "s-maxage" and not shared:
            continue
        if cache_control.has(name):
            # A malformed value gives zero and does not fall back to max-age.
            return cache_control.delta(name) or 0
    expires_raw = hdrs.get("expires")
    if expires_raw is None:
        return 0
    expires = _http_date(expires_raw)
    if expires is None:
        return 0
    date = _date_value(hdrs, expires)
    if expires <= date:
        return 0
    return min(int(expires - date), MAX_DELTA_SECONDS)


def current_age(
    headers: Mapping[str, object] | None,
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Current age of a stored response in seconds (RFC 9111 4.2.3)."""
    hdrs = _headers(headers)
    date = _date_value(hdrs, response_time)
    apparent_age = max(0.0, response_time - date)

    age_raw = hdrs.get("age")
    if age_raw is None:
        age_value = 0
    else:
        parsed_age = parse_delta_seconds(age_raw)
        # An invalid Age cannot be trusted, so the response counts as stale.
        age_value = MAX_DELTA_SECONDS if parsed_age is None else parsed_age

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def decide_cache_action(
    request_headers: Mapping[str, object] | None,
    response_headers: Mapping[str, object] | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache does with a response to ``request``.

    ``shared`` selects shared-cache rules (``s-maxage`` applies and ``private``
    responses are not stored).  The result depends only on the arguments.
    """
    req_hdrs = _headers(request_headers)
    resp_hdrs = _headers(response_headers)
    req_cc = parse_cache_control(req_hdrs.get("cache-control"))
    resp_cc = parse_cache_control(resp_hdrs.get("cache-control"))

    lifetime = freshness_lifetime(resp_cc, resp_hdrs, shared=shared)
    age = current_age(
        resp_hdrs, request_time=request_time, response_time=response_time, now=now
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req_cc.no_store:
        return result(BYPASS, "request no-store")
    if resp_cc.no_store:
        return result(BYPASS, "response no-store")
    if shared and resp_cc.private:
        return result(BYPASS, "private response in shared cache")
    if req_cc.no_cache:
        return result(REVALIDATE, "request no-cache")
    if resp_cc.no_cache:
        return result(REVALIDATE, "response no-cache")

    # A request max-age limits the acceptable age; a malformed one allows none.
    request_limited = req_cc.has("max-age")
    if request_limited:
        request_max_age = req_cc.delta("max-age") or 0
        lifetime = min(lifetime, request_max_age)

    if age < lifetime:
        return result(STORE_FRESH, "fresh")

    stale_window = resp_cc.stale_while_revalidate or 0
    if request_limited or resp_cc.must_revalidate or resp_cc.proxy_revalidate:
        stale_window = 0
    if stale_window > 0 and age - lifetime <= stale_window:
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    return result(REVALIDATE, "stale")
