"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  The public entry points are:

* :func:`parse_cache_control` -- parse one ``Cache-Control`` value (request
  or response) into a :class:`CacheControl`.  Directive names are matched
  case-insensitively.
* :func:`freshness_lifetime` -- the freshness lifetime of a response in
  seconds.  In a shared cache ``s-maxage`` overrides ``max-age``; a private
  cache ignores ``s-maxage``.
* :func:`current_age` -- the current age of a stored response (RFC 9111,
  section 4.2.3).
* :func:`decide_cache_action` -- one of :data:`STORE_FRESH`,
  :data:`REVALIDATE`, :data:`SERVE_STALE` or :data:`BYPASS` for a request
  against a stored response.

Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
and the ``Age`` header) must be a run of ASCII digits, optionally enclosed in
double quotes.  A value that is missing, negative, or holds anything else is
*malformed*: it is recorded in :attr:`CacheControl.malformed` and never
crashes the parser.  A value above ``2**31`` counts as ``2**31``.

Malformed freshness directives make the response stale:

* a malformed ``max-age`` gives a freshness lifetime of 0;
* in a shared cache a malformed ``s-maxage`` gives a lifetime of 0 and does
  not fall back to ``max-age``; a private cache never reads ``s-maxage``.

A malformed ``Age`` header is ignored (treated as absent).  A malformed
``Expires`` header means the response is already expired, as RFC 9111
requires.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Iterable, Mapping, Optional, Union

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
    "parse_http_date",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

#: Delta-seconds values above this are clamped to it (RFC 9111, section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DELTA_DIGITS = re.compile(r"[0-9]+")
_DELTA_NAMES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_NAMES = frozenset(
    {
        "no-cache",
        "no-store",
        "must-revalidate",
        "proxy-revalidate",
        "immutable",
        "private",
        "public",
    }
)

HeaderValue = Union[str, Iterable[str], None]


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None``
    when absent or malformed; ``malformed`` lists the names of the malformed
    directives.  ``no_cache`` is true for ``no-cache`` with or without a
    field list; a field list is treated as a whole-response restriction.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`.

    ``freshness_lifetime`` and ``current_age`` are in seconds.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float
    fresh: bool


def _clamp(value: int) -> int:
    return MAX_DELTA_SECONDS if value > MAX_DELTA_SECONDS else value


def parse_age(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value such as an ``Age`` header.

    Returns ``None`` when the value is missing or malformed.  Quotes around
    the digits are accepted, as for ``Cache-Control`` values.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_DIGITS.fullmatch(text):
        return None
    return _clamp(int(text))


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
        if in_quotes:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_quotes = False
        elif char == ",":
            parts.append("".join(current))
            current = []
        else:
            if char == '"':
                in_quotes = True
            current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return text


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``value`` may be a single header string, an iterable of header strings
    (several header lines), or ``None`` for an absent header.  Unknown
    directives are ignored.  Malformed delta-seconds directives, and
    delta-seconds directives repeated with conflicting values, are recorded
    in ``malformed`` and leave the field as ``None``.
    """
    if value is None:
        return CacheControl()
    if isinstance(value, str):
        lines: list[str] = [value]
    else:
        lines = [item for item in value if isinstance(item, str)]

    seen: dict[str, list[Optional[int]]] = {}
    flags: set[str] = set()
    malformed: set[str] = set()

    for line in lines:
        for raw in _split_directives(line):
            token = raw.strip()
            if not token:
                continue
            name, has_equals, raw_value = token.partition("=")
            name = name.strip().lower()
            if not name:
                continue
            if name in _FLAG_NAMES:
                flags.add(name)
                continue
            if name not in _DELTA_NAMES:
                continue
            parsed: Optional[int] = None
            if has_equals:
                text = raw_value.strip()
                if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
                    text = _unquote(text)
                if _DELTA_DIGITS.fullmatch(text):
                    parsed = _clamp(int(text))
            if parsed is None:
                malformed.add(name)
            seen.setdefault(name, []).append(parsed)

    fields: dict[str, Optional[int]] = {}
    for name, values in seen.items():
        if any(item is None for item in values) or len(set(values)) > 1:
            malformed.add(name)
            fields[name] = None
        else:
            fields[name] = values[0]

    return CacheControl(
        max_age=fields.get("max-age"),
        s_maxage=fields.get("s-maxage"),
        stale_while_revalidate=fields.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def parse_http_date(value: Optional[str]) -> Optional[float]:
    """Return an HTTP-date as epoch seconds, or ``None`` if absent or invalid."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> int:
    """Return the freshness lifetime of a response in whole seconds.

    ``shared`` selects shared-cache rules.  ``date`` and ``expires`` are
    epoch seconds; ``expires`` is used only when no ``max-age`` or
    ``s-maxage`` applies, and then the lifetime is ``expires - date``
    Heuristic freshness is not computed, so a response with no explicit
    lifetime is stale.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None:
        base = date if date is not None else 0.0
        return max(0, int(expires - base))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float,
    date: Optional[float] = None,
    age_value: Optional[int] = None,
) -> float:
    """Return the current age of a stored response in seconds (RFC 9111, 4.2.3).

    ``date`` is the response's ``Date`` header as epoch seconds; when absent
    the response time is used.  ``age_value`` is the parsed ``Age`` header,
    or ``None``.
    """
    date_value = date if date is not None else response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def _header(headers: Optional[Mapping[str, HeaderValue]], name: str) -> HeaderValue:
    if not headers:
        return None
    wanted = name.lower()
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == wanted:
            return value
    return None


def decide_cache_action(
    *,
    request_headers: Optional[Mapping[str, HeaderValue]],
    response_headers: Optional[Mapping[str, HeaderValue]],
    shared: bool,
    now: float,
    request_time: float,
    response_time: float,
) -> CacheDecision:
    """Decide what a cache does with a request and a stored response.

    Header names are matched case-insensitively.  Rules, in order:

    1. ``no-store`` on the request or the response: ``bypass``.  This wins
       over every other directive.
    2. ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the response: ``revalidate``.
    4. Client-driven revalidation (request ``no-cache``, a request
       ``max-age`` the response exceeds, or a malformed request ``max-age``)
       gives ``revalidate``.  ``immutable`` exempts a fresh response from
       this step.
    5. A fresh response: ``store_fresh``.
    6. A stale response within its ``stale-while-revalidate`` window, unless
       the response says ``must-revalidate`` (or ``proxy-revalidate`` in a
       shared cache): ``serve_stale``.
    7. Otherwise ``revalidate``.
    """
    req_cc = parse_cache_control(_header(request_headers, "Cache-Control"))
    resp_cc = parse_cache_control(_header(response_headers, "Cache-Control"))

    date = parse_http_date(_header(response_headers, "Date"))
    # RFC 9111, 4.2.2: a missing Date is taken to be the response time.
    date_base = date if date is not None else response_time
    expires_raw = _header(response_headers, "Expires")
    expires: Optional[float] = None
    if expires_raw is not None:
        expires = parse_http_date(expires_raw)
        if expires is None:
            # A malformed Expires means the response is already expired.
            expires = date_base
    age_value = parse_age(_header(response_headers, "Age"))

    lifetime = freshness_lifetime(
        resp_cc, shared=shared, date=date_base, expires=expires
    )
    age = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date_base,
        age_value=age_value,
    )
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(
            action=action,
            reason=reason,
            freshness_lifetime=lifetime,
            current_age=age,
            fresh=fresh,
        )

    if req_cc.no_store or resp_cc.no_store:
        return result(BYPASS, "no-store")
    if shared and resp_cc.private:
        return result(BYPASS, "private response in shared cache")
    if resp_cc.no_cache:
        return result(REVALIDATE, "response no-cache")

    client_forced = req_cc.no_cache
    if req_cc.max_age is not None and age > req_cc.max_age:
        client_forced = True
    if "max-age" in req_cc.malformed:
        client_forced = True
    if client_forced and not (fresh and resp_cc.immutable):
        return result(REVALIDATE, "client requested revalidation")

    if fresh:
        return result(STORE_FRESH, "fresh")

    swr = resp_cc.stale_while_revalidate or 0
    must_revalidate = resp_cc.must_revalidate or (shared and resp_cc.proxy_revalidate)
    if not must_revalidate and age - lifetime < swr:
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    return result(REVALIDATE, "stale")
