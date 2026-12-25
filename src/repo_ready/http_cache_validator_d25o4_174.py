"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  The public entry points are:

- :func:`parse_cache_control` / :func:`parse_request_cache_control` turn a
  ``Cache-Control`` value (one string, or several header lines) into a
  :class:`CacheControl`.  Directive names are case-insensitive.
- :func:`freshness_lifetime` gives the freshness lifetime of a response for a
  shared or a private cache.
- :func:`current_age` implements the age calculation of RFC 9111 section 4.2.3.
- :func:`decide` returns a :class:`CacheDecision` whose ``action`` is one of
  ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

Age directives
--------------
``max-age``, ``s-maxage``, ``stale-while-revalidate`` and ``max-stale`` take a
delta-seconds value: one or more digits ``0``-``9``, optionally in quotes.
Values above ``2**31`` count as ``2**31`` (RFC 9111 section 1.2.2).  A value
that is missing, negative or holds anything else is *malformed*; malformed
values are recorded in :attr:`CacheControl.malformed` and never raise.

Malformed freshness directives are treated conservatively:

- a malformed ``max-age`` gives a freshness lifetime of 0 (stale);
- in a shared cache a malformed ``s-maxage`` gives 0 and does *not* fall
  back to ``max-age``;
- a private cache ignores ``s-maxage``, malformed or not;
- a malformed ``stale-while-revalidate`` grants no stale window;
- a malformed request ``max-age`` forces revalidation;
- a malformed ``Age`` header forces revalidation.

Freshness lifetime comes only from ``max-age``/``s-maxage``; the ``Expires``
header and heuristic freshness are not modelled, so a response without those
directives has lifetime 0.
"""

from __future__ import annotations

import email.utils
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "AGE_LIMIT",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age_value",
    "parse_cache_control",
    "parse_request_cache_control",
]

AGE_LIMIT = 2**31

_DIGITS = frozenset("0123456789")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "must-revalidate", "private", "public", "immutable")

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

HeaderValue = Union[None, str, Iterable[str]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives with lower-case names."""

    directives: Mapping[str, Optional[str]] = field(default_factory=dict)
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    max_stale: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: frozenset = frozenset()

    def has(self, name: str) -> bool:
        return name.lower() in self.directives


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``action`` is ``store_fresh`` (fresh: serve and store), ``revalidate``
    (must check with the origin before use), ``serve_stale`` (stale but inside
    the stale-while-revalidate window: serve now and revalidate in the
    background) or ``bypass`` (neither store nor serve from the cache).
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float
    shared: bool


def _join(value: HeaderValue) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    parts = [str(v) for v in value]
    return ", ".join(parts) if parts else None


def _split_directives(text: str) -> list[tuple[str, Optional[str]]]:
    """Split on commas outside quoted strings into (name, raw value) pairs."""
    items: list[str] = []
    buf: list[str] = []
    in_quote = False
    escaped = False
    for ch in text:
        if in_quote:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    items.append("".join(buf))

    pairs: list[tuple[str, Optional[str]]] = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, _, raw = item.partition("=")
            pairs.append((name.strip().lower(), raw.strip()))
        else:
            pairs.append((item.lower(), None))
    return pairs


def _unquote(raw: str) -> Optional[str]:
    """Return the text of a token or quoted-string, or None if it is unbalanced."""
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                return None
            else:
                out.append(ch)
        if escaped:
            return None
        return "".join(out)
    if '"' in raw:
        return None
    return raw


def parse_age_value(raw: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value; return None when it is malformed.

    Accepts only ASCII digits, optionally wrapped in double quotes.  Surrounding
    whitespace is ignored.  Values above :data:`AGE_LIMIT` are clamped to it.
    """
    if raw is None:
        return None
    text = _unquote(raw.strip())
    if text is None or not text or not set(text) <= _DIGITS:
        return None
    digits = text.lstrip("0") or "0"
    if len(digits) > len(str(AGE_LIMIT)):
        return AGE_LIMIT
    return min(int(digits), AGE_LIMIT)


def _parse(value: HeaderValue) -> CacheControl:
    text = _join(value)
    if not text:
        return CacheControl()

    directives: dict[str, Optional[str]] = {}
    flags: dict[str, bool] = {name: False for name in _FLAG_DIRECTIVES}
    ages: dict[str, Optional[int]] = {}
    malformed: set[str] = set()

    for name, raw in _split_directives(text):
        if name in _AGE_DIRECTIVES:
            if raw is None:
                malformed.add(name)
                continue
            parsed = parse_age_value(raw)
            if parsed is None:
                malformed.add(name)
                continue
            if name in ages and ages[name] != parsed:
                # Conflicting repeats are invalid (RFC 9111 section 4.2.1).
                malformed.add(name)
                continue
            ages[name] = parsed
            directives.setdefault(name, raw)
        elif name in _FLAG_DIRECTIVES:
            # A field-qualified no-cache/private applies to the whole response
            # here, which is the conservative reading.
            flags[name] = True
            directives.setdefault(name, raw)
        else:
            directives.setdefault(name, raw)

    # Malformed values are kept out of the parsed integers.
    for name in list(ages):
        if name in malformed:
            ages.pop(name)

    return CacheControl(
        directives=directives,
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        max_stale=ages.get("max-stale"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
    )


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a response ``Cache-Control`` value. Never raises on bad input."""
    return _parse(value)


def parse_request_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a request ``Cache-Control`` value. Never raises on bad input."""
    return _parse(value)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (0 when none applies)."""
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_value: Optional[int] = None,
) -> float:
    """Current age per RFC 9111 section 4.2.3.

    Times are epoch seconds. ``date_value`` is the parsed ``Date`` header and
    ``age_value`` the parsed ``Age`` header (None when absent or malformed).
    """
    apparent_age = max(0.0, response_time - date_value) if date_value is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = float(age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def _parse_http_date(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def _header(headers: Optional[Mapping[str, HeaderValue]], name: str) -> HeaderValue:
    if not headers:
        return None
    lname = name.lower()
    for key, value in headers.items():
        if str(key).lower() == lname:
            return value
    return None


def decide(
    *,
    request_headers: Optional[Mapping[str, HeaderValue]] = None,
    response_headers: Optional[Mapping[str, HeaderValue]] = None,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache does with a stored response.

    Precedence (first match wins):

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. shared cache and a ``private`` response -> ``bypass``.
    3. ``no-cache`` on the request -> ``revalidate``.
    4. malformed ``Age`` header -> ``revalidate``.
    5. malformed request ``max-age`` -> ``revalidate``; a current age above the
       request ``max-age`` -> ``revalidate``.
    6. response ``no-cache`` -> ``revalidate``.
    7. current age below freshness lifetime -> ``store_fresh``.
    8. stale: ``must-revalidate`` -> ``revalidate``; otherwise, when the
       staleness is within ``stale-while-revalidate``, ``serve_stale``;
       otherwise ``revalidate``.

    ``immutable`` responses that are still fresh are not revalidated because of
    a request ``no-cache`` (the reload case of RFC 8246).
    """
    req = parse_request_cache_control(_header(request_headers, "Cache-Control"))
    resp = parse_cache_control(_header(response_headers, "Cache-Control"))

    lifetime = freshness_lifetime(resp, shared=shared)
    date_value = _parse_http_date(_join(_header(response_headers, "Date")))
    age_raw = _join(_header(response_headers, "Age"))
    age_value = parse_age_value(age_raw) if age_raw is not None else None
    age_malformed = age_raw is not None and age_value is None
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date_value=date_value,
        age_value=age_value,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(
            action=action,
            reason=reason,
            freshness_lifetime=lifetime,
            current_age=age,
            shared=shared,
        )

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")

    fresh = age < lifetime
    if req.no_cache and not (fresh and resp.immutable):
        return result(ACTION_REVALIDATE, "request no-cache")
    if age_malformed:
        return result(ACTION_REVALIDATE, "malformed Age header")
    if "max-age" in req.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(ACTION_REVALIDATE, "current age exceeds request max-age")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")
    if fresh:
        return result(ACTION_STORE_FRESH, "fresh")
    if resp.must_revalidate:
        return result(ACTION_REVALIDATE, "stale and must-revalidate")
    excess = age - lifetime
    swr = resp.stale_while_revalidate
    if swr is not None and excess <= swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
