"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

``parse_cache_control`` turns one or more ``Cache-Control`` header values into a
:class:`CacheControl`.  Directive names are case-insensitive, quoted values are
unwrapped, and unknown directives are ignored.

Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must consist only of the digits 0-9, optionally wrapped in double quotes.  Values
above ``2**31`` are clamped to ``2**31`` (RFC 9111 1.2.2).  A value that is
missing, negative or otherwise not made of digits is *malformed*: the directive
is recorded in :attr:`CacheControl.malformed` and never silently used as a
number.  A malformed freshness lifetime counts as zero, so the response is stale.

``decide_cache_action`` combines request and response directives with the
timing information (``Date``, ``Age``, request/response/now times) to choose one
of four deterministic actions:

* ``store_fresh``  - the stored response is fresh and may be served.
* ``serve_stale``  - the response is stale but within ``stale-while-revalidate``.
* ``revalidate``   - the response must be validated with the origin first.
* ``bypass``       - the response must not be stored or served from the cache.

Shared caches use ``s-maxage`` when it is present and valid.  A malformed
``s-maxage`` in a shared cache does not fall back to ``max-age``.  Private caches
ignore ``s-maxage`` entirely, malformed or not.

Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "AGE_CLAMP",
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"

AGE_CLAMP = 2**31

_DELTA_RE = re.compile(r"[0-9]+")

HeaderValue = Union[None, str, Iterable[str]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the lower-case names of directives whose value was
    missing or invalid.  A directive is never present in both its valid field
    and ``malformed``.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    malformed: frozenset = field(default_factory=frozenset)


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the clamped integer for a delta-seconds value, or ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), AGE_CLAMP)


def _join_values(header: HeaderValue) -> str:
    if header is None:
        return ""
    if isinstance(header, str):
        return header
    return ",".join(header)


def _split_directives(text: str) -> list[tuple[str, Optional[str]]]:
    """Split a Cache-Control value on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            buf.append(ch)
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))

    directives: list[tuple[str, Optional[str]]] = []
    for part in parts:
        token = part.strip()
        if not token:
            continue
        if "=" in token:
            name, _, value = token.partition("=")
            directives.append((name.strip().lower(), value.strip()))
        else:
            directives.append((token.lower(), None))
    return directives


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a Cache-Control header value (or several header lines) safely."""
    values: dict[str, object] = {}
    malformed: set[str] = set()

    def _set_delta(name: str, raw: Optional[str]) -> None:
        number = parse_delta_seconds(raw)
        if number is None or name in malformed:
            malformed.add(name)
            values.pop(name, None)
            return
        if name in values and values[name] != number:
            # Conflicting duplicates cannot be trusted: treat as malformed.
            malformed.add(name)
            values.pop(name, None)
            return
        values[name] = number

    def _set_flag(name: str) -> None:
        values[name] = True

    for name, raw in _split_directives(_join_values(header)):
        if name in ("max-age", "s-maxage", "stale-while-revalidate"):
            _set_delta(name, raw)
        elif name in ("no-cache", "private"):
            # An optional field-name list is accepted; the directive still applies
            # to the whole response, which is the conservative reading.
            _set_flag(name)
        elif name in ("no-store", "public", "must-revalidate", "immutable"):
            _set_flag(name)

    return CacheControl(
        max_age=values.get("max-age"),  # type: ignore[arg-type]
        s_maxage=values.get("s-maxage"),  # type: ignore[arg-type]
        stale_while_revalidate=values.get("stale-while-revalidate"),  # type: ignore[arg-type]
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        private=bool(values.get("private")),
        public=bool(values.get("public")),
        must_revalidate=bool(values.get("must-revalidate")),
        immutable=bool(values.get("immutable")),
        malformed=frozenset(malformed),
    )


def _parse_age_header(header: HeaderValue) -> tuple[Optional[int], bool]:
    """Return ``(age_seconds, malformed)`` for the ``Age`` header.

    An absent header is ``(None, False)``.  Multiple header lines are only valid
    when they all carry the same value.
    """
    if header is None:
        return None, False
    lines = [header] if isinstance(header, str) else list(header)
    if not lines:
        return None, False
    numbers = [parse_delta_seconds(line) for line in lines]
    if any(n is None for n in numbers) or len(set(numbers)) != 1:
        return None, True
    return numbers[0], False


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response's directives.

    Shared caches prefer a valid ``s-maxage``; a malformed one yields zero rather
    than falling back to ``max-age``.  Private caches ignore ``s-maxage``.  A
    response with no usable explicit lifetime has a lifetime of zero.
    """
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.malformed:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age: HeaderValue = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    ``date`` is the origin ``Date`` header as epoch seconds.  When it is absent
    the response time is used.  A malformed ``Age`` header yields infinity so the
    response is never treated as fresh.
    """
    age_value, age_malformed = _parse_age_header(age)
    if age_malformed:
        return math.inf
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    corrected_age_value = (age_value or 0) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide_cache_action`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def decide_cache_action(
    *,
    request_cache_control: HeaderValue = None,
    response_cache_control: HeaderValue = None,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age: HeaderValue = None,
    authorization: bool = False,
) -> CacheDecision:
    """Choose the cache action for a stored response and a new request.

    Precedence: ``no-store`` (request or response) forces ``bypass``; a
    ``private`` response is bypassed by shared caches; ``no-cache`` (request or
    response) forces ``revalidate``; a malformed request ``max-age`` is treated
    as zero.  Otherwise the response is fresh when its current age is below its
    freshness lifetime and within the request ``max-age``; a stale response may
    be served only within its ``stale-while-revalidate`` window.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age_now = current_age(
        response_time=response_time,
        request_time=request_time,
        now=now,
        date=date,
        age=age,
    )

    def _decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_now)

    if req.no_store:
        return _decision(BYPASS, "request no-store")
    if resp.no_store:
        return _decision(BYPASS, "response no-store")
    if shared and resp.private:
        return _decision(BYPASS, "private response in shared cache")
    if shared and authorization and not (
        resp.public or resp.must_revalidate or resp.s_maxage is not None
    ):
        return _decision(BYPASS, "authorized request in shared cache")

    if req.no_cache:
        return _decision(REVALIDATE, "request no-cache")
    if resp.no_cache:
        return _decision(REVALIDATE, "response no-cache")
    if math.isinf(age_now):
        return _decision(REVALIDATE, "malformed Age header")

    if "max-age" in req.malformed:
        request_limit: Optional[int] = 0
    else:
        request_limit = req.max_age
    within_request_limit = request_limit is None or age_now <= request_limit

    if age_now < lifetime and within_request_limit:
        return _decision(STORE_FRESH, "fresh")

    if within_request_limit and not resp.must_revalidate:
        swr = resp.stale_while_revalidate
        staleness = age_now - lifetime
        if swr is not None and staleness <= swr:
            return _decision(SERVE_STALE, "stale within stale-while-revalidate")

    if not within_request_limit:
        return _decision(REVALIDATE, "request max-age exceeded")
    return _decision(REVALIDATE, "stale")
