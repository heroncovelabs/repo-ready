"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
``CacheControl`` record. Directive names are case-insensitive. Numeric
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) accept
digits 0-9 only, optionally inside quotes. A value that is missing, negative
or otherwise non-numeric is *malformed*: it is never read as a number and its
name is recorded in ``CacheControl.malformed``. Values above ``2**31`` are
clamped to ``2**31`` (RFC 9111, 1.2.2). Parsing never raises on bad input.

``freshness_lifetime`` implements RFC 9111 4.2.1 for shared and private
caches. A shared cache uses ``s-maxage`` when it is present, even if
malformed; a malformed value counts as zero, so the response is stale and
``max-age`` is not used as a fallback. A private cache ignores ``s-maxage``.

``current_age`` implements RFC 9111 4.2.3. A malformed ``Age`` header yields
``None``, meaning the age is unknown.

``decide_action`` maps a stored response and a request to one of four actions:

* ``bypass``: do not use or store the response (``no-store`` on either side,
  or a ``private`` response in a shared cache).
* ``store_fresh``: the response is fresh and may be served from the cache.
* ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window and may be served while revalidating.
* ``revalidate``: the response must be validated with the origin first.

``no-store`` takes precedence over every other directive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union

MAX_DELTA_SECONDS = 2**31

_NUMERIC_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "private", "public", "immutable", "must-revalidate"})


class CacheAction(str, Enum):
    BYPASS = "bypass"
    STORE_FRESH = "store_fresh"
    SERVE_STALE = "serve_stale"
    REVALIDATE = "revalidate"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives. Numeric fields are ``None`` when absent or malformed."""

    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    malformed: frozenset = field(default_factory=frozenset)
    unknown: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    reason: str
    freshness_lifetime: Optional[int] = None
    current_age: Optional[int] = None


HeaderInput = Union[None, str, CacheControl]


def _parse_delta(value: Optional[str]) -> Optional[int]:
    """Return the clamped delta-seconds for a digits-only value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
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
    return [p.strip() for p in parts if p.strip()]


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value. ``None`` or empty means no directives."""
    if not header or not isinstance(header, str):
        return CacheControl()

    flags = {name: False for name in _FLAG_DIRECTIVES}
    numbers: dict[str, Optional[int]] = {}
    malformed: set[str] = set()
    unknown: set[str] = set()

    for token in _split_directives(header):
        name, sep, raw_value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _FLAG_DIRECTIVES:
            # A field-qualified no-cache is treated as a plain no-cache, the
            # conservative reading.
            flags[name] = True
            continue
        if name in _NUMERIC_DIRECTIVES:
            value = _parse_delta(raw_value) if sep else None
            if value is None:
                malformed.add(name)
                continue
            if name in numbers and numbers[name] != value:
                # Conflicting duplicates cannot be trusted.
                malformed.add(name)
                continue
            numbers[name] = value
            continue
        unknown.add(name)

    # A name seen as malformed stays malformed even if a later copy is valid.
    for name in malformed:
        numbers.pop(name, None)

    return CacheControl(
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        must_revalidate=flags["must-revalidate"],
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def _as_control(value: HeaderInput) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(response: HeaderInput, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111, 4.2.1)."""
    cc = _as_control(response)
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    age_header: Optional[str],
    date: Optional[float],
    request_time: float,
    response_time: float,
    now: float,
) -> Optional[int]:
    """Return the current age in seconds (RFC 9111, 4.2.3).

    Times are epoch seconds. ``date`` is the origin Date value; when it is
    missing, ``response_time`` is used. A missing ``Age`` header counts as 0.
    A malformed ``Age`` header returns ``None`` (the age is unknown).
    """
    if age_header is None:
        age_value: float = 0
    else:
        parsed = _parse_delta(age_header)
        if parsed is None:
            return None
        age_value = parsed

    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(math.floor(corrected_initial_age + resident_time))


def decide_action(
    response: HeaderInput,
    request: HeaderInput = None,
    *,
    shared: bool,
    age: Optional[int],
) -> CacheDecision:
    """Decide what a cache does with a stored response for a request.

    ``age`` is the current age from ``current_age``. ``None`` means the age is
    unknown, so the response must be revalidated.
    """
    res = _as_control(response)
    req = _as_control(request)

    if req.no_store:
        return CacheDecision(CacheAction.BYPASS, "request no-store")
    if res.no_store:
        return CacheDecision(CacheAction.BYPASS, "response no-store")
    if shared and res.private:
        return CacheDecision(CacheAction.BYPASS, "private response in shared cache")

    lifetime = freshness_lifetime(res, shared=shared)
    if req.no_cache:
        return CacheDecision(CacheAction.REVALIDATE, "request no-cache", lifetime, age)
    if res.no_cache:
        return CacheDecision(CacheAction.REVALIDATE, "response no-cache", lifetime, age)
    if age is None:
        return CacheDecision(CacheAction.REVALIDATE, "malformed Age", lifetime, None)

    if "max-age" in req.malformed:
        return CacheDecision(CacheAction.REVALIDATE, "malformed request max-age", lifetime, age)
    if req.max_age is not None and age > req.max_age:
        return CacheDecision(CacheAction.REVALIDATE, "request max-age exceeded", lifetime, age)

    if age < lifetime:
        return CacheDecision(CacheAction.STORE_FRESH, "fresh", lifetime, age)

    swr = 0 if "stale-while-revalidate" in res.malformed else (res.stale_while_revalidate or 0)
    if not res.must_revalidate and age < lifetime + swr:
        return CacheDecision(CacheAction.SERVE_STALE, "stale-while-revalidate window", lifetime, age)
    return CacheDecision(CacheAction.REVALIDATE, "stale", lifetime, age)
