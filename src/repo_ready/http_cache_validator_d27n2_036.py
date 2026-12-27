"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

The module is pure and standard-library only:

* :func:`parse_cache_control` turns request or response ``Cache-Control``
  header values into a :class:`CacheControl`.  Directive names and values are
  matched case-insensitively and quoted-string values are unquoted.
* :func:`parse_delta_seconds` parses ``delta-seconds`` (``Age``, ``max-age``,
  ``s-maxage``, ``stale-while-revalidate``).  Values above ``2**31`` count as
  ``2**31``.  Missing, negative or non-digit values are malformed and yield
  ``None``.
* :func:`freshness_lifetime` applies the shared versus private rules.  A shared
  cache uses ``s-maxage`` when present and ignores ``max-age`` for that case; a
  private cache ignores ``s-maxage``.  A malformed governing directive gives a
  lifetime of ``0``, so the response counts as stale and does not fall back to
  ``max-age``.
* :func:`current_age` implements the RFC 9111 section 4.2.3 age calculation.
  A malformed ``Age`` header yields ``math.inf``, so the response is never
  treated as fresh.
* :func:`cache_action` returns one of :data:`STORE_FRESH`, :data:`REVALIDATE`,
  :data:`SERVE_STALE` or :data:`BYPASS`.

Nothing here performs I/O or reads clocks; the caller supplies all times.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "BYPASS",
    "CacheControl",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "cache_action",
    "current_age",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_RE = re.compile(r"[0-9]+")
_DELTA_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")

HeaderValue = Union[None, str, Iterable[str]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the names of delta-seconds directives whose value was
    missing, negative or non-digit (or that were repeated with different
    values).  ``qualified_no_cache`` marks ``no-cache="field"`` forms; they are
    treated as a full ``no_cache`` so the decision stays conservative.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: frozenset = field(default_factory=frozenset)
    unknown: frozenset = field(default_factory=frozenset)


def _join(value: HeaderValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ",".join(v for v in value if v is not None)


def _unquote(raw: str) -> str:
    """Return the content of a quoted-string, or ``raw`` when not quoted."""
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return raw


def _split_directives(text: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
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
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Parse a ``delta-seconds`` value.

    Returns ``None`` for a missing value, an empty value, a negative or
    non-digit value, or anything else that is not digits (optionally inside
    double quotes).  Values above :data:`MAX_DELTA_SECONDS` return that cap.
    """
    if value is None:
        return None
    text = _unquote(value.strip()).strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Guard against huge inputs before int() (which has a digit limit).
    if len(digits) > 10:
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value; ``None`` when missing or malformed."""
    return parse_delta_seconds(value)


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    Accepts a single string, an iterable of strings (repeated headers), or
    ``None``.  Never raises on bad input; malformed delta-seconds directives
    are recorded in :attr:`CacheControl.malformed`.
    """
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    swr: Optional[int] = None
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "private": False,
        "public": False,
        "immutable": False,
    }
    malformed: set[str] = set()
    seen_delta: dict[str, set[Optional[int]]] = {n: set() for n in _DELTA_NAMES}
    unknown: set[str] = set()

    for part in _split_directives(_join(value)):
        name, sep, raw_arg = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_NAMES:
            parsed = parse_delta_seconds(raw_arg) if sep else None
            seen_delta[name].add(parsed)
            continue
        if name in flags:
            flags[name] = True
        else:
            unknown.add(name)

    def resolve(name: str) -> Optional[int]:
        values = seen_delta[name]
        if not values:
            return None
        if None in values or len(values) > 1:
            # Missing/malformed, or repeated with conflicting values.
            malformed.add(name)
            return None
        return next(iter(values))

    max_age = resolve("max-age")
    s_maxage = resolve("s-maxage")
    swr = resolve("stale-while-revalidate")
    # stale-while-revalidate is advisory; a malformed value is simply ignored.
    malformed.discard("stale-while-revalidate")

    return CacheControl(
        max_age=max_age,
        s_maxage=s_maxage,
        stale_while_revalidate=swr,
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def _coerce(value: Union[CacheControl, HeaderValue]) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(response: Union[CacheControl, HeaderValue], *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    Shared caches use ``s-maxage`` when it is present and valid, and private
    caches ignore it.  A malformed governing directive gives ``0``.  Without a
    usable directive the lifetime is ``0`` (no heuristic freshness here).
    """
    cc = _coerce(response)
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed or cc.max_age is None:
        return 0
    return cc.max_age


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``date`` is the parsed ``Date`` header as epoch seconds, or ``None`` when
    absent.  A present but malformed ``Age`` header returns ``math.inf``.
    """
    if age_header is not None:
        age_value = parse_age_header(age_header)
        if age_value is None:
            return math.inf
    else:
        age_value = 0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def cache_action(
    request: Union[CacheControl, HeaderValue],
    response: Union[CacheControl, HeaderValue],
    *,
    shared: bool,
    age: float,
    lifetime: Optional[int] = None,
) -> str:
    """Decide what a cache does with a stored response.

    Precedence:

    1. ``no-store`` on either side, or a ``private`` response in a shared
       cache, gives :data:`BYPASS`.  ``no-store`` wins over everything else.
    2. Fresh (``age`` below the lifetime, and within the request's
       ``max-age``) with no ``no-cache`` on either side gives
       :data:`STORE_FRESH`.
    3. ``no-cache`` on either side gives :data:`REVALIDATE`.
    4. Stale within ``stale-while-revalidate`` gives :data:`SERVE_STALE`,
       unless the response says ``must-revalidate``.
    5. Anything else gives :data:`REVALIDATE`.
    """
    req = _coerce(request)
    resp = _coerce(response)

    if req.no_store or resp.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS

    if lifetime is None:
        lifetime = freshness_lifetime(resp, shared=shared)
    fresh_limit = float(lifetime)
    if req.max_age is not None:
        fresh_limit = min(fresh_limit, float(req.max_age))

    if req.no_cache or resp.no_cache:
        return REVALIDATE
    if age < fresh_limit:
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and not resp.must_revalidate and age - fresh_limit <= swr:
        return SERVE_STALE
    return REVALIDATE
