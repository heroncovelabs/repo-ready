"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns one or more ``Cache-Control`` header values into a
:class:`CacheControl` record.  Directive names are matched case-insensitively,
quoted-string values are unquoted, and delta-seconds values are validated.

Delta-seconds rules (RFC 9111, 1.2.2):

* Values made only of ASCII digits (optionally wrapped in quotes) are valid.
  Anything larger than ``2**31`` is clamped to ``2**31``.
* Missing, negative, non-integer or otherwise malformed values are *malformed*.
  A malformed value is never trusted: a malformed ``s-maxage`` gives a
  freshness lifetime of zero in a shared cache, and a malformed ``max-age``
  gives zero as well.  A malformed ``s-maxage`` does not fall back to
  ``max-age``.  A private cache ignores ``s-maxage`` entirely.
* Conflicting repeated values for the same delta-seconds directive are malformed.

``evaluate_cache`` combines request and response directives with the stored
response's timing data (RFC 9111, 4.2) and returns one of four deterministic
actions:

* ``bypass``: the response must neither be stored nor served from cache.
* ``store_fresh``: the response is fresh and may be stored and served.
* ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating.
* ``revalidate``: the response must be validated with the origin first.

Only the standard library is used.  Freshness lifetime comes from
``max-age``/``s-maxage``; ``Expires`` is not consulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_BYPASS = "bypass"
ACTION_STORE_FRESH = "store_fresh"
ACTION_SERVE_STALE = "serve_stale"
ACTION_REVALIDATE = "revalidate"

HeaderInput = Union[None, str, Iterable[str]]

_DIGITS_RE = re.compile(r"[0-9]+")
_BOOLEAN_DIRECTIVES = {
    "no-cache",
    "no-store",
    "must-revalidate",
    "immutable",
    "private",
    "public",
    "only-if-cached",
}
_DELTA_DIRECTIVES = {"max-age", "s-maxage", "stale-while-revalidate"}


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the clamped integer for a delta-seconds value, or ``None`` if malformed.

    The value may be wrapped in double quotes and surrounding whitespace is
    ignored.  Only ASCII digits are accepted, so signs, decimals, exponents,
    empty strings and non-ASCII digits are rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    stripped = text.lstrip("0") or "0"
    if len(stripped) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(stripped), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``*_malformed`` flags are set when the directive is present but its
    delta-seconds value is invalid.  The matching numeric field is ``None`` in
    that case.
    """

    max_age: Optional[int] = None
    max_age_malformed: bool = False
    s_maxage: Optional[int] = None
    s_maxage_present: bool = False
    s_maxage_malformed: bool = False
    stale_while_revalidate: Optional[int] = None
    stale_while_revalidate_malformed: bool = False
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    only_if_cached: bool = False


def _split_elements(text: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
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


def _unquote(value: str) -> str:
    """Remove the quotes and backslash escapes of a well-formed quoted-string."""
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return value


def _iter_headers(value: HeaderInput) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)]


def parse_cache_control(value: HeaderInput) -> CacheControl:
    """Parse a Cache-Control header value (or several header lines) into a record.

    Never raises for malformed input; malformed delta-seconds values set the
    matching ``*_malformed`` flag instead.
    """
    entries: dict[str, list[Optional[str]]] = {}
    for header in _iter_headers(value):
        for element in _split_elements(header):
            element = element.strip()
            if not element:
                continue
            if "=" in element:
                name, _, raw = element.partition("=")
                name = name.strip().lower()
                arg: Optional[str] = _unquote(raw.strip())
            else:
                name = element.lower()
                arg = None
            if not name:
                continue
            entries.setdefault(name, []).append(arg)

    def flag(name: str) -> bool:
        return name in entries

    def delta(name: str) -> tuple[Optional[int], bool]:
        """Return (value, malformed) for a delta-seconds directive."""
        if name not in entries:
            return None, False
        raws = entries[name]
        if len(set(raws)) > 1:
            return None, True
        parsed = parse_delta_seconds(raws[0])
        return parsed, parsed is None

    max_age, max_age_bad = delta("max-age")
    s_maxage, s_maxage_bad = delta("s-maxage")
    swr, swr_bad = delta("stale-while-revalidate")

    return CacheControl(
        max_age=max_age,
        max_age_malformed=max_age_bad,
        s_maxage=s_maxage,
        s_maxage_present=flag("s-maxage"),
        s_maxage_malformed=s_maxage_bad,
        stale_while_revalidate=swr,
        stale_while_revalidate_malformed=swr_bad,
        no_cache=flag("no-cache"),
        no_store=flag("no-store"),
        must_revalidate=flag("must-revalidate"),
        immutable=flag("immutable"),
        private=flag("private"),
        public=flag("public"),
        only_if_cached=flag("only-if-cached"),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a parsed response.

    Shared caches use ``s-maxage`` when it is present; a malformed ``s-maxage``
    yields zero and never falls back to ``max-age``.  Private caches ignore
    ``s-maxage``.  A malformed or missing ``max-age`` yields zero.
    """
    if shared and response.s_maxage_present:
        if response.s_maxage_malformed or response.s_maxage is None:
            return 0
        return response.s_maxage
    if response.max_age_malformed or response.max_age is None:
        return 0
    return response.max_age


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: HeaderInput = None,
) -> float:
    """Return the current age of a stored response (RFC 9111, 4.2.3).

    ``date``, ``response_time``, ``request_time`` and ``now`` are epoch seconds.
    ``age_header`` is the raw ``Age`` header.  An absent ``Age`` counts as zero;
    a malformed one counts as ``MAX_DELTA_SECONDS`` so the response is treated
    as stale.  A missing ``date`` gives zero apparent age.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0

    values = _iter_headers(age_header)
    if not values:
        age_value = 0
    else:
        parsed = [parse_delta_seconds(v) for v in values]
        if any(p is None for p in parsed) or len(set(parsed)) > 1:
            age_value = MAX_DELTA_SECONDS
        else:
            age_value = parsed[0]

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`evaluate_cache`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def evaluate_cache(
    *,
    request_cache_control: HeaderInput,
    response_cache_control: HeaderInput,
    shared: bool,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: HeaderInput = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or the response -> ``revalidate``.
    4. Fresh (``current_age < lifetime``) and within the request ``max-age``
       -> ``store_fresh``.  A malformed request ``max-age`` forces revalidation.
    5. Stale, not ``must-revalidate``, and within ``stale-while-revalidate``
       -> ``serve_stale``.  A malformed ``stale-while-revalidate`` counts as 0.
    6. Otherwise -> ``revalidate``.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        response_time=response_time,
        request_time=request_time,
        now=now,
        date=date,
        age_header=age_header,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if req.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")

    if age < lifetime:
        if req.max_age_malformed:
            return result(ACTION_REVALIDATE, "malformed request max-age")
        if req.max_age is not None and age > req.max_age:
            return result(ACTION_REVALIDATE, "older than request max-age")
        return result(ACTION_STORE_FRESH, "fresh")

    if resp.must_revalidate:
        return result(ACTION_REVALIDATE, "stale and must-revalidate")
    swr = 0 if resp.stale_while_revalidate_malformed else (resp.stale_while_revalidate or 0)
    if swr > 0 and (age - lifetime) < swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
