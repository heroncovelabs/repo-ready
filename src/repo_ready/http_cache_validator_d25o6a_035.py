"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns one or more
``Cache-Control`` header values into a :class:`CacheControl`.
:func:`decide` combines request and response headers with the cache's
timestamps and returns a :class:`CacheDecision` whose ``action`` is one of:

``store_fresh``
    The response may be stored and used without contacting the origin.
``revalidate``
    A stored response must be validated with the origin before use.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window,
    so it may be served while a revalidation runs in the background.
``bypass``
    The cache must neither store nor use the response (``no-store``, or a
    ``private`` response in a shared cache).

Rules implemented (RFC 9111 section 1.2.2 and section 4.2):

* Directive names are case-insensitive.  Values may be quoted.
* A delta-seconds value is one or more ASCII digits ``0``-``9``.  Values above
  ``2**31`` count as ``2**31``.
* A directive is *malformed* when its value is missing, empty, negative or
  contains anything but digits (after optional quotes and whitespace).  The
  same directive repeated with different values is also malformed.
* A malformed ``max-age`` or ``s-maxage`` gives a freshness lifetime of zero,
  so the response is stale.  In a shared cache a malformed ``s-maxage`` does
  not fall back to ``max-age``.  A private cache ignores ``s-maxage``
  altogether, malformed or not.
* A malformed ``stale-while-revalidate`` allows no stale serving.
* A malformed ``Age`` response header makes the response count as maximally
  old, so it is stale.  A malformed request ``max-age`` forces revalidation.
"""

from __future__ import annotations

import dataclasses
import email.utils
import re
from collections.abc import Iterable, Mapping
from typing import Optional, Union

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DIGITS = re.compile(r"[0-9]+")
_AGE_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")

HeaderValue = Union[str, Iterable[str], None]


@dataclasses.dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` hold the clamped
    integer value, or ``None`` when absent or malformed.  Malformed directive
    names are listed in ``malformed``.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    malformed: frozenset = frozenset()

    def has_malformed(self, name: str) -> bool:
        return name in self.malformed


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`."""

    action: str
    reason: str
    shared: bool
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the clamped delta-seconds value, or ``None`` when malformed.

    ``value`` may be surrounded by double quotes and whitespace.  Anything
    other than ASCII digits (including a sign, a decimal point or an empty
    string) gives ``None``.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        if char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _as_header_list(value: HeaderValue) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)]


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse one ``Cache-Control`` value or an iterable of them.

    Never raises for malformed input; problems are recorded in ``malformed``.
    """
    seen: dict[str, list[Optional[str]]] = {}
    flags: set[str] = set()
    malformed: set[str] = set()

    for header in _as_header_list(value):
        for raw in _split_directives(header):
            item = raw.strip()
            if not item:
                continue
            name, sep, arg = item.partition("=")
            name = name.strip().lower()
            if not name:
                continue
            if sep:
                arg_text: Optional[str] = arg.strip()
            else:
                arg_text = None

            if name in _AGE_NAMES:
                seen.setdefault(name, []).append(arg_text)
            else:
                flags.add(name)

    values: dict[str, Optional[int]] = {}
    for name in _AGE_NAMES:
        occurrences = seen.get(name)
        if not occurrences:
            continue
        parsed = [parse_delta_seconds(arg) for arg in occurrences]
        if any(item is None for item in parsed) or len(set(parsed)) > 1:
            malformed.add(name)
            values[name] = None
        else:
            values[name] = parsed[0]

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a parsed response.

    Zero means no explicit lifetime is usable, so the response is stale.
    """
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


def _header_lookup(headers: Optional[Mapping[str, HeaderValue]], name: str) -> HeaderValue:
    if not headers:
        return None
    wanted = name.lower()
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == wanted:
            return value
    return None


def _parse_date(value: HeaderValue) -> Optional[float]:
    texts = _as_header_list(value)
    if len(texts) != 1:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(texts[0].strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def current_age(
    response_headers: Mapping[str, HeaderValue],
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    A missing or unparseable ``Date`` is taken to equal ``response_time``.
    A malformed ``Age`` header counts as ``2**31`` seconds.
    """
    date_value = _parse_date(_header_lookup(response_headers, "Date"))
    date = date_value if date_value is not None else response_time
    apparent_age = max(0.0, response_time - date)

    age_texts = _as_header_list(_header_lookup(response_headers, "Age"))
    if age_texts:
        ages = [parse_delta_seconds(text) for text in age_texts]
        if any(age is None for age in ages) or len(set(ages)) > 1:
            age_value = MAX_DELTA_SECONDS
        else:
            age_value = ages[0]
    else:
        age_value = 0

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_headers: Mapping[str, HeaderValue],
    response_headers: Mapping[str, HeaderValue],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache should do with a response.

    ``shared`` selects shared-cache rules (``s-maxage`` applies, ``private``
    responses are not stored).  Timestamps are epoch seconds.  The checks run
    in a fixed order: bypass, then forced revalidation, then freshness, then
    stale-while-revalidate, then revalidation.
    """
    req = parse_cache_control(_header_lookup(request_headers, "Cache-Control"))
    resp = parse_cache_control(_header_lookup(response_headers, "Cache-Control"))
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        response_headers,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(
            action=action,
            reason=reason,
            shared=shared,
            freshness_lifetime=lifetime,
            current_age=age,
        )

    if req.no_store:
        return result(BYPASS, "request no-store")
    if resp.no_store:
        return result(BYPASS, "response no-store")
    if shared and resp.private:
        return result(BYPASS, "private response in shared cache")

    if req.no_cache:
        return result(REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache")
    if req.has_malformed("max-age"):
        return result(REVALIDATE, "malformed request max-age")

    fresh = age < lifetime
    if fresh:
        if req.max_age is not None and age > req.max_age:
            return result(REVALIDATE, "older than request max-age")
        if resp.immutable:
            return result(STORE_FRESH, "fresh immutable response")
        return result(STORE_FRESH, "fresh")

    stale_window = resp.stale_while_revalidate or 0
    if (
        not resp.must_revalidate
        and not resp.has_malformed("stale-while-revalidate")
        and stale_window > 0
        and age - lifetime < stale_window
    ):
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    if lifetime == 0:
        return result(REVALIDATE, "no usable freshness lifetime")
    return result(REVALIDATE, "stale")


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
]
