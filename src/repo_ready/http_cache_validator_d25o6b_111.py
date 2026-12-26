"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  The public surface is:

- :func:`parse_cache_control` turns a ``Cache-Control`` header value into a
  :class:`CacheControl` (directive names are case-insensitive);
- :func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
  sections 4.2.1 and 4.2.3;
- :func:`decide` returns one of the actions ``store_fresh``, ``revalidate``,
  ``serve_stale`` or ``bypass`` as a :class:`CacheDecision`.

Rules applied:

- A delta-seconds value is a string of digits ``0``-``9``, optionally in
  double quotes.  Values above ``2**31`` count as ``2**31``.  A directive
  that is missing its value, negative, or contains anything else is
  *malformed*.  Malformed never raises; it is recorded and the response is
  treated as stale.
- A shared cache uses ``s-maxage`` when present.  A malformed ``s-maxage``
  does not fall back to ``max-age``; the response is stale.  A private
  cache ignores ``s-maxage`` entirely.
- ``no-store`` on the request or the response, or ``private`` in a shared
  cache, means the response must not be stored or served: ``bypass``.
- A malformed ``Age`` header is treated as the maximum age (stale).
- Conflicting duplicate delta-seconds directives are malformed.
"""

from __future__ import annotations

import email.utils
from dataclasses import dataclass, field
from typing import Mapping, Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "min-fresh"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "must-revalidate",
        "private",
        "public",
        "immutable",
        "proxy-revalidate",
    }
)

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_OWS = " \t"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``flags`` holds lower-cased names of valueless (or qualified) flag
    directives.  ``values`` holds valid delta-seconds directives.
    ``malformed`` holds names of delta-seconds directives whose value was
    missing, negative or not digits.
    """

    flags: frozenset = frozenset()
    values: Mapping[str, int] = field(default_factory=dict)
    malformed: frozenset = frozenset()

    def has(self, name: str) -> bool:
        return name.lower() in self.flags

    def value(self, name: str) -> Optional[int]:
        """Valid delta-seconds value, or ``None`` when absent or malformed."""
        return self.values.get(name.lower())

    def is_malformed(self, name: str) -> bool:
        return name.lower() in self.malformed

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
    def must_revalidate(self) -> bool:
        return self.has("must-revalidate") or self.has("proxy-revalidate")

    @property
    def immutable(self) -> bool:
        return self.has("immutable")


HeaderValue = Union[None, str, "list[str]", "tuple[str, ...]"]


def _join(value: HeaderValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return ", ".join(str(v) for v in value)
    except TypeError:
        return ""


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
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
        elif ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(_OWS) for p in parts if p.strip(_OWS)]


def _parse_delta(raw: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, or ``None`` when malformed."""
    if raw is None:
        return None
    text = raw.strip(_OWS)
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises."""
    text = _join(value)
    flags: set[str] = set()
    found: dict[str, list[Optional[int]]] = {}
    for part in _split_directives(text):
        name, sep, raw = part.partition("=")
        name = name.strip(_OWS).lower()
        if not name:
            continue
        if sep:
            raw_value: Optional[str] = raw.strip(_OWS)
            if raw_value == "":
                raw_value = None
        else:
            raw_value = None
        if name in _DELTA_DIRECTIVES:
            found.setdefault(name, []).append(_parse_delta(raw_value))
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        # Unknown directives are ignored (RFC 9111 section 5.2.3).

    values: dict[str, int] = {}
    malformed: set[str] = set()
    for name, parsed in found.items():
        if None in parsed or len(set(parsed)) > 1:
            malformed.add(name)
        else:
            values[name] = parsed[0]  # type: ignore[assignment]
    return CacheControl(
        flags=frozenset(flags),
        values=values,
        malformed=frozenset(malformed),
    )


def parse_age(value: HeaderValue) -> Optional[int]:
    """Parse an ``Age`` header.  ``None`` when missing or malformed."""
    text = _join(value).strip(_OWS)
    return _parse_delta(text) if text else None


def freshness_lifetime(
    cc: CacheControl,
    *,
    shared: bool,
    date: Optional[int] = None,
    expires: Optional[int] = None,
    expires_present: bool = False,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are epoch seconds.  ``expires_present`` tells
    whether an ``Expires`` header was sent at all; an invalid one is passed
    as ``expires=None`` and counts as already expired.
    """
    if shared:
        if cc.is_malformed("s-maxage"):
            return 0
        s_maxage = cc.value("s-maxage")
        if s_maxage is not None:
            return s_maxage
    if cc.is_malformed("max-age"):
        return 0
    max_age = cc.value("max-age")
    if max_age is not None:
        return max_age
    if expires_present and expires is not None and date is not None:
        return min(max(0, expires - date), MAX_DELTA_SECONDS)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age_value: Optional[int] = None,
    age_malformed: bool = False,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``age_value`` is the parsed ``Age`` header.  Pass ``age_malformed=True``
    when the header was present but could not be parsed; that counts as the
    maximum age.  ``request_time`` is accepted for interface symmetry with
    RFC 9111 but the calculation only needs ``response_time``.
    """
    del request_time  # the resident-time calculation starts at response_time
    server_date = response_time if date is None else date
    apparent_age = max(0, response_time - server_date)
    if age_malformed:
        corrected_initial_age = MAX_DELTA_SECONDS
    else:
        corrected_initial_age = max(apparent_age, age_value or 0)
    resident_time = max(0, now - response_time)
    return min(corrected_initial_age + resident_time, MAX_DELTA_SECONDS * 2)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    lifetime: int
    age: int
    reason: str


def decide(
    request_cache_control: HeaderValue,
    response_cache_control: HeaderValue,
    *,
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    expires: Optional[int] = None,
    expires_present: bool = False,
    age_value: Optional[int] = None,
    age_malformed: bool = False,
) -> CacheDecision:
    """Decide what a cache does with a stored response.

    Returns ``bypass`` when the response may not be stored or served,
    ``revalidate`` when it must be checked with the origin first,
    ``serve_stale`` when it is stale but inside its
    ``stale-while-revalidate`` window, and ``store_fresh`` when it is fresh.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)

    lifetime = freshness_lifetime(
        resp,
        shared=shared,
        date=date if date is not None else response_time,
        expires=expires,
        expires_present=expires_present,
    )
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_value=age_value,
        age_malformed=age_malformed,
    )

    if req.no_store:
        return CacheDecision("bypass", lifetime, age, "request no-store")
    if resp.no_store:
        return CacheDecision("bypass", lifetime, age, "response no-store")
    if shared and resp.private:
        return CacheDecision("bypass", lifetime, age, "private response in shared cache")

    if req.no_cache:
        return CacheDecision("revalidate", lifetime, age, "request no-cache")
    if resp.no_cache:
        return CacheDecision("revalidate", lifetime, age, "response no-cache")

    if req.is_malformed("max-age") or req.is_malformed("min-fresh"):
        return CacheDecision("revalidate", lifetime, age, "malformed request directive")
    req_max_age = req.value("max-age")
    if req_max_age is not None and age > req_max_age:
        return CacheDecision("revalidate", lifetime, age, "exceeds request max-age")
    req_min_fresh = req.value("min-fresh")
    if req_min_fresh is not None and lifetime - age < req_min_fresh:
        return CacheDecision("revalidate", lifetime, age, "insufficient request min-fresh")

    if age < lifetime:
        return CacheDecision("store_fresh", lifetime, age, "fresh")

    if resp.must_revalidate:
        return CacheDecision("revalidate", lifetime, age, "stale and must-revalidate")

    swr = resp.value("stale-while-revalidate") or 0
    staleness = age - lifetime
    if swr > 0 and staleness <= swr:
        return CacheDecision("serve_stale", lifetime, age, "stale-while-revalidate window")

    return CacheDecision("revalidate", lifetime, age, "stale")
