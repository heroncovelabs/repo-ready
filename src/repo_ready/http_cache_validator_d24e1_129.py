"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  The public entry points are:

:func:`parse_cache_control`
    Parse a request or response ``Cache-Control`` header value into a
    :class:`CacheControl`.  Directive names are matched case-insensitively.
    Malformed delta-seconds values never raise; the directive is recorded in
    :attr:`CacheControl.malformed` instead.

:func:`parse_delta_seconds`
    Parse a delta-seconds value (``1*DIGIT``, optionally quoted).  Values
    above ``2**31`` count as ``2**31`` (RFC 9111, section 1.2.2).  Negative,
    signed, fractional, empty or otherwise non-digit values return ``None``.

:func:`freshness_lifetime`
    Freshness lifetime of a response for a shared or private cache
    (RFC 9111, section 4.2.1).

:func:`current_age`
    Current age of a stored response (RFC 9111, section 4.2.3).

:func:`decide`
    Deterministic cache action for a request/response pair: one of
    ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

Malformed-value policy
----------------------
* A malformed ``max-age`` makes the response stale (lifetime 0).
* In a shared cache a malformed ``s-maxage`` makes the response stale and
  does *not* fall back to ``max-age``.  A private cache ignores ``s-maxage``
  whether or not it is well formed.
* A malformed ``stale-while-revalidate`` grants no stale-serving window.
* A malformed ``Age`` header is treated as the maximum age, so the stored
  response is stale.
* A malformed request ``max-age`` is treated as ``max-age=0``, which forces
  revalidation.
* Repeated directives with conflicting values are malformed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "AGE_MAX",
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Largest delta-seconds value; larger values are clamped to this.
AGE_MAX = 2**31

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

HeaderValue = Optional[Union[str, Iterable[str]]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent or malformed; use :attr:`malformed` to tell the two apart.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, clamped to :data:`AGE_MAX`.

    Accepts only ASCII digits, optionally surrounded by double quotes.
    Returns ``None`` for missing, empty, negative, signed, fractional or
    otherwise malformed input.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    text = text.lstrip("0") or "0"
    if len(text) > len(str(AGE_MAX)):
        return AGE_MAX
    return min(int(text), AGE_MAX)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    items: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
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
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    items.append("".join(buf))
    return [item.strip() for item in items if item.strip()]


def _join_header(value: HeaderValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ", ".join(str(part) for part in value)


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` value (string, list of strings, or ``None``).

    Never raises on malformed input.  Unknown directives are ignored.
    """
    values: dict[str, int] = {}
    flags: set[str] = set()
    malformed: set[str] = set()

    for item in _split_directives(_join_header(value)):
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(raw) if sep else None
            if parsed is None or name in malformed or (
                name in values and values[name] != parsed
            ):
                malformed.add(name)
                values.pop(name, None)
            else:
                values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            # A field-name argument (e.g. private="Set-Cookie") is treated as
            # the whole directive, which is the conservative reading.
            flags.add(name)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, shared: bool) -> int:
    """Freshness lifetime in seconds (0 means stale immediately).

    Shared caches use ``s-maxage`` in preference to ``max-age``; a malformed
    ``s-maxage`` yields 0 without falling back.  Private caches ignore
    ``s-maxage`` entirely.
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


def current_age(
    age_header: HeaderValue,
    response_time: int,
    now: int,
) -> int:
    """Current age: the ``Age`` header value plus time resident in the cache.

    A missing ``Age`` counts as 0; a malformed one counts as :data:`AGE_MAX`.
    """
    text = _join_header(age_header).strip()
    if not text:
        initial = 0
    else:
        initial = parse_delta_seconds(text)
        if initial is None:
            initial = AGE_MAX
    resident = max(0, int(now) - int(response_time))
    return initial + resident


def decide(
    request_cache_control: HeaderValue,
    response_cache_control: HeaderValue,
    *,
    shared: bool,
    age_header: HeaderValue = None,
    response_time: int = 0,
    now: int = 0,
) -> CacheDecision:
    """Decide what a cache does with a stored or incoming response.

    Precedence:

    1. ``no-store`` on the request or response, or ``private`` in a shared
       cache: ``bypass``.
    2. ``no-cache`` on the response or request: ``revalidate``.
    3. Age within the freshness lifetime (and within the request
       ``max-age``): ``store_fresh``.
    4. Stale, but within ``stale-while-revalidate`` of the response: ``serve_stale``.
    5. Otherwise: ``revalidate``.
    """
    req = parse_cache_control(request_cache_control)
    res = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(res, shared)
    age = current_age(age_header, response_time, now)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store:
        return result("bypass", "request-no-store")
    if res.no_store:
        return result("bypass", "response-no-store")
    if shared and res.private:
        return result("bypass", "private-response-in-shared-cache")
    if res.no_cache:
        return result("revalidate", "response-no-cache")
    if req.no_cache:
        return result("revalidate", "request-no-cache")

    if "max-age" in req.malformed:
        request_limit: Optional[int] = 0
    else:
        request_limit = req.max_age

    if request_limit is not None and age > request_limit:
        return result("revalidate", "request-max-age-exceeded")

    if age < lifetime:
        return result("store_fresh", "fresh")

    overshoot = age - lifetime
    window = res.stale_while_revalidate or 0
    if window > 0 and overshoot <= window:
        return result("serve_stale", "stale-while-revalidate")
    return result("revalidate", "stale")
