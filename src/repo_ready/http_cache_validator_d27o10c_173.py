"""RFC 9111 Cache-Control parsing and cache freshness decisions.

Pure standard library.  The public surface is:

:func:`parse_cache_control`
    Parse a request or response ``Cache-Control`` header (a string, a list of
    header values, or ``None``) into a :class:`CacheControl`.  Directive names
    are matched case-insensitively.
:func:`parse_age_header`
    Parse an ``Age`` header value into whole seconds.
:func:`freshness_lifetime`
    Freshness lifetime of a response for a shared or a private cache.
:func:`current_age`
    Current age of a stored response.
:func:`decide_cache_action`
    Deterministic action for a cache: ``store_fresh``, ``revalidate``,
    ``serve_stale`` or ``bypass``.

Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``
and ``Age``) must be made only of the digits 0 to 9, optionally inside double
quotes.  A value missing, negative or containing anything else is
*malformed*.  Malformed values never crash the parser: they are recorded in
:attr:`CacheControl.malformed` and the response is treated as stale.  Values
above ``2**31`` count as ``2**31``.

Rules applied (RFC 9111 section 3, 4.2 and 5.2; RFC 5861 for
``stale-while-revalidate``):

* ``no-store`` on either the request or the response wins over everything
  else and yields ``bypass``.
* A shared cache never stores a ``private`` response (``bypass``).  A private
  cache ignores ``s-maxage`` entirely, malformed or not.
* In a shared cache ``s-maxage`` overrides ``max-age``.  A malformed
  ``s-maxage`` does not fall back to ``max-age``: the lifetime is 0.
* ``no-cache`` on either side forces revalidation.  A qualified ``no-cache``
  or ``private`` (with field names) is treated conservatively as unqualified.
* ``immutable`` responses that are still fresh are not revalidated because of
  a client reload (request ``no-cache``).
* A stale response may be served while revalidating only inside its
  ``stale-while-revalidate`` window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DIGITS = frozenset("0123456789")
_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

_MALFORMED = object()

HeaderInput = Union[None, str, bytes, Iterable[str], "CacheControl"]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are whole seconds
    or ``None`` when absent or malformed.  ``malformed`` holds the names of
    the seconds-valued directives whose value was malformed.  ``unknown``
    holds the names of directives that are not interpreted.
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
    unknown: tuple = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _coerce_header(value: HeaderInput) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("latin-1")
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return ",".join(_coerce_header(item) for item in value)
    return str(value)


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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            else:
                out.append(ch)
        return "".join(out)
    return value


def _parse_seconds(raw: Optional[str]) -> object:
    """Return the clamped integer, or ``_MALFORMED``."""
    if raw is None:
        return _MALFORMED
    value = _unquote(raw.strip()).strip()
    if not value or not all(ch in _DIGITS for ch in value):
        return _MALFORMED
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(value: HeaderInput) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    Never raises for malformed input; problems are reported through
    :attr:`CacheControl.malformed`.
    """
    text = _coerce_header(value)
    seconds: dict[str, object] = {}
    flags: set[str] = set()
    unknown: list[str] = []

    for token in _split_directives(text):
        token = token.strip()
        if not token:
            continue
        name, has_value, raw_value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _SECONDS_DIRECTIVES:
            parsed = _parse_seconds(raw_value if has_value else None)
            if name in seconds:
                previous = seconds[name]
                if previous is _MALFORMED or parsed is _MALFORMED or previous != parsed:
                    seconds[name] = _MALFORMED
            else:
                seconds[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        else:
            unknown.append(name)

    def _secs(name: str) -> Optional[int]:
        got = seconds.get(name)
        return None if got is None or got is _MALFORMED else int(got)  # type: ignore[arg-type]

    malformed = frozenset(
        name for name, got in seconds.items() if got is _MALFORMED
    )
    return CacheControl(
        max_age=_secs("max-age"),
        s_maxage=_secs("s-maxage"),
        stale_while_revalidate=_secs("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=malformed,
        unknown=tuple(unknown),
    )


def parse_age_header(value: HeaderInput) -> int:
    """Return the ``Age`` header in seconds; malformed values count as 0."""
    parsed = _parse_seconds(_coerce_header(value) or None)
    return 0 if parsed is _MALFORMED else int(parsed)  # type: ignore[arg-type]


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds for a shared or private cache.

    A shared cache uses ``s-maxage`` when it is present and valid, and
    ``max-age`` otherwise.  A malformed ``s-maxage`` gives 0.  A private cache
    uses ``max-age`` only.  With no usable directive the lifetime is 0.
    """
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed or cc.max_age is None:
        return 0
    return cc.max_age


def current_age(*, age_header: HeaderInput, response_time: float, now: float) -> int:
    """Apparent age from the ``Age`` header plus time resident in the cache."""
    resident = max(0, int(now - response_time))
    return parse_age_header(age_header) + resident


def decide_cache_action(
    response: HeaderInput,
    *,
    request: HeaderInput = None,
    shared: bool = True,
    age_header: HeaderInput = None,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache does with a response.

    ``response`` and ``request`` may be header strings or parsed
    :class:`CacheControl` objects.  ``response_time`` and ``now`` are in the
    same clock units (seconds).  The result is deterministic for the same
    inputs.
    """
    resp = response if isinstance(response, CacheControl) else parse_cache_control(response)
    req = request if isinstance(request, CacheControl) else parse_cache_control(request)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(age_header=age_header, response_time=response_time, now=now)

    def done(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or resp.no_store:
        return done(ACTION_BYPASS, "no-store")
    if shared and resp.private:
        return done(ACTION_BYPASS, "private-response-in-shared-cache")
    if resp.no_cache:
        return done(ACTION_REVALIDATE, "no-cache")
    if "max-age" in req.malformed:
        return done(ACTION_REVALIDATE, "malformed-request-max-age")
    if req.max_age is not None and age > req.max_age:
        return done(ACTION_REVALIDATE, "request-max-age-exceeded")

    fresh = age < lifetime
    if fresh:
        if req.no_cache and not resp.immutable:
            return done(ACTION_REVALIDATE, "request-no-cache")
        return done(ACTION_STORE_FRESH, "fresh")

    if req.no_cache:
        return done(ACTION_REVALIDATE, "request-no-cache")
    swr = 0 if "stale-while-revalidate" in resp.malformed else (resp.stale_while_revalidate or 0)
    if swr > 0 and age - lifetime < swr:
        return done(ACTION_SERVE_STALE, "stale-while-revalidate")
    return done(ACTION_REVALIDATE, "stale")
