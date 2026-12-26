"""RFC 9111 Cache-Control parsing and cache freshness decisions.

Pure standard library.  The public surface is:

* :func:`parse_cache_control` -- turn one or more ``Cache-Control`` header
  values into a :class:`CacheControl` (directive names are case-insensitive).
* :func:`parse_delta_seconds` -- strict ``delta-seconds`` parser used for
  ``max-age``, ``s-maxage``, ``stale-while-revalidate`` and ``Age``.
* :func:`freshness_lifetime` -- freshness lifetime of a response for a
  shared or a private cache.
* :func:`current_age` -- current age of a stored response (RFC 9111 4.2.3).
* :func:`decide` -- one of ``store_fresh``, ``revalidate``, ``serve_stale``
  or ``bypass`` for a request/response pair.

Malformed input never raises.  A delta-seconds value is valid only when it is
made of the digits ``0``-``9`` (optionally inside double quotes).  Values
above ``2**31`` count as ``2**31``.  Anything else -- missing, negative,
decimal, signed, or containing other characters -- is *malformed*:

* a malformed ``max-age`` or ``s-maxage`` makes the response stale
  (freshness lifetime 0).  In a shared cache a malformed ``s-maxage`` does
  not fall back to ``max-age``; a private cache ignores ``s-maxage``
  entirely, malformed or not.
* a malformed ``stale-while-revalidate`` grants no stale window.
* a malformed ``Age`` header is treated as ``2**31`` (the response is stale).
* a malformed request ``max-age`` requires revalidation.

Repeated delta-seconds directives must agree; otherwise they are malformed.
Field-list forms such as ``no-cache="Set-Cookie"`` or ``private="x"`` are
treated conservatively as the whole-response form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "Decision",
    "DELTA_SECONDS_MAX",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

DELTA_SECONDS_MAX = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "public",
        "private",
        "immutable",
        "must-revalidate",
        "proxy-revalidate",
    }
)
_DIGITS = frozenset("0123456789")


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, or ``None`` when it is malformed.

    The value may be surrounded by double quotes.  Surrounding whitespace is
    ignored.  Values above ``2**31`` are clamped to ``2**31``.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not set(text) <= _DIGITS:
        return None
    return min(int(text), DELTA_SECONDS_MAX)


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1]
    return text


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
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
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent *or* malformed; names in ``malformed`` tell the two apart.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    public: bool = False
    private: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: frozenset = field(default_factory=frozenset)
    unknown: frozenset = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


def parse_cache_control(
    headers: Union[None, str, Iterable[str]],
) -> CacheControl:
    """Parse one ``Cache-Control`` value or an iterable of values.

    Never raises.  ``None`` or an empty value yields an empty
    :class:`CacheControl`.
    """
    if headers is None:
        values: list[str] = []
    elif isinstance(headers, str):
        values = [headers]
    else:
        values = [h for h in headers if isinstance(h, str)]

    seen_delta: dict[str, list[Optional[int]]] = {}
    flags: set[str] = set()
    malformed: set[str] = set()
    unknown: set[str] = set()

    for value in values:
        for directive in _split_directives(value):
            name, has_arg, raw_arg = _split_pair(directive)
            if name in _DELTA_DIRECTIVES:
                parsed = parse_delta_seconds(raw_arg) if has_arg else None
                seen_delta.setdefault(name, []).append(parsed)
            elif name in _FLAG_DIRECTIVES:
                flags.add(name)
            else:
                unknown.add(name)

    resolved: dict[str, Optional[int]] = {}
    for name, parsed_values in seen_delta.items():
        if any(v is None for v in parsed_values) or len(set(parsed_values)) != 1:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = parsed_values[0]

    return CacheControl(
        max_age=resolved.get("max-age"),
        s_maxage=resolved.get("s-maxage"),
        stale_while_revalidate=resolved.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        public="public" in flags,
        private="private" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def _split_pair(directive: str) -> tuple[str, bool, Optional[str]]:
    name, sep, arg = directive.partition("=")
    name = name.strip().lower()
    if not sep:
        return name, False, None
    arg = arg.strip()
    if not arg:
        return name, False, None
    return name, True, arg


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds for a response with directives ``cc``.

    Shared caches prefer ``s-maxage``; a malformed ``s-maxage`` yields 0 and
    never falls back to ``max-age``.  Private caches ignore ``s-maxage``.
    A malformed ``max-age`` yields 0.  Without either directive the lifetime
    is 0 (no heuristic freshness is applied).
    """
    if shared:
        if cc.is_malformed("s-maxage"):
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if cc.is_malformed("max-age"):
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: Optional[float] = None,
    date: Optional[float] = None,
    age: Union[None, str, int] = None,
) -> int:
    """Current age in whole seconds (RFC 9111 4.2.3).

    All times are epoch seconds.  ``date`` is the parsed ``Date`` header,
    ``age`` the raw ``Age`` header (or an int).  A malformed ``Age`` counts as
    ``2**31``.  Negative intervals caused by clock skew are clamped to 0.
    """
    if request_time is None:
        request_time = response_time

    if isinstance(age, int) and not isinstance(age, bool):
        age_value: Optional[int] = max(0, min(age, DELTA_SECONDS_MAX))
    else:
        age_value = parse_delta_seconds(age) if age is not None else 0
        if age_value is None:
            age_value = DELTA_SECONDS_MAX

    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class Decision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def decide(
    request: Union[None, str, Iterable[str], CacheControl],
    response: Union[None, str, Iterable[str], CacheControl],
    *,
    shared: bool,
    age: int,
) -> Decision:
    """Choose the cache action for a stored or incoming response.

    ``age`` is the current age (see :func:`current_age`).  Precedence:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. A ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or response -> ``revalidate``.
    4. A request ``max-age`` the response cannot satisfy -> ``revalidate``.
    5. Fresh response -> ``store_fresh``.
    6. Stale, within the ``stale-while-revalidate`` window, and not
       ``must-revalidate`` (or ``proxy-revalidate`` in a shared cache)
       -> ``serve_stale``.
    7. Otherwise -> ``revalidate``.
    """
    req = request if isinstance(request, CacheControl) else parse_cache_control(request)
    resp = response if isinstance(response, CacheControl) else parse_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = max(0, int(age))

    if req.no_store:
        return Decision(ACTION_BYPASS, lifetime, age, "request no-store")
    if resp.no_store:
        return Decision(ACTION_BYPASS, lifetime, age, "response no-store")
    if shared and resp.private:
        return Decision(ACTION_BYPASS, lifetime, age, "private response in shared cache")
    if req.no_cache:
        return Decision(ACTION_REVALIDATE, lifetime, age, "request no-cache")
    if resp.no_cache:
        return Decision(ACTION_REVALIDATE, lifetime, age, "response no-cache")
    if req.is_malformed("max-age"):
        return Decision(ACTION_REVALIDATE, lifetime, age, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return Decision(ACTION_REVALIDATE, lifetime, age, "request max-age exceeded")

    if age < lifetime:
        return Decision(ACTION_STORE_FRESH, lifetime, age, "fresh")

    must_revalidate = resp.must_revalidate or (shared and resp.proxy_revalidate)
    staleness = age - lifetime
    window = resp.stale_while_revalidate or 0
    if not must_revalidate and staleness <= window and window > 0:
        return Decision(ACTION_SERVE_STALE, lifetime, age, "stale within stale-while-revalidate")
    return Decision(ACTION_REVALIDATE, lifetime, age, "stale")
