"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

The module has three layers:

* :func:`parse_cache_control` turns request or response ``Cache-Control``
  header values into a :class:`CacheControl`.  Directive names are matched
  case-insensitively.  Delta-second directives (``max-age``, ``s-maxage``,
  ``stale-while-revalidate``) accept only the digits ``0``-``9``, optionally
  wrapped in double quotes.  Values above ``2**31`` count as ``2**31``.
  Anything else (missing, negative, non-integer, unterminated quote) is
  *malformed*: the directive name is recorded in ``CacheControl.invalid``
  and parsing continues without raising.
* :func:`freshness_lifetime` and :func:`current_age` compute the freshness
  lifetime and the age of a stored response (RFC 9111 sections 4.2 and 4.2.3).
* :func:`decide` maps a stored response, the request directives and the
  current age to one of the actions in :data:`ACTIONS`.

Shared-cache rules: ``s-maxage`` overrides ``max-age``.  A malformed
``s-maxage`` does not fall back to ``max-age``; the response is stale.  A
private cache ignores ``s-maxage`` entirely.  Malformed freshness information
always yields a lifetime of 0, so the response counts as stale.

Only the standard library is used.  All functions are pure and deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ACTIONS",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "DELTA_SECONDS_MAX",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Upper bound for delta-seconds values (RFC 9111 section 1.2.2).
DELTA_SECONDS_MAX = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"
ACTIONS = (ACTION_STORE_FRESH, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_BYPASS)

_DELTA_DIGITS = re.compile(r"[0-9]+")
_DIRECTIVE_NAME = re.compile(r"[A-Za-z0-9-]+")
_DELTA_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")

HeaderValue = Union[None, str, bytes, Iterable[Union[str, bytes]]]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` holds the names of delta-second directives whose value was
    malformed, missing, duplicated with conflicting values, or otherwise
    unusable.  An entry in ``invalid`` never raises; it changes the decision
    as described in the module docstring.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    private_fields: frozenset = frozenset()
    invalid: frozenset = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``action`` is one of :data:`ACTIONS`:

    * ``store_fresh``: the stored response is fresh and may be served without
      contacting the origin.
    * ``serve_stale``: the response is stale, but within its
      ``stale-while-revalidate`` window; serve it and revalidate in background.
    * ``revalidate``: the origin must be contacted before the response is used.
    * ``bypass``: the cache must neither store nor serve this response.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: Optional[float]


def _as_lines(value: HeaderValue) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        value = [value]
    lines = []
    for item in value:
        if isinstance(item, bytes):
            item = item.decode("latin-1")
        if not isinstance(item, str):
            raise TypeError("header values must be str or bytes")
        lines.append(item)
    return lines


def _split_top_level(text: str) -> list:
    """Split on commas that are outside double-quoted strings."""
    parts = []
    buf = []
    in_quotes = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value of ``raw``, or ``None`` if malformed.

    Accepts only ASCII digits, optionally surrounded by double quotes.
    Values above :data:`DELTA_SECONDS_MAX` are clamped to it.
    """
    if raw is None:
        return None
    text = raw.strip(" \t")
    text = _unquote(text)
    if not _DELTA_DIGITS.fullmatch(text):
        return None
    return min(int(text), DELTA_SECONDS_MAX)


def _parse_field_list(raw: str) -> frozenset:
    names = set()
    for item in _unquote(raw.strip(" \t")).split(","):
        name = item.strip(" \t").lower()
        if name:
            names.add(name)
    return frozenset(names)


def parse_cache_control(headers: HeaderValue) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    ``headers`` may be ``None``, a single string, or an iterable of strings
    (one per header line).  Works for request and response headers alike; the
    response-only fields are simply left unset on requests.  Never raises for
    malformed directive values.
    """
    seen: dict = {name: [] for name in _DELTA_NAMES}
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "immutable": False,
        "public": False,
        "private": False,
    }
    private_fields: set = set()

    for line in _as_lines(headers):
        for token in _split_top_level(line):
            token = token.strip(" \t")
            if not token:
                continue
            name, sep, value = token.partition("=")
            name = name.strip(" \t").lower()
            if not _DIRECTIVE_NAME.fullmatch(name):
                continue
            value = value.strip(" \t")
            if name in _DELTA_NAMES:
                seen[name].append(parse_delta_seconds(value) if sep else None)
            elif name == "private":
                flags["private"] = True
                if sep:
                    private_fields.update(_parse_field_list(value))
            elif name == "no-cache":
                # Qualified no-cache is treated conservatively as unqualified.
                flags["no-cache"] = True
            elif name in flags:
                flags[name] = True

    values: dict = {}
    invalid = set()
    for name in _DELTA_NAMES:
        parsed = seen[name]
        if not parsed:
            values[name] = None
            continue
        distinct = set(parsed)
        if None in distinct or len(distinct) > 1:
            # Missing/malformed, or repeated with conflicting values
            # (RFC 9111 section 4.2.1): the directive is invalid.
            invalid.add(name)
            values[name] = None
        else:
            values[name] = parsed[0]

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        public=flags["public"],
        private=flags["private"],
        private_fields=frozenset(private_fields),
        invalid=frozenset(invalid),
    )


def _parse_age_header(headers: HeaderValue) -> Optional[int]:
    """Parse the ``Age`` header.  Absent gives 0; malformed gives ``None``."""
    lines = _as_lines(headers)
    values = []
    for line in lines:
        for item in line.split(","):
            values.append(parse_delta_seconds(item))
    if not values:
        return 0
    distinct = set(values)
    if None in distinct or len(distinct) > 1:
        return None
    return values[0]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a parsed response.

    Shared caches use ``s-maxage`` when it is valid.  A malformed ``s-maxage``
    gives 0 and does not fall back to ``max-age``.  Private caches ignore
    ``s-maxage``.  A malformed ``max-age`` gives 0.  A response without an
    explicit lifetime gives 0, because heuristic freshness is not modelled.
    """
    if response.no_store:
        return 0
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_header: HeaderValue,
    date: Optional[float],
    request_time: float,
    response_time: float,
    now: float,
) -> Optional[float]:
    """Compute the current age of a stored response (RFC 9111 section 4.2.3).

    Times are epoch seconds.  ``date`` is the origin ``Date`` header as epoch
    seconds, or ``None`` when it is unknown.  Returns ``None`` when the
    ``Age`` header is malformed; the caller must then treat the response as
    stale.
    """
    age_value = _parse_age_header(age_header)
    if age_value is None:
        return None
    apparent_age = 0.0
    if date is not None:
        apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: Optional[float],
) -> CacheDecision:
    """Choose a cache action for a stored response.

    ``request`` and ``response`` are parsed ``Cache-Control`` values.
    ``age`` is the current age from :func:`current_age`, or ``None`` if the
    age is unknown (malformed ``Age``).  Precedence, first match wins:

    1. ``no-store`` on the request or the response: bypass.
    2. Shared cache and an unqualified ``private`` response: bypass.
    3. ``no-cache`` on the request or the response: revalidate.
    4. Unknown age: revalidate.
    5. Fresh (age below the effective lifetime): store_fresh.
    6. Stale within the ``stale-while-revalidate`` window, and the response
       lacks ``must-revalidate``: serve_stale.
    7. Otherwise: revalidate.

    The effective lifetime is the response lifetime, capped by the request
    ``max-age``.  A malformed request ``max-age`` gives 0.
    """
    if request.no_store:
        return CacheDecision(ACTION_BYPASS, "request no-store", 0, age)
    if response.no_store:
        return CacheDecision(ACTION_BYPASS, "response no-store", 0, age)
    if shared and response.private and not response.private_fields:
        return CacheDecision(ACTION_BYPASS, "private response in shared cache", 0, age)

    lifetime = freshness_lifetime(response, shared=shared)
    effective = lifetime
    if "max-age" in request.invalid:
        effective = 0
    elif request.max_age is not None:
        effective = min(lifetime, request.max_age)

    if request.no_cache or response.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "no-cache", lifetime, age)
    if age is None:
        return CacheDecision(ACTION_REVALIDATE, "malformed Age header", lifetime, age)
    if age < effective:
        return CacheDecision(ACTION_STORE_FRESH, "fresh", lifetime, age)

    overdue = age - effective
    swr = response.stale_while_revalidate
    if swr and not response.must_revalidate and overdue <= swr:
        return CacheDecision(ACTION_SERVE_STALE, "within stale-while-revalidate", lifetime, age)
    return CacheDecision(ACTION_REVALIDATE, "stale", lifetime, age)
