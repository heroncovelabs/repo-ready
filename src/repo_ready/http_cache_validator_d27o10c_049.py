"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

Public surface:

* :func:`parse_cache_control` turns a request or response ``Cache-Control``
  header value into a :class:`CacheControl`.  Directive names are matched
  case-insensitively, quoted-string values are unquoted, and unknown
  directives are ignored.
* :func:`freshness_lifetime` computes how long a response stays fresh for a
  shared or a private cache.
* :func:`current_age` computes the current age of a stored response
  (RFC 9111, section 4.2.3, with the ``Age`` header and transit times).
* :func:`decide_action` maps the request/response directives and the ages
  onto one of ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
* :func:`evaluate` runs all of the above for one exchange.

Age-valued directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
accept only the digits ``0``-``9``, optionally inside quotes.  A value that is
missing, negative, non-integer, or conflicting with a repeated occurrence is
*malformed*.  Values above ``2**31`` are clamped to ``2**31``.  A malformed
``max-age`` makes the response stale.  In a shared cache a malformed
``s-maxage`` also makes the response stale and does not fall back to
``max-age``.  A private cache ignores ``s-maxage`` whether or not it is
malformed.  A malformed ``stale-while-revalidate`` grants no stale window.
A malformed ``Age`` header is ignored (treated as 0).

Only the standard library is used.  Heuristic freshness and ``Expires`` are
not modelled: a response without a usable age directive has lifetime 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "ACTIONS",
    "AGE_LIMIT",
    "CacheControl",
    "Decision",
    "current_age",
    "decide_action",
    "evaluate",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

AGE_LIMIT = 2**31

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

Action = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_DIGITS = re.compile(r"[0-9]+\Z")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` hold the valid
    value in seconds, or ``None`` when absent or malformed.  ``malformed``
    names every age directive that was present but invalid.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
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
    return parts


def _unquote(value: str) -> str | None:
    """Return the unquoted value, or ``None`` if the quoting is broken."""
    if not value.startswith('"'):
        return None if '"' in value else value
    if len(value) < 2 or not value.endswith('"'):
        return None
    inner = value[1:-1]
    out: list[str] = []
    escaped = False
    for ch in inner:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return None
        else:
            out.append(ch)
    if escaped:
        return None
    return "".join(out)


def _parse_age_token(raw: str | None) -> int | None:
    """Return the clamped integer for a valid age token, else ``None``."""
    if raw is None:
        return None
    value = _unquote(raw.strip())
    if value is None or not _DIGITS.match(value):
        return None
    return min(int(value), AGE_LIMIT)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string yields an empty :class:`CacheControl`.
    Never raises on malformed input.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    flags = {
        "no-cache": False,
        "no-store": False,
        "private": False,
        "public": False,
        "immutable": False,
        "must-revalidate": False,
    }
    age_raw: dict[str, list[int | None]] = {name: [] for name in _AGE_DIRECTIVES}

    for part in _split_directives(header):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if name in flags:
            # Field-name arguments (e.g. no-cache="Set-Cookie") are accepted
            # and the directive applies as a whole.
            flags[name] = True
        elif name in _AGE_DIRECTIVES:
            age_raw[name].append(_parse_age_token(value) if sep else None)

    values: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name in _AGE_DIRECTIVES:
        results = age_raw[name]
        if not results:
            values[name] = None
            continue
        if any(r is None for r in results) or len(set(results)) > 1:
            values[name] = None
            malformed.add(name)
        else:
            values[name] = results[0]

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        must_revalidate=flags["must-revalidate"],
        malformed=frozenset(malformed),
    )


def parse_age_header(header: str | None) -> int:
    """Parse the ``Age`` response header.  Invalid values count as 0."""
    if header is None:
        return 0
    value = _parse_age_token(header)
    return 0 if value is None else value


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    Shared caches prefer ``s-maxage``; a malformed ``s-maxage`` yields 0 and
    does not fall back to ``max-age``.  Private caches ignore ``s-maxage``.
    A malformed ``max-age`` yields 0.  Without a usable directive, 0.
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
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111, section 4.2.3).

    ``date`` is the origin ``Date`` header as epoch seconds, if known.
    ``age_value`` is the parsed ``Age`` header.  Times are epoch seconds.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_action(
    *,
    request: CacheControl,
    response: CacheControl,
    shared: bool,
    current_age: int,
    lifetime: int,
) -> Action:
    """Choose the cache action for one request against one response.

    Precedence:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. A shared cache never stores a ``private`` response -> ``bypass``.
    3. ``no-cache`` on the response -> ``revalidate``.
    4. Request ``no-cache`` -> ``revalidate``, except that an ``immutable``
       fresh response is still served (``store_fresh``).
    5. A request ``max-age`` (or a malformed one) that the current age
       exceeds -> ``revalidate``.
    6. Fresh (age below lifetime) -> ``store_fresh``.
    7. Stale, but within ``stale-while-revalidate`` of the lifetime ->
       ``serve_stale``.
    8. Otherwise -> ``revalidate``.
    """
    if request.no_store or response.no_store:
        return "bypass"
    if shared and response.private:
        return "bypass"
    if response.no_cache:
        return "revalidate"
    fresh = current_age < lifetime
    if request.no_cache:
        if response.immutable and fresh:
            return "store_fresh"
        return "revalidate"
    if "max-age" in request.malformed:
        return "revalidate"
    if request.max_age is not None and current_age > request.max_age:
        return "revalidate"
    if fresh:
        return "store_fresh"
    window = response.stale_while_revalidate or 0
    if window > 0 and current_age - lifetime <= window:
        return "serve_stale"
    return "revalidate"


@dataclass(frozen=True)
class Decision:
    """Result of :func:`evaluate`."""

    action: Action
    freshness_lifetime: int
    current_age: int
    shared: bool


def evaluate(
    *,
    request_cache_control: str | None,
    response_cache_control: str | None,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> Decision:
    """Run the full parse, age, lifetime and decision pipeline."""
    request = parse_cache_control(request_cache_control)
    response = parse_cache_control(response_cache_control)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_value=parse_age_header(age_header),
    )
    lifetime = freshness_lifetime(response, shared=shared)
    action = decide_action(
        request=request,
        response=response,
        shared=shared,
        current_age=age,
        lifetime=lifetime,
    )
    return Decision(
        action=action,
        freshness_lifetime=lifetime,
        current_age=age,
        shared=shared,
    )
