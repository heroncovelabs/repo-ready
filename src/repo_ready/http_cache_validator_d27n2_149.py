"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

The module is standard-library only and deterministic: every function is a
pure computation over its arguments, and time is always passed in explicitly.

Parsing
    :func:`parse_cache_control` turns one or more ``Cache-Control`` header
    values into a :class:`CacheControl`.  Directive names are case-insensitive,
    quoted-string arguments are unquoted, and unknown directives are ignored.

    The delta-seconds directives (``max-age``, ``s-maxage`` and
    ``stale-while-revalidate``) are *malformed* when they are missing, negative,
    or contain anything other than the digits ``0``-``9`` (optionally in
    quotes).  Malformed directives are recorded in ``CacheControl.malformed``
    and never raise.  Values above :data:`MAX_DELTA_SECONDS` are clamped to
    ``2**31`` as RFC 9111 section 1.2.2 requires.

Decisions
    :func:`freshness_lifetime` applies the shared/private rules, and
    :func:`decide_cache_action` returns one of the :class:`CacheAction` values.
    A shared cache honours ``s-maxage``; a private cache ignores it.  A
    malformed ``s-maxage`` in a shared cache does not fall back to ``max-age``;
    it yields a freshness lifetime of 0, so the response is stale.  A malformed
    ``max-age`` also yields 0.  Heuristic freshness is not modelled, so a
    response without an explicit lifetime is stale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
    "parse_request_cache_control",
    "parse_response_cache_control",
]

#: Delta-seconds values above this are clamped to it (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DELTA_RE = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)


class CacheAction(str, Enum):
    """Deterministic cache actions returned by :func:`decide_cache_action`."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` hold the clamped
    integer value, or ``None`` when absent or malformed.  ``malformed`` lists
    the names of the delta-seconds directives that were malformed.  On a
    request, ``max_age`` is the client's acceptable age.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = field(default_factory=frozenset)


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escape = False
    for ch in value:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if in_quote and ch == "\\":
            buf.append(ch)
            escape = True
            continue
        if ch == '"':
            in_quote = not in_quote
        elif ch == "," and not in_quote:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(" \t") for p in parts if p.strip(" \t")]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _resolve_age(args: Iterable[Optional[str]]) -> tuple[Optional[int], bool]:
    """Return ``(value, malformed)`` for one delta-seconds directive.

    ``args`` holds every occurrence of the directive; ``None`` means the
    directive had no ``=value`` part.  Conflicting valid occurrences are
    malformed.
    """
    seen: set[int] = set()
    for arg in args:
        if arg is None or not _DELTA_RE.fullmatch(arg):
            return None, True
        digits = arg.lstrip("0")
        # Check the length first: int() refuses very long digit strings.
        if len(digits) > len(str(MAX_DELTA_SECONDS)):
            seen.add(MAX_DELTA_SECONDS)
        else:
            seen.add(min(int(arg), MAX_DELTA_SECONDS))
    if len(seen) > 1:
        return None, True
    if not seen:
        return None, False
    return seen.pop(), False


def parse_cache_control(value: Union[str, Iterable[str], None]) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    Never raises on malformed input; problems are reported in ``malformed``.
    """
    if value is None:
        return CacheControl()
    headers = [value] if isinstance(value, str) else list(value)

    age_args: dict[str, list[Optional[str]]] = {name: [] for name in _AGE_DIRECTIVES}
    flags: set[str] = set()
    for header in headers:
        if not isinstance(header, str):
            continue
        for item in _split_directives(header):
            name, sep, arg = item.partition("=")
            name = name.strip().lower()
            if not name:
                continue
            if name in age_args:
                age_args[name].append(_unquote(arg.strip(" \t")) if sep else None)
            else:
                flags.add(name)

    values: dict[str, Optional[int]] = {}
    malformed: set[str] = set()
    for name in _AGE_DIRECTIVES:
        parsed, bad = _resolve_age(age_args[name])
        values[name] = parsed
        if bad:
            malformed.add(name)

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def parse_request_cache_control(value: Union[str, Iterable[str], None]) -> CacheControl:
    """Parse request ``Cache-Control`` values (same grammar as responses)."""
    return parse_cache_control(value)


def parse_response_cache_control(value: Union[str, Iterable[str], None]) -> CacheControl:
    """Parse response ``Cache-Control`` values (same grammar as requests)."""
    return parse_cache_control(value)


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header.

    Returns ``None`` when the header is absent.  A malformed value returns
    :data:`MAX_DELTA_SECONDS`, so the response is treated as very old and
    never as fresher than it may be.
    """
    if value is None:
        return None
    parsed, bad = _resolve_age([value])
    if bad:
        return MAX_DELTA_SECONDS
    return parsed if parsed is not None else 0


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds for ``response``.

    Shared caches use ``s-maxage`` when present; a malformed ``s-maxage`` gives
    0 and does not fall back to ``max-age``.  Private caches ignore
    ``s-maxage``.  A malformed ``max-age`` gives 0.  With no explicit lifetime
    the result is 0.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    age_value: Optional[int] = None,
    date_value: Optional[float] = None,
) -> float:
    """Compute the current age of a stored response (RFC 9111 section 4.2.3).

    Times are epoch seconds.  ``age_value`` is the parsed ``Age`` header and
    ``date_value`` the parsed ``Date`` header; a missing ``Date`` is treated as
    ``response_time``.
    """
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = float(age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response: CacheControl,
    age: float,
    *,
    shared: bool,
    request: Optional[CacheControl] = None,
) -> CacheAction:
    """Decide what a cache does with a stored response of the given ``age``.

    Precedence, first match wins:

    1. ``no-store`` on the request or response, or ``private`` in a shared
       cache: ``BYPASS``.
    2. ``no-cache`` on the request or response: ``REVALIDATE``.
    3. Request ``max-age`` exceeded (a malformed one counts as 0): ``REVALIDATE``.
    4. Age below freshness lifetime: ``STORE_FRESH``.
    5. ``must-revalidate`` (or ``proxy-revalidate`` in a shared cache): ``REVALIDATE``.
    6. Stale but within ``stale-while-revalidate`` (malformed counts as 0):
       ``SERVE_STALE``.
    7. Otherwise: ``REVALIDATE``.
    """
    req = request or CacheControl()
    if req.no_store or response.no_store:
        return CacheAction.BYPASS
    if shared and response.private:
        return CacheAction.BYPASS
    if req.no_cache or response.no_cache:
        return CacheAction.REVALIDATE

    if "max-age" in req.malformed:
        request_limit: Optional[int] = 0
    else:
        request_limit = req.max_age
    if request_limit is not None and age > request_limit:
        return CacheAction.REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        return CacheAction.STORE_FRESH

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return CacheAction.REVALIDATE

    if "stale-while-revalidate" in response.malformed:
        window = 0
    else:
        window = response.stale_while_revalidate or 0
    if age - lifetime < window:
        return CacheAction.SERVE_STALE
    return CacheAction.REVALIDATE
