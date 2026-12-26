"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

The module is pure and deterministic.  It offers:

* :func:`parse_cache_control` -- parses a request or response ``Cache-Control``
  header case-insensitively into a :class:`CacheControl` value.  Unknown
  directives are ignored.
* :func:`freshness_lifetime` -- the freshness lifetime of a stored response for
  a shared or a private cache.
* :func:`compute_current_age` -- the current age of a stored response
  (RFC 9111, section 4.2.3), using an ``Age`` header when present.
* :func:`decide_cache_action` -- one of the deterministic actions
  ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

Rules implemented:

* A delta-seconds value is a run of the ASCII digits ``0`` to ``9``, optionally
  wrapped in double quotes.  Values above ``2**31`` count as ``2**31``.
* A *malformed* ``max-age`` or ``s-maxage`` (missing, negative, or containing
  anything but digits) makes the response stale: its freshness lifetime is 0.
  In a shared cache a malformed ``s-maxage`` does not fall back to ``max-age``.
* A private cache ignores ``s-maxage``, malformed or not.
* ``no-store`` (request or response) always wins: the response is bypassed.
* A malformed ``Age`` header counts as ``2**31`` so the response is stale.
* ``stale-while-revalidate`` only allows ``serve_stale`` within its window and
  never when the response also carries ``must-revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "compute_current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DIGITS_RE = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age`` and ``s_maxage`` are ``None`` when absent.  A malformed value
    leaves the field ``None`` and sets the matching ``*_malformed`` flag.
    ``stale_while_revalidate`` is ignored when malformed.
    """

    max_age: Optional[int] = None
    max_age_malformed: bool = False
    s_maxage: Optional[int] = None
    s_maxage_malformed: bool = False
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value.

    Returns ``None`` when the value is missing or malformed.  The value may be
    wrapped in double quotes.  Values above :data:`MAX_DELTA_SECONDS` are
    clamped to it.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            current.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            current.append(ch)
        elif ch == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _unquote(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return re.sub(r"\\(.)", r"\1", text[1:-1])
    return text


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string yields a default :class:`CacheControl`.  Names
    are matched case-insensitively.  Repeated numeric directives are malformed
    when their values disagree or any occurrence is malformed.
    """
    if not header:
        return CacheControl()

    numeric_values: dict[str, list[Optional[str]]] = {name: [] for name in _NUMERIC_DIRECTIVES}
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "immutable": False,
        "private": False,
        "public": False,
    }

    for part in _split_directives(header):
        part = part.strip()
        if not part:
            continue
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in numeric_values:
            numeric_values[name].append(_unquote(raw_value) if sep else None)
        elif name in flags:
            # Field-name arguments (e.g. private="Set-Cookie") still apply the
            # directive; for shared-cache safety we treat them as applying.
            flags[name] = True

    resolved: dict[str, tuple[Optional[int], bool]] = {}
    for name, values in numeric_values.items():
        if not values:
            resolved[name] = (None, False)
            continue
        parsed = [parse_delta_seconds(v) for v in values]
        if any(p is None for p in parsed) or len(set(parsed)) != 1:
            resolved[name] = (None, True)
        else:
            resolved[name] = (parsed[0], False)

    stale_while_revalidate, _swr_malformed = resolved["stale-while-revalidate"]
    return CacheControl(
        max_age=resolved["max-age"][0],
        max_age_malformed=resolved["max-age"][1],
        s_maxage=resolved["s-maxage"][0],
        s_maxage_malformed=resolved["s-maxage"][1],
        stale_while_revalidate=stale_while_revalidate,
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for the given cache kind.

    A shared cache uses ``s-maxage`` when it is present, and a malformed
    ``s-maxage`` yields 0 without falling back to ``max-age``.  A private cache
    ignores ``s-maxage`` entirely.  A malformed ``max-age`` yields 0.  With no
    explicit lifetime the result is 0 (heuristic freshness is not modelled).
    """
    if shared:
        if cc.s_maxage_malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if cc.max_age_malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def compute_current_age(
    *,
    age_header: Optional[str],
    date: Optional[int],
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Compute the current age of a stored response (RFC 9111, section 4.2.3).

    ``date``, ``request_time``, ``response_time`` and ``now`` are epoch seconds.
    ``age_header`` is the raw ``Age`` header value.  A missing ``Age`` counts as
    0; a malformed one counts as :data:`MAX_DELTA_SECONDS` so the response is
    stale.  Negative intermediate values from clock skew are clamped to 0.
    """
    if age_header is None:
        age_value = 0
    else:
        parsed = parse_delta_seconds(age_header)
        age_value = MAX_DELTA_SECONDS if parsed is None else parsed

    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    *,
    request_cache_control: Optional[str],
    response_cache_control: Optional[str],
    shared: bool,
    current_age: int,
) -> CacheDecision:
    """Pick the cache action for a stored response.

    Precedence:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or the response -> ``revalidate``.
    4. Request ``max-age`` (malformed counts as 0) below the current age ->
       ``revalidate``.
    5. Current age below the freshness lifetime -> ``store_fresh``.
    6. Stale within ``stale-while-revalidate`` (and no ``must-revalidate``)
       -> ``serve_stale``.
    7. Otherwise -> ``revalidate``.
    """
    request = parse_cache_control(request_cache_control)
    response = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(response, shared=shared)

    def done(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if request.no_store or response.no_store:
        return done(ACTION_BYPASS, "no-store")
    if shared and response.private:
        return done(ACTION_BYPASS, "private response in shared cache")
    if request.no_cache:
        return done(ACTION_REVALIDATE, "request no-cache")
    if response.no_cache:
        return done(ACTION_REVALIDATE, "response no-cache")

    if request.max_age_malformed or request.max_age is not None:
        request_limit = 0 if request.max_age_malformed else request.max_age
        if current_age > request_limit:
            return done(ACTION_REVALIDATE, "request max-age exceeded")

    if current_age < lifetime:
        return done(ACTION_STORE_FRESH, "fresh")

    swr = response.stale_while_revalidate or 0
    stale_by = current_age - lifetime
    if swr > 0 and not response.must_revalidate and stale_by <= swr:
        return done(ACTION_SERVE_STALE, "within stale-while-revalidate")
    return done(ACTION_REVALIDATE, "stale")
