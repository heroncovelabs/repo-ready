"""Canonicalize URL query strings.

:func:`canonicalize_url` rewrites a URL so that equivalent spellings collapse
to one deterministic form:

* query parameters are sorted by their decoded name and then by their decoded
  value (stable for repeated identical pairs),
* percent-encoding is normalized: unreserved characters (``A-Z a-z 0-9 - . _ ~``)
  are decoded, everything else is encoded with upper-case hex digits, and
  ``+`` in the query is treated as a space (``application/x-www-form-urlencoded``),
* empty fragments (``#`` with nothing after it) are stripped,
* the scheme and host are lower-cased and a default port (``80`` for ``http``,
  ``443`` for ``https``) is dropped.

Malformed input raises :class:`UrlCanonicalizationError` (a ``ValueError``)
instead of silently producing a wrong URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import unquote, urlsplit, urlunsplit

__all__ = [
    "DEFAULT_PORTS",
    "UNRESERVED",
    "CanonicalQuery",
    "UrlCanonicalizationError",
    "canonicalize_query",
    "canonicalize_url",
    "normalize_percent_encoding",
    "parse_query",
    "sort_query",
]

#: Characters that never need percent-encoding (RFC 3986, section 2.3).
UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)

#: Default ports that are dropped during canonicalization.
DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class UrlCanonicalizationError(ValueError):
    """Raised for malformed URLs, queries or percent-encoding."""


@dataclass(frozen=True, order=True)
class CanonicalQuery:
    """A canonicalized query string and the parameters it was built from.

    ``pairs`` holds the decoded ``(name, value)`` tuples in canonical order and
    ``query`` is the re-encoded query string without the leading ``?``.
    """

    query: str
    pairs: tuple[tuple[str, str], ...]

    def __str__(self) -> str:
        return self.query


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise UrlCanonicalizationError(
            f"{what} must be a string, got {type(value).__name__}"
        )
    return value


def _decode(text: str, what: str) -> str:
    """Percent-decode ``text`` strictly, raising on malformed escapes."""
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "%":
            escape = text[index + 1 : index + 3]
            if len(escape) != 2 or not set(escape) <= _HEX_DIGITS:
                raise UrlCanonicalizationError(
                    f"invalid percent-encoding in {what}: {text!r}"
                )
            index += 3
            continue
        index += 1
    try:
        return unquote(text, encoding="utf-8", errors="strict")
    except UnicodeDecodeError as exc:  # pragma: no cover - defensive
        raise UrlCanonicalizationError(
            f"invalid UTF-8 percent-encoding in {what}: {text!r}"
        ) from exc


def _encode(text: str) -> str:
    """Percent-encode ``text`` keeping only unreserved characters literal."""
    out: list[str] = []
    for byte in text.encode("utf-8"):
        char = chr(byte)
        if char in UNRESERVED:
            out.append(char)
        else:
            out.append(f"%{byte:02X}")
    return "".join(out)


def normalize_percent_encoding(text: str) -> str:
    """Return ``text`` with normalized percent-encoding.

    Unreserved characters are decoded, all other characters are encoded with
    upper-case hex digits, and ``+`` is treated as a space.  Raises
    :class:`UrlCanonicalizationError` for non-strings or malformed escapes.
    """
    _check_text(text, "text")
    return _encode(_decode(text.replace("+", " "), "text"))


def parse_query(query: str) -> tuple[tuple[str, str], ...]:
    """Split ``query`` into decoded ``(name, value)`` pairs, in input order.

    A leading ``?`` is ignored, empty segments are skipped, a parameter without
    ``=`` gets an empty value, and only the first ``=`` separates name from
    value.  Raises :class:`UrlCanonicalizationError` for malformed input.
    """
    _check_text(query, "query")
    text = query[1:] if query.startswith("?") else query
    pairs: list[tuple[str, str]] = []
    for segment in text.split("&"):
        if not segment:
            continue
        name, _, value = segment.partition("=")
        pairs.append(
            (
                _decode(name.replace("+", " "), "query parameter name"),
                _decode(value.replace("+", " "), "query parameter value"),
            )
        )
    return tuple(pairs)


def sort_query(pairs: object) -> tuple[tuple[str, str], ...]:
    """Return ``pairs`` sorted by name then value, keeping duplicates.

    Raises :class:`UrlCanonicalizationError` for non-sequences or entries that
    are not two-element string tuples.
    """
    if isinstance(pairs, (str, bytes)):
        raise UrlCanonicalizationError("pairs must be a sequence of (name, value)")
    try:
        items = list(pairs)  # type: ignore[call-overload]
    except TypeError:
        raise UrlCanonicalizationError(
            "pairs must be a sequence of (name, value)"
        ) from None
    normalized: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, (str, bytes)):
            raise UrlCanonicalizationError(
                f"pair must be a (name, value) tuple, got {item!r}"
            )
        try:
            name, value = item  # type: ignore[misc]
        except (TypeError, ValueError):
            raise UrlCanonicalizationError(
                f"pair must be a (name, value) tuple, got {item!r}"
            ) from None
        _check_text(name, "query parameter name")
        _check_text(value, "query parameter value")
        normalized.append((name, value))
    return tuple(sorted(normalized))


def canonicalize_query(query: str) -> CanonicalQuery:
    """Return the canonical form of ``query`` (with or without leading ``?``).

    Parameters are decoded, sorted by name then value, and re-encoded with
    normalized percent-encoding.  An empty query yields an empty string.
    """
    pairs = sort_query(parse_query(query))
    encoded = "&".join(f"{_encode(name)}={_encode(value)}" for name, value in pairs)
    return CanonicalQuery(encoded, pairs)


def _canonical_netloc(parts: object, url: str) -> str:
    netloc = parts.netloc  # type: ignore[attr-defined]
    if not netloc:
        return ""
    userinfo, at, hostport = netloc.rpartition("@")
    if hostport.startswith("["):
        end = hostport.find("]")
        if end == -1:
            raise UrlCanonicalizationError(f"unterminated IPv6 host in URL: {url!r}")
        host, rest = hostport[: end + 1], hostport[end + 1 :]
        if rest and not rest.startswith(":"):
            raise UrlCanonicalizationError(f"invalid host in URL: {url!r}")
        port = rest[1:] if rest else ""
    else:
        host, _, port = hostport.partition(":")
    host = host.lower()
    if port:
        if not port.isdigit():
            raise UrlCanonicalizationError(f"invalid port in URL: {url!r}")
        scheme = parts.scheme.lower()  # type: ignore[attr-defined]
        if DEFAULT_PORTS.get(scheme) != int(port):
            host = f"{host}:{int(port)}"
    return f"{userinfo}{at}{host}"


def canonicalize_url(url: str) -> str:
    """Return the canonical form of ``url``.

    The scheme and host are lower-cased, a default port is dropped, the query
    is canonicalized with :func:`canonicalize_query` and an empty fragment is
    stripped.  Raises :class:`UrlCanonicalizationError` for non-strings,
    malformed percent-encoding, invalid ports or missing schemes.
    """
    _check_text(url, "url")
    text = url.strip()
    if not text:
        raise UrlCanonicalizationError("url must be a non-empty string")
    try:
        parts = urlsplit(text)
    except ValueError as exc:
        raise UrlCanonicalizationError(f"invalid URL: {url!r}") from exc
    if not parts.scheme:
        raise UrlCanonicalizationError(f"URL must include a scheme: {url!r}")
    query = canonicalize_query(parts.query).query
    fragment = parts.fragment
    return urlunsplit(
        (
            parts.scheme.lower(),
            _canonical_netloc(parts, url),
            parts.path,
            query,
            fragment,
        )
    )
