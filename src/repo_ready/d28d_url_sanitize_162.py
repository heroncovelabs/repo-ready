"""Validate and normalize HTTP/HTTPS URLs for safe outbound use.

Pure standard library.  :func:`sanitize_url` takes a single URL string and
returns a frozen :class:`SanitizedUrl` with:

- the scheme and host lowercased, IDNA-free ASCII hosts only;
- the default port dropped (80 for http, 443 for https);
- the path defaulted to ``/`` when empty, dot segments resolved;
- query parameters sorted by (name, value), so equivalent URLs normalize
  identically; the fragment is dropped;
- an optional host allowlist (exact host or ``*.suffix`` wildcard);
- SSRF protection: hosts that are, or resolve syntactically to, loopback,
  private, link-local, multicast, reserved or unspecified IP addresses are
  rejected unless ``allow_private`` is set.

Malformed or disallowed input raises :class:`UrlSanitizeError`, a
``ValueError`` subclass whose message never echoes credentials.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlsplit

__all__ = [
    "SanitizedUrl",
    "UrlSanitizeError",
    "is_private_host",
    "normalize_allowlist",
    "sanitize_url",
    "sanitize_urls",
]

_DEFAULT_PORTS = {"http": 80, "https": 443}
_MAX_URL_LENGTH = 2048
_HOST_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


class UrlSanitizeError(ValueError):
    """Raised for empty, malformed, non-HTTP(S), disallowed or private URLs."""


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated, normalized URL.

    ``port`` is ``None`` when the URL uses the scheme's default port.
    ``query`` is the sorted, re-encoded query string (empty when absent).
    """

    scheme: str
    host: str
    port: int | None
    path: str
    query: str
    url: str


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise UrlSanitizeError(f"{field} must be a string, got {type(value).__name__}")
    return value


def normalize_allowlist(hosts: Iterable[str] | None) -> tuple[str, ...]:
    """Return a sorted, deduplicated, lowercased allowlist.

    Entries are exact hosts (``example.com``) or wildcards (``*.example.com``).
    Raises :class:`UrlSanitizeError` for empty or malformed entries.
    """
    if hosts is None:
        return ()
    if isinstance(hosts, str):
        raise UrlSanitizeError("allowlist must be an iterable of host strings, not a string")
    result: set[str] = set()
    for raw in hosts:
        entry = _require_str(raw, "allowlist entry").strip().lower()
        if not entry:
            raise UrlSanitizeError("allowlist entry must not be empty")
        body = entry[2:] if entry.startswith("*.") else entry
        if not _is_valid_hostname(body):
            raise UrlSanitizeError(f"invalid allowlist entry: {raw!r}")
        result.add(entry)
    return tuple(sorted(result))


def _is_valid_hostname(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    labels = host.split(".")
    return all(_HOST_LABEL.match(label) for label in labels)


def is_private_host(host: str) -> bool:
    """Return True when ``host`` is an IP literal in a non-public range.

    Only IP literals are classified; DNS names are not resolved here.
    """
    candidate = host.strip("[]")
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _is_allowed(host: str, allowlist: tuple[str, ...]) -> bool:
    for entry in allowlist:
        if entry.startswith("*."):
            if host.endswith(entry[1:]) and len(host) > len(entry) - 1:
                return True
        elif host == entry:
            return True
    return False


def _normalize_path(raw_path: str) -> str:
    if not raw_path:
        return "/"
    segments: list[str] = []
    parts = raw_path.split("/")
    for index, part in enumerate(parts[1:], start=1):
        decoded = unquote(part)
        if decoded == ".":
            if index == len(parts) - 1:
                segments.append("")
            continue
        if decoded == "..":
            if segments:
                segments.pop()
            if index == len(parts) - 1:
                segments.append("")
            continue
        segments.append(quote(decoded, safe="!$&'()*+,;=:@%-._~"))
    return "/" + "/".join(segments)


def _normalize_query(raw_query: str) -> str:
    if not raw_query:
        return ""
    pairs: list[tuple[str, str]] = []
    for piece in raw_query.split("&"):
        if not piece:
            continue
        name, sep, value = piece.partition("=")
        pairs.append(
            (
                quote(unquote(name), safe="!$'()*,;:@/?-._~"),
                quote(unquote(value), safe="!$'()*,;:@/?-._~") if sep else None,
            )
        )
    pairs.sort(key=lambda p: (p[0], p[1] or ""))
    return "&".join(n if v is None else f"{n}={v}" for n, v in pairs)


def sanitize_url(
    url: object,
    *,
    allowlist: Iterable[str] | None = None,
    allow_private: bool = False,
) -> SanitizedUrl:
    """Validate and normalize one HTTP(S) URL.

    Raises :class:`UrlSanitizeError` when ``url`` is not a non-empty string,
    is too long, has a non-HTTP(S) scheme, credentials, no host, an invalid
    port, a malformed host, a host outside ``allowlist`` (when given), or a
    private/loopback/link-local IP literal (unless ``allow_private``).
    """
    text = _require_str(url, "url")
    if not text.strip():
        raise UrlSanitizeError("url must not be empty")
    if len(text) > _MAX_URL_LENGTH:
        raise UrlSanitizeError(f"url exceeds {_MAX_URL_LENGTH} characters")
    text = text.strip(" \t")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise UrlSanitizeError("url must not contain whitespace or control characters")

    allowed = normalize_allowlist(allowlist)

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise UrlSanitizeError(f"unsupported scheme {scheme!r}; only http and https are allowed")
    if parts.username is not None or parts.password is not None:
        raise UrlSanitizeError("url must not contain credentials")

    host = (parts.hostname or "").lower()
    if not host:
        raise UrlSanitizeError("url has no host")
    if host == "localhost" or host.endswith(".localhost"):
        if not allow_private:
            raise UrlSanitizeError(f"loopback host rejected: {host!r}")
    if not _is_valid_hostname(host) and not is_private_host(host):
        try:
            ipaddress.ip_address(host)
        except ValueError:
            raise UrlSanitizeError(f"invalid host: {host!r}") from None

    if port is not None and not 1 <= port <= 65535:
        raise UrlSanitizeError(f"port out of range: {port}")
    if port == _DEFAULT_PORTS[scheme]:
        port = None

    if allowed and not _is_allowed(host, allowed):
        raise UrlSanitizeError(f"host not in allowlist: {host!r}")
    if not allow_private and is_private_host(host):
        raise UrlSanitizeError(f"private or reserved address rejected: {host!r}")

    path = _normalize_path(parts.path)
    query = _normalize_query(parts.query)

    authority = host if ":" not in host else f"[{host}]"
    if port is not None:
        authority = f"{authority}:{port}"
    rebuilt = f"{scheme}://{authority}{path}"
    if query:
        rebuilt += f"?{query}"

    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=path,
        query=query,
        url=rebuilt,
    )


def sanitize_urls(
    urls: Iterable[object],
    *,
    allowlist: Iterable[str] | None = None,
    allow_private: bool = False,
) -> list[SanitizedUrl]:
    """Sanitize each URL and return results sorted by normalized URL.

    Duplicates are removed. Any invalid entry raises :class:`UrlSanitizeError`.
    """
    if isinstance(urls, str):
        raise UrlSanitizeError("urls must be an iterable of strings, not a string")
    allowed = normalize_allowlist(allowlist)
    unique: dict[str, SanitizedUrl] = {}
    for raw in urls:
        result = sanitize_url(raw, allowlist=allowed, allow_private=allow_private)
        unique.setdefault(result.url, result)
    return [unique[key] for key in sorted(unique)]
