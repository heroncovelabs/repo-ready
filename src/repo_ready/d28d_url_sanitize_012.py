"""Validate and normalize HTTP/HTTPS URLs (variant d28d-012).

``sanitize_url`` turns one untrusted URL string into a canonical
:class:`SanitizedUrl` or raises :class:`UrlSanitizeError`.  Normalization:

* the scheme and host are lowercased, a trailing dot on the host is dropped
  and internationalized names are IDNA-encoded;
* default ports (80 for ``http``, 443 for ``https``) are removed;
* dot segments in the path are resolved, an empty path becomes ``/`` and
  percent-escapes are uppercased;
* query parameters are sorted by ``(key, value)`` and re-encoded;
* the fragment is discarded.

Rejected outright: non-HTTP(S) schemes, embedded credentials, control
characters or whitespace, malformed hosts, ports and percent-escapes, and
ambiguous numeric hosts such as ``0x7f.1`` or ``2130706433``.  Unless the
policy sets ``allow_private``, hosts that resolve to non-public addresses
without DNS (``localhost`` and non-global IP literals, including IPv4-mapped
IPv6) are rejected to guard against SSRF.  A non-empty ``allowed_hosts``
restricts hosts to exact names or ``*.suffix`` wildcards.

``sanitize_urls`` applies the same rules to a batch and returns a
deterministic :class:`SanitizeReport`.  Only the standard library is used.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_PORTS",
    "SanitizePolicy",
    "SanitizeReport",
    "SanitizedUrl",
    "UrlSanitizeError",
    "sanitize_url",
    "sanitize_urls",
]

DEFAULT_MAX_LENGTH = 2048
DEFAULT_PORTS = {"http": 80, "https": 443}

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_BAD_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\]")
_BAD_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` holds exact host names or ``*.example.com`` wildcards
    (which match subdomains but not the apex); empty means any host.
    """

    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if isinstance(self.allowed_hosts, str) or not isinstance(self.allowed_hosts, Iterable):
            raise UrlSanitizeError("allowed_hosts must be an iterable of host names")
        hosts = frozenset(_normalize_pattern(entry) for entry in self.allowed_hosts)
        object.__setattr__(self, "allowed_hosts", hosts)
        if not isinstance(self.allow_private, bool):
            raise UrlSanitizeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive integer")

    def host_allowed(self, host: str) -> bool:
        """Return whether a normalized ``host`` passes the allowlist."""
        if not self.allowed_hosts:
            return True
        if host in self.allowed_hosts:
            return True
        return any(
            pattern.startswith("*.") and host.endswith(pattern[1:]) for pattern in self.allowed_hosts
        )


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL split into its canonical components."""

    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]

    @property
    def url(self) -> str:
        """The canonical URL string."""
        netloc = f"[{self.host}]" if ":" in self.host else self.host
        if self.port is not None:
            netloc = f"{netloc}:{self.port}"
        query = urlencode(self.query, quote_via=quote, safe="")
        return f"{self.scheme}://{netloc}{self.path}" + (f"?{query}" if query else "")


@dataclass(frozen=True)
class SanitizeReport:
    """Outcome of :func:`sanitize_urls`.

    ``accepted`` holds unique canonical URLs in sorted order; ``rejected``
    holds ``(input index, reason)`` pairs in input order.
    """

    accepted: tuple[str, ...]
    rejected: tuple[tuple[int, str], ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    policy = SanitizePolicy() if policy is None else policy
    if not isinstance(policy, SanitizePolicy):
        raise UrlSanitizeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise UrlSanitizeError("url must be a string")
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _BAD_CHAR_RE.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError("scheme must be http or https")
    if "@" in parts.netloc:
        raise UrlSanitizeError("credentials in url are not allowed")
    if port == 0:
        raise UrlSanitizeError("port must be between 1 and 65535")
    if port == DEFAULT_PORTS[scheme]:
        port = None

    host = _normalize_host(parts.hostname or "")
    if not policy.allow_private:
        _reject_private(host)
    if not policy.host_allowed(host):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")

    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=_normalize_path(parts.path),
        query=_normalize_query(parts.query),
    )


def sanitize_urls(urls: Iterable[str], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every entry of ``urls`` without stopping at the first failure."""
    if isinstance(urls, str) or not isinstance(urls, Iterable):
        raise UrlSanitizeError("urls must be an iterable of strings")
    accepted: set[str] = set()
    rejected: list[tuple[int, str]] = []
    for index, url in enumerate(urls):
        try:
            accepted.add(sanitize_url(url, policy).url)
        except UrlSanitizeError as exc:
            rejected.append((index, str(exc)))
    return SanitizeReport(accepted=tuple(sorted(accepted)), rejected=tuple(rejected))


def _normalize_pattern(entry: object) -> str:
    if not isinstance(entry, str):
        raise UrlSanitizeError("allowed_hosts entries must be strings")
    if entry.startswith("*."):
        return "*." + _normalize_host(entry[2:])
    return _normalize_host(entry)


def _normalize_host(host: str) -> str:
    if not host:
        raise UrlSanitizeError("url has no host")
    host = host.lower()
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    host = host.removesuffix(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host {host!r}") from None
    labels = host.split(".")
    if len(host) > _MAX_HOST_LENGTH or not all(_LABEL_RE.match(label) for label in labels):
        raise UrlSanitizeError(f"invalid host {host!r}")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        try:
            ipaddress.IPv4Address(host)
        except ValueError:
            raise UrlSanitizeError(f"ambiguous numeric host {host!r}") from None
    return host


def _reject_private(host: str) -> None:
    if host == "localhost" or host.endswith(".localhost"):
        raise UrlSanitizeError(f"host {host!r} is private")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise UrlSanitizeError(f"host {host!r} is a non-public address")


def _normalize_path(path: str) -> str:
    if _BAD_ESCAPE_RE.search(path):
        raise UrlSanitizeError("malformed percent-escape in path")
    segments: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if segments:
                segments.pop()
        elif segment != ".":
            segments.append(segment)
    if path.endswith(("/.", "/..")):
        segments.append("")
    normalized = "/" + "/".join(segments)
    normalized = quote(normalized, safe=_PATH_SAFE)
    return _ESCAPE_RE.sub(lambda match: match.group().upper(), normalized)


def _normalize_query(query: str) -> tuple[tuple[str, str], ...]:
    if _BAD_ESCAPE_RE.search(query):
        raise UrlSanitizeError("malformed percent-escape in query")
    try:
        pairs = parse_qsl(query, keep_blank_values=True, errors="strict")
    except UnicodeDecodeError:
        raise UrlSanitizeError("query is not valid UTF-8") from None
    return tuple(sorted(pairs))
