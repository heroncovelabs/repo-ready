"""Validate and normalize HTTP/HTTPS URLs before a service fetches them.

``sanitize_url`` accepts a single absolute ``http``/``https`` URL and either
returns a ``SanitizedUrl`` in canonical form or raises ``UrlSanitizeError``.
Normalization lowercases the scheme and host, IDNA-encodes non-ASCII host
names, drops default ports and the fragment, resolves ``.``/``..`` path
segments, percent-encodes unsafe path characters, and sorts query parameters
by key then value so equivalent URLs compare equal.

To guard against server-side request forgery the host is checked without any
DNS lookup: userinfo (``user:pass@``) is rejected, IP literals must be
globally routable (private, loopback, link-local, reserved, multicast and
unspecified addresses are refused, including IPv4-mapped IPv6), shorthand
numeric hosts such as ``127.1`` or ``0x7f.0.0.1`` are refused because HTTP
clients disagree on how to read them, and ``localhost`` names are refused.
An optional allowlist restricts hosts to exact names or ``*.suffix``
wildcards.  ``SanitizePolicy(allow_private=True)`` lifts the address checks
for trusted internal callers; the allowlist still applies.

``sanitize_urls`` sanitizes many URLs and returns them deduplicated and sorted
so the same inputs always produce the same tuple.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_NUMERIC_LABEL = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised when a URL is malformed or not allowed by the policy."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by ``sanitize_url``.

    ``allowed_hosts`` holds exact host names or ``*.example.com`` wildcards
    (matching subdomains only, not ``example.com`` itself); empty means any
    host that passes the address checks.  ``max_length`` bounds the raw input
    length in characters.
    """

    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if isinstance(self.allowed_hosts, str) or not all(
            isinstance(host, str) for host in self.allowed_hosts
        ):
            raise TypeError("allowed_hosts must be a collection of strings")
        if not isinstance(self.allow_private, bool):
            raise TypeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int):
            raise TypeError("max_length must be an int")
        if self.max_length < 1:
            raise ValueError("max_length must be at least 1")
        normalized = frozenset(_normalize_allow_entry(host) for host in self.allowed_hosts)
        object.__setattr__(self, "allowed_hosts", normalized)


@dataclass(frozen=True)
class SanitizedUrl:
    """A URL in canonical form together with its normalized components.

    ``port`` is ``None`` when the URL uses the scheme's default port.
    ``query`` holds decoded ``(key, value)`` pairs in sorted order.
    """

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


def sanitize_url(raw: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Return ``raw`` in canonical form or raise ``UrlSanitizeError``."""
    if not isinstance(raw, str):
        raise TypeError("url must be a string")
    policy = policy or SanitizePolicy()
    if not raw:
        raise UrlSanitizeError("url is empty")
    if len(raw) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if any(ch <= " " or ch == "\x7f" or ch == "\\" for ch in raw):
        raise UrlSanitizeError("url contains whitespace, control or backslash characters")

    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError("url is malformed") from exc

    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError("url scheme must be http or https")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    if port == 0:
        raise UrlSanitizeError("url port must be between 1 and 65535")

    host = _normalize_host(parts.hostname)
    _check_host_allowed(host, policy)
    if port == DEFAULT_PORTS[scheme]:
        port = None

    path = _normalize_path(parts.path)
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))

    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    url = f"{scheme}://{netloc}{path}"
    if query:
        url = f"{url}?{urlencode(query, quote_via=quote)}"
    return SanitizedUrl(url, scheme, host, port, path, query)


def sanitize_urls(
    raws: Iterable[str], policy: SanitizePolicy | None = None
) -> tuple[SanitizedUrl, ...]:
    """Sanitize every URL in ``raws``; return them deduplicated, sorted by URL.

    The first invalid URL raises ``UrlSanitizeError`` naming its index.
    """
    if isinstance(raws, str):
        raise TypeError("urls must be an iterable of strings, not a string")
    results: dict[str, SanitizedUrl] = {}
    for index, raw in enumerate(raws):
        try:
            sanitized = sanitize_url(raw, policy)
        except UrlSanitizeError as exc:
            raise UrlSanitizeError(f"url at index {index}: {exc}") from exc
        results[sanitized.url] = sanitized
    return tuple(results[url] for url in sorted(results))


def _normalize_host(hostname: str) -> str:
    host = hostname.lower()
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        pass
    host = host.removesuffix(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise UrlSanitizeError("url host is not a valid domain name") from exc
    labels = host.split(".")
    if len(host) > _MAX_HOST_LENGTH or not all(_LABEL.match(label) for label in labels):
        raise UrlSanitizeError("url host is not a valid domain name")
    if _NUMERIC_LABEL.match(labels[-1]):
        raise UrlSanitizeError("url host is an ambiguous numeric address")
    return host


def _check_host_allowed(host: str, policy: SanitizePolicy) -> None:
    if not policy.allow_private:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError("url host resolves to a local address")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not _is_public(address):
            raise UrlSanitizeError("url host is a private or reserved address")
    if policy.allowed_hosts and not any(
        host == entry or (entry.startswith("*.") and host.endswith(entry[1:]))
        for entry in policy.allowed_hosts
    ):
        raise UrlSanitizeError("url host is not in the allowlist")


def _is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


def _normalize_path(path: str) -> str:
    segments: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if segments:
                segments.pop()
        elif segment != ".":
            segments.append(segment)
    if path.endswith(("/.", "/..")):
        segments.append("")
    return "/" + quote("/".join(segments), safe=_PATH_SAFE)


def _normalize_allow_entry(entry: str) -> str:
    wildcard = entry.startswith("*.")
    name = entry[2:] if wildcard else entry
    try:
        host = _normalize_host(name)
    except UrlSanitizeError as exc:
        raise ValueError(f"invalid allowed host: {entry!r}") from exc
    return f"*.{host}" if wildcard else host
