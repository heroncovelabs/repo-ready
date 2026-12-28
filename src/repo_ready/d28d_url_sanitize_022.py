"""Validate and normalize HTTP/HTTPS URLs before they are fetched.

``sanitize_url`` parses one URL and returns a ``SanitizedUrl`` in canonical
form, or raises ``UrlSanitizeError``.  Normalization:

- the scheme and host are lowercased, a trailing dot on the host is dropped,
  and internationalized host names are converted to IDNA (``xn--``) form;
- default ports (80 for http, 443 for https) are removed;
- an empty path becomes ``/`` and ``.``/``..`` path segments are resolved;
- query parameters are sorted by key, then value, and re-encoded;
- the fragment is dropped, since it is never sent to the server.

Rejected outright: non-http(s) schemes, embedded credentials, whitespace or
control characters, malformed hosts or ports, and ambiguous numeric hosts
such as ``2130706433`` or ``0x7f.1`` that clients may resolve as IPv4.  Unless
``SanitizePolicy.allow_private`` is set, IP literals that are not globally
routable and ``localhost`` names are rejected to guard against SSRF.  Host
names are not resolved, so a public name pointing at a private address must
be caught at connection time.

``sanitize_urls`` applies the same rules to a batch, returning accepted URLs
deduplicated and sorted, plus per-index rejections.  Error messages never echo
the input, which may hold secrets.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_MAX_HOST_LENGTH = 253
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_FORBIDDEN_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\]")

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by ``sanitize_url``.

    ``allowed_hosts`` of ``None`` permits any host; otherwise a host must
    equal an entry exactly or, for ``*.example.com`` entries, be a strict
    subdomain of ``example.com``.  An empty tuple permits no host at all.
    Entries are normalized like URL hosts when the policy is created.
    """

    allowed_hosts: tuple[str, ...] | None = None
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if type(self.allow_private) is not bool:
            raise UrlSanitizeError("allow_private must be a bool")
        if type(self.max_length) is not int or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive int")
        if self.allowed_hosts is None:
            return
        if not isinstance(self.allowed_hosts, tuple):
            raise UrlSanitizeError("allowed_hosts must be a tuple of strings or None")
        normalized = tuple(sorted({_normalize_allow_entry(entry) for entry in self.allowed_hosts}))
        object.__setattr__(self, "allowed_hosts", normalized)

    def permits(self, host: str) -> bool:
        """Return whether the normalized ``host`` passes the allowlist."""
        if self.allowed_hosts is None:
            return True
        for entry in self.allowed_hosts:
            if entry.startswith("*."):
                if host.endswith(entry[1:]):
                    return True
            elif host == entry:
                return True
        return False


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL split into its normalized components.

    ``host`` holds IPv6 literals without brackets; ``port`` is ``None`` when
    it is the scheme default; ``query`` is the sorted list of decoded pairs.
    """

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
        query = f"?{urlencode(self.query)}" if self.query else ""
        return f"{self.scheme}://{netloc}{self.path}{query}"


@dataclass(frozen=True)
class Rejection:
    """Why the input at ``index`` of a batch was rejected."""

    index: int
    reason: str


@dataclass(frozen=True)
class SanitizeReport:
    """Batch result: unique accepted URLs sorted by ``url``, rejections by index."""

    accepted: tuple[SanitizedUrl, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(raw: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``raw`` against ``policy`` and return its normalized form."""
    if not isinstance(raw, str):
        raise TypeError("url must be a str")
    if policy is None:
        policy = SanitizePolicy()
    if not raw:
        raise UrlSanitizeError("url is empty")
    if len(raw) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHAR_RE.search(raw):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")

    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        raise UrlSanitizeError("url is malformed") from None

    scheme = parts.scheme
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError("scheme must be http or https")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    if port == 0:
        raise UrlSanitizeError("port must be between 1 and 65535")

    host, address = _normalize_host(parts.hostname, bracketed=parts.netloc.startswith("["))
    if not policy.allow_private and _is_private(host, address):
        raise UrlSanitizeError("host resolves to a private or reserved address")
    if not policy.permits(host):
        raise UrlSanitizeError("host is not in the allowlist")

    query = parse_qsl(parts.query, keep_blank_values=True)
    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=None if port in (None, DEFAULT_PORTS[scheme]) else port,
        path=_remove_dot_segments(parts.path) or "/",
        query=tuple(sorted(query)),
    )


def sanitize_urls(values: Iterable[object], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every item of ``values``, collecting failures instead of raising."""
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[Rejection] = []
    for index, value in enumerate(values):
        if not isinstance(value, str):
            rejected.append(Rejection(index, "url must be a str"))
            continue
        try:
            result = sanitize_url(value, policy)
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index, str(exc)))
        else:
            accepted.setdefault(result.url, result)
    ordered = tuple(accepted[url] for url in sorted(accepted))
    return SanitizeReport(accepted=ordered, rejected=tuple(rejected))


def _normalize_host(hostname: str, *, bracketed: bool) -> tuple[str, IPAddress | None]:
    """Return the canonical host and, for IP literals, the parsed address."""
    if bracketed:
        try:
            address = ipaddress.IPv6Address(hostname)
        except ValueError:
            raise UrlSanitizeError("host is not a valid IPv6 address") from None
        return address.compressed, address

    host = hostname.lower().removesuffix(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError("host is not a valid domain name") from None
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        address = None
    if address is not None:
        return address.compressed, address

    labels = host.split(".")
    if len(host) > _MAX_HOST_LENGTH or not all(_LABEL_RE.match(label) for label in labels):
        raise UrlSanitizeError("host is not a valid domain name")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        raise UrlSanitizeError("host is an ambiguous numeric address")
    return host, None


def _is_private(host: str, address: IPAddress | None) -> bool:
    if address is None:
        return host == "localhost" or host.endswith(".localhost")
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return not address.is_global


def _normalize_allow_entry(entry: object) -> str:
    if not isinstance(entry, str) or not entry:
        raise UrlSanitizeError("allowed_hosts entries must be non-empty strings")
    wildcard = entry.startswith("*.")
    name = entry[2:] if wildcard else entry
    if name.startswith("[") and name.endswith("]"):
        host, _ = _normalize_host(name[1:-1], bracketed=True)
    elif ":" in name:
        host, _ = _normalize_host(name, bracketed=True)
    else:
        host, _ = _normalize_host(name, bracketed=False)
    if wildcard and ":" in host:
        raise UrlSanitizeError("wildcard allowed_hosts entries must be domain names")
    return f"*.{host}" if wildcard else host


def _remove_dot_segments(path: str) -> str:
    """Resolve ``.`` and ``..`` segments as described in RFC 3986 section 5.2.4."""
    if not path:
        return path
    output: list[str] = []
    segments = path.split("/")[1:]
    for segment in segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments[-1] in (".", ".."):
        output.append("")
    return "/" + "/".join(output)
