"""Validate and normalize untrusted HTTP(S) URLs before fetching them.

``sanitize_url`` accepts only ``http``/``https`` URLs and returns a canonical
form: lowercase scheme and IDNA-encoded host, default ports removed, escapes of
unreserved characters decoded and all other escapes uppercased, dot segments
resolved, query parameters sorted by key then value, and the fragment dropped.

Embedded credentials, whitespace or control characters, backslashes, malformed
ports, hosts or percent-escapes, and hosts outside ``SanitizePolicy.
allowed_hosts`` are rejected.  Unless ``allow_private`` is set, IP literals
that are not globally routable, ``localhost`` names, and ambiguous numeric
hosts such as ``2130706433`` or ``0x7f.1`` are rejected to guard against SSRF.
Hostnames are never resolved, so DNS rebinding must still be handled by the
caller at connect time.

Errors raise ``UrlSanitizeError`` whose message never echoes the input, so
credentials inside rejected URLs do not leak into logs.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048
MAX_HOST_LENGTH = 253

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMERIC_LABEL = re.compile(r"0x[0-9a-f]*|[0-9]+")
_ESCAPE = re.compile(r"%[0-9A-Fa-f]{2}")
_BAD_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f\\]")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class UrlSanitizeError(ValueError):
    """Raised when a URL, a batch of URLs, or a policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by ``sanitize_url``.

    ``allowed_hosts`` holds exact hosts or ``*.domain`` wildcards matching any
    subdomain (not the domain itself); an empty tuple allows every host.
    Entries are normalized to a sorted, deduplicated tuple of lowercase IDNA
    names or compressed IP addresses.
    """

    allowed_hosts: tuple[str, ...] = ()
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_hosts, tuple):
            raise UrlSanitizeError("allowed_hosts must be a tuple of strings")
        if not isinstance(self.allow_private, bool):
            raise UrlSanitizeError("allow_private must be a bool")
        if (
            isinstance(self.max_length, bool)
            or not isinstance(self.max_length, int)
            or self.max_length < 1
        ):
            raise UrlSanitizeError("max_length must be a positive integer")
        hosts = sorted({_normalize_allowed_host(entry) for entry in self.allowed_hosts})
        object.__setattr__(self, "allowed_hosts", tuple(hosts))


@dataclass(frozen=True)
class SanitizedUrl:
    """A URL that passed validation, with its canonical components.

    ``port`` is ``None`` when the URL used (or omitted) the scheme's default.
    ``query`` holds the decoded parameters in sorted order.
    """

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Rejection:
    """One input of ``sanitize_many`` that failed, by position in the input."""

    index: int
    reason: str


@dataclass(frozen=True)
class BatchResult:
    """Outcome of ``sanitize_many``.

    ``accepted`` is deduplicated by canonical URL and sorted by it;
    ``rejected`` follows input order.
    """

    accepted: tuple[SanitizedUrl, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    policy = _resolve_policy(policy)
    if not isinstance(url, str):
        raise UrlSanitizeError("url must be a string")
    text = url.strip()
    if not text:
        raise UrlSanitizeError("url is empty")
    if len(text) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHARS.search(text):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")
    if _BAD_ESCAPE.search(text):
        raise UrlSanitizeError("url contains a malformed percent-escape")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise UrlSanitizeError("url is malformed") from None

    scheme = parts.scheme
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError("url scheme must be http or https")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    host, address = _parse_host(parts.hostname)
    if parts.netloc.startswith("[") != isinstance(address, ipaddress.IPv6Address):
        raise UrlSanitizeError("host is malformed")
    if port == 0:
        raise UrlSanitizeError("url port must be between 1 and 65535")
    if port == DEFAULT_PORTS[scheme]:
        port = None

    if not policy.allow_private and not _is_public(host, address):
        raise UrlSanitizeError("host is private or local")
    if not _host_allowed(host, policy.allowed_hosts):
        raise UrlSanitizeError("host is not in the allowlist")

    path = _normalize_path(parts.path)
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    netloc = f"[{host}]" if address is not None and address.version == 6 else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    canonical = f"{scheme}://{netloc}{path}"
    if query:
        canonical = f"{canonical}?{urlencode(query, quote_via=quote)}"
    return SanitizedUrl(canonical, scheme, host, port, path, query)


def sanitize_many(urls: Iterable[str], policy: SanitizePolicy | None = None) -> BatchResult:
    """Sanitize every URL in ``urls``, collecting failures instead of raising.

    Non-string or otherwise malformed entries become ``Rejection`` records;
    only an invalid ``urls`` container or ``policy`` raises.
    """
    if isinstance(urls, (str, bytes)) or not isinstance(urls, Iterable):
        raise UrlSanitizeError("urls must be an iterable of strings")
    policy = _resolve_policy(policy)
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[Rejection] = []
    for index, url in enumerate(urls):
        try:
            result = sanitize_url(url, policy)
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index, str(exc)))
        else:
            accepted.setdefault(result.url, result)
    return BatchResult(tuple(accepted[key] for key in sorted(accepted)), tuple(rejected))


def _resolve_policy(policy: SanitizePolicy | None) -> SanitizePolicy:
    if policy is None:
        return SanitizePolicy()
    if not isinstance(policy, SanitizePolicy):
        raise UrlSanitizeError("policy must be a SanitizePolicy")
    return policy


def _parse_host(host: str) -> tuple[str, IPAddress | None]:
    """Return the canonical host text and, for IP literals, the address."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return address.compressed, address
    try:
        name = host.removesuffix(".").lower().encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError("host is not a valid hostname") from None
    labels = name.split(".")
    if len(name) > MAX_HOST_LENGTH or not all(_LABEL.fullmatch(label) for label in labels):
        raise UrlSanitizeError("host is not a valid hostname")
    if _NUMERIC_LABEL.fullmatch(labels[-1]):
        raise UrlSanitizeError("host is an ambiguous numeric address")
    return name, None


def _normalize_allowed_host(entry: object) -> str:
    if not isinstance(entry, str) or not entry:
        raise UrlSanitizeError("allowed_hosts entries must be non-empty strings")
    if entry.startswith("*."):
        name, address = _parse_host(entry[2:])
        if address is not None:
            raise UrlSanitizeError("allowed_hosts wildcards must name a domain")
        return f"*.{name}"
    return _parse_host(entry)[0]


def _is_public(host: str, address: IPAddress | None) -> bool:
    if address is None:
        return host != "localhost" and not host.endswith(".localhost")
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


def _host_allowed(host: str, allowed_hosts: tuple[str, ...]) -> bool:
    if not allowed_hosts:
        return True
    for entry in allowed_hosts:
        if entry.startswith("*."):
            if host.endswith(entry[1:]):
                return True
        elif host == entry:
            return True
    return False


def _normalize_path(path: str) -> str:
    """Decode unreserved escapes, resolve dot segments, and re-quote."""
    path = _ESCAPE.sub(_normalize_escape, path)
    segments = path.split("/")[1:] if path else [""]
    output: list[str] = []
    for segment in segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments[-1] in (".", ".."):
        output.append("")
    return quote("/" + "/".join(output), safe=_PATH_SAFE)


def _normalize_escape(match: re.Match[str]) -> str:
    char = chr(int(match.group(0)[1:], 16))
    return char if char in _UNRESERVED else match.group(0).upper()
