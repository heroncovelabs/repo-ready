"""Validate and normalize HTTP/HTTPS URLs against a host allowlist (variant d28d-132).

:func:`sanitize_url` fails closed: anything it does not positively recognise
raises :class:`UrlSanitizeError`.  Normalization lower-cases the scheme and host,
drops a trailing host dot, the default port and the fragment, canonicalizes
percent escapes, resolves dot segments and sorts query items by key (repeated
keys keep their relative order).

SSRF protection: only public IP addresses are accepted, ``localhost`` names and
non-canonical IPv4 spellings are rejected, and the allowlist never overrides
these rules.  No DNS lookup is made here.  To check the addresses behind a host
name, pass ``resolver``; the client must then connect to an address checked that
way, otherwise DNS rebinding remains possible.

Only the Python standard library is used and all output is deterministic.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

__all__ = [
    "MAX_URL_LENGTH",
    "SanitizedUrl",
    "UrlSanitizeError",
    "sanitize_url",
    "sanitize_urls",
]

MAX_URL_LENGTH = 2048

_DEFAULT_PORTS = {"http": 80, "https": 443}
_URL_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?P<authority>[^/?#]*)"
    r"(?P<path>[^?#]*)(?:\?(?P<query>[^#]*))?(?:#[^#]*)?"
)
# Printable ASCII without space, '"', '<', '>', '\', '^', '`', '{', '|' and '}'.
_CHARS_RE = re.compile(r"[!#-;=?-\[\]_a-z~]+")
_BAD_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_PERCENT_RE = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED_RE = re.compile(r"[A-Za-z0-9._~-]")
_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMERIC_LABEL_RE = re.compile(r"[0-9]+|0x[0-9a-f]*")
_PORT_RE = re.compile(r"[1-9][0-9]{0,4}")
_GLOBAL_IPV6 = ipaddress.ip_network("2000::/3")
# Ranges inside 2000::/3 that tunnel to IPv4 or are not publicly routed.
_BLOCKED_IPV6 = tuple(ipaddress.ip_network(net) for net in ("2001::/32", "2002::/16", "3fff::/20"))

Resolver = Callable[[str], Iterable[str]]


class UrlSanitizeError(ValueError):
    """Raised when a URL, allowlist or resolved address is not acceptable."""


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL and its normalized parts.

    ``host`` has no brackets, ``port`` is the effective port and a query item
    written without ``=`` has the value ``None``.
    """

    url: str
    scheme: str
    host: str
    port: int
    path: str
    query: tuple[tuple[str, str | None], ...]


def _parse_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def _require_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    public = address.is_global and not address.is_multicast and not address.is_reserved
    if address.version == 6:
        # ``is_reserved`` and ``is_global`` alone are too permissive for IPv6.
        public = (
            address.is_global
            and address in _GLOBAL_IPV6
            and not any(address in net for net in _BLOCKED_IPV6)
        )
    if not public:
        raise UrlSanitizeError(f"non-public IP address: {address}")


def _normalize_host(host: str, *, bracketed: bool) -> str:
    """Return the canonical spelling of ``host`` without judging reachability."""
    if bracketed:
        address = _parse_ip(host)
        if address is None or address.version != 6 or "%" in host:
            raise UrlSanitizeError(f"invalid IPv6 address: {host!r}")
        return address.compressed
    # Check ASCII before lower(): some non-ASCII letters lower-case to ASCII.
    if not host.isascii():
        raise UrlSanitizeError(f"invalid host: {host!r}")
    name = host.lower().removesuffix(".")
    labels = name.split(".")
    if len(name) > 253 or not all(_LABEL_RE.fullmatch(label) for label in labels):
        raise UrlSanitizeError(f"invalid host: {host!r}")
    # Clients read hosts ending in a number as IPv4 (127.1, 0x7f000001, ...).
    if _NUMERIC_LABEL_RE.fullmatch(labels[-1]):
        address = _parse_ip(name)
        if address is None:
            raise UrlSanitizeError(f"non-canonical IPv4 address: {host!r}")
    return name


def _parse_allowlist(allowed_hosts: Iterable[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """Split the allowlist into exact hosts and ``*.`` wildcard suffixes."""
    if isinstance(allowed_hosts, (str, bytes)) or not isinstance(allowed_hosts, Iterable):
        raise UrlSanitizeError("allowed_hosts must be a collection of host strings")
    exact: set[str] = set()
    suffixes: set[str] = set()
    for entry in allowed_hosts:
        if not isinstance(entry, str):
            raise UrlSanitizeError(f"allowlist entry must be a string: {entry!r}")
        if entry.startswith("*."):
            name = _normalize_host(entry[2:], bracketed=False)
            if _parse_ip(name) is not None:
                raise UrlSanitizeError(f"wildcard cannot be used with an IP address: {entry!r}")
            suffixes.add("." + name)
        elif entry.startswith("[") and entry.endswith("]"):
            exact.add(_normalize_host(entry[1:-1], bracketed=True))
        else:
            exact.add(_normalize_host(entry, bracketed=":" in entry))
    if not exact and not suffixes:
        raise UrlSanitizeError("allowed_hosts must not be empty")
    return frozenset(exact), tuple(sorted(suffixes))


def _normalize_percent(text: str) -> str:
    """Decode escaped unreserved characters and upper-case all other escapes."""

    def replace(match: re.Match[str]) -> str:
        char = chr(int(match[1], 16))
        return char if _UNRESERVED_RE.fullmatch(char) else match[0].upper()

    return _PERCENT_RE.sub(replace, text)


def _normalize_path(path: str) -> str:
    if not path:
        return "/"
    segments = _normalize_percent(path).split("/")[1:]
    kept: list[str] = []
    for segment in segments:
        if segment == "..":
            if kept:
                kept.pop()
        elif segment != ".":
            kept.append(segment)
    if segments[-1] in (".", ".."):
        kept.append("")
    return "/" + "/".join(kept)


def _parse_query(query: str) -> tuple[tuple[str, str | None], ...]:
    if not query:
        return ()
    items: list[tuple[str, str | None]] = []
    for item in query.split("&"):
        key, separator, value = item.partition("=")
        if not key:
            raise UrlSanitizeError(f"query item without a key: {item!r}")
        items.append((_normalize_percent(key), _normalize_percent(value) if separator else None))
    return tuple(sorted(items, key=lambda pair: pair[0]))


def _sanitize(
    url: str,
    exact: frozenset[str],
    suffixes: tuple[str, ...],
    resolver: Resolver | None,
) -> SanitizedUrl:
    if not isinstance(url, str):
        raise UrlSanitizeError("url must be a string")
    if not url:
        raise UrlSanitizeError("url must not be empty")
    if len(url) > MAX_URL_LENGTH:
        raise UrlSanitizeError(f"url is longer than {MAX_URL_LENGTH} characters")
    if not _CHARS_RE.fullmatch(url) or _BAD_PERCENT_RE.search(url):
        raise UrlSanitizeError("url contains a forbidden character or malformed percent escape")
    match = _URL_RE.fullmatch(url)
    if match is None:
        raise UrlSanitizeError("url is not an absolute URL")
    scheme = match["scheme"].lower()
    if scheme not in _DEFAULT_PORTS:
        raise UrlSanitizeError(f"unsupported scheme: {scheme!r}")

    authority = match["authority"]
    if "@" in authority:
        raise UrlSanitizeError("credentials in the URL are not allowed")
    parts = re.fullmatch(r"(?:\[([^\[\]]*)\]|([^\[\]:]*))(?::(.*))?", authority)
    if parts is None:
        raise UrlSanitizeError(f"malformed authority: {authority!r}")
    bracketed = parts[1] is not None
    host = _normalize_host(parts[1] if bracketed else parts[2], bracketed=bracketed)
    port = _DEFAULT_PORTS[scheme]
    if parts[3] is not None:
        if not _PORT_RE.fullmatch(parts[3]) or int(parts[3]) > 65535:
            raise UrlSanitizeError(f"invalid port: {parts[3]!r}")
        port = int(parts[3])

    if host == "localhost" or host.endswith(".localhost"):
        raise UrlSanitizeError(f"local host name: {host!r}")
    address = _parse_ip(host)
    if address is not None:
        _require_public(address)
    if host not in exact and (address is not None or not host.endswith(suffixes)):
        raise UrlSanitizeError(f"host is not allowed: {host!r}")
    if address is None and resolver is not None:
        _check_resolved(host, resolver)

    path = _normalize_path(match["path"])
    query = _parse_query(match["query"] or "")
    netloc = f"[{host}]" if bracketed else host
    if port != _DEFAULT_PORTS[scheme]:
        netloc += f":{port}"
    normalized = f"{scheme}://{netloc}{path}"
    if query:
        normalized += "?" + "&".join(k if v is None else f"{k}={v}" for k, v in query)
    return SanitizedUrl(normalized, scheme, host, port, path, query)


def _check_resolved(host: str, resolver: Resolver) -> None:
    """Require that ``host`` resolves, and only to public addresses."""
    try:
        results = list(resolver(host))
    except OSError as exc:
        raise UrlSanitizeError(f"cannot resolve host: {host!r}") from exc
    if not results:
        raise UrlSanitizeError(f"host resolved to no address: {host!r}")
    for result in results:
        address = _parse_ip(result) if isinstance(result, str) else None
        if address is None:
            raise UrlSanitizeError(f"resolver returned an invalid address: {result!r}")
        _require_public(address)


def sanitize_url(
    url: str,
    *,
    allowed_hosts: Iterable[str],
    resolver: Resolver | None = None,
) -> SanitizedUrl:
    """Validate ``url`` and return its normalized form.

    ``allowed_hosts`` holds host names, IP addresses or ``*.example.com``
    wildcards (subdomains only, not ``example.com`` itself).  ``resolver`` maps a
    host name to IP address strings; every one of them must be public.
    """
    exact, suffixes = _parse_allowlist(allowed_hosts)
    return _sanitize(url, exact, suffixes, resolver)


def sanitize_urls(
    urls: Iterable[str],
    *,
    allowed_hosts: Iterable[str],
    resolver: Resolver | None = None,
) -> list[SanitizedUrl]:
    """Sanitize every URL; return unique results ordered by normalized URL.

    A single bad URL raises :class:`UrlSanitizeError` for the whole batch.
    """
    if isinstance(urls, (str, bytes)) or not isinstance(urls, Iterable):
        raise UrlSanitizeError("urls must be a collection of URL strings")
    exact, suffixes = _parse_allowlist(allowed_hosts)
    unique: dict[str, SanitizedUrl] = {}
    for url in urls:
        result = _sanitize(url, exact, suffixes, resolver)
        unique[result.url] = result
    return [unique[key] for key in sorted(unique)]
