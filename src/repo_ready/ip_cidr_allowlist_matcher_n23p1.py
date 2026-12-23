"""Match IPv4 and IPv6 addresses against CIDR allowlists.

``parse_address`` and ``parse_network`` wrap :mod:`ipaddress` with strict
validation: inputs must be ``str`` values without surrounding whitespace,
IPv6 zone identifiers (``fe80::1%eth0``) are rejected, networks must spell out
an explicit ``/prefix`` and may not have host bits set. ``build_allowlist``
turns CIDR strings into a sorted, de-duplicated :class:`CidrAllowlist`, whose
``match`` method returns the most specific network containing an address.

IPv4-mapped IPv6 addresses (``::ffff:192.0.2.1``) are matched as their IPv4
equivalent so that dual-stack sockets cannot bypass IPv4 rules.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]


class AllowlistError(ValueError):
    """Raised when an address, network, or allowlist input is invalid."""


def _require_clean_text(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise AllowlistError(f"{kind} must be a str, got {type(value).__name__}")
    if not value:
        raise AllowlistError(f"{kind} must not be empty")
    if value != value.strip():
        raise AllowlistError(f"{kind} must not have surrounding whitespace: {value!r}")
    if "%" in value:
        raise AllowlistError(f"{kind} must not contain an IPv6 zone identifier: {value!r}")
    return value


def parse_address(value: str) -> IPAddress:
    """Parse ``value`` as a single IPv4 or IPv6 address.

    Raises :class:`AllowlistError` for non-string, empty, padded, zoned, or
    otherwise malformed input (including IPv4 octets with leading zeros).
    """
    text = _require_clean_text(value, "address")
    try:
        return ipaddress.ip_address(text)
    except ValueError as exc:
        raise AllowlistError(f"invalid IP address: {text!r}") from exc


def parse_network(value: str) -> IPNetwork:
    """Parse ``value`` as a CIDR network such as ``10.0.0.0/8`` or ``2001:db8::/32``.

    The prefix length must be given explicitly and host bits must be zero;
    ``10.0.0.1/8`` is rejected rather than silently truncated.
    """
    text = _require_clean_text(value, "network")
    if text.count("/") != 1:
        raise AllowlistError(f"network must have exactly one '/prefix': {text!r}")
    prefix = text.split("/", 1)[1]
    if not prefix.isdigit() or not prefix.isascii():
        raise AllowlistError(f"network prefix must be a decimal length: {text!r}")
    try:
        return ipaddress.ip_network(text, strict=True)
    except ValueError as exc:
        raise AllowlistError(f"invalid CIDR network: {text!r} ({exc})") from exc


def _normalize(address: IPAddress) -> IPAddress:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _sort_key(network: IPNetwork) -> tuple[int, int, int]:
    return (network.version, int(network.network_address), network.prefixlen)


@dataclass(frozen=True)
class CidrAllowlist:
    """An immutable, deterministically ordered set of allowed networks.

    ``networks`` is sorted by IP version, network address, then prefix length,
    with duplicates removed.
    """

    networks: tuple[IPNetwork, ...]

    def match(self, address: str) -> IPNetwork | None:
        """Return the most specific network containing ``address``, or ``None``."""
        candidate = _normalize(parse_address(address))
        best: IPNetwork | None = None
        for network in self.networks:
            if network.version != candidate.version or candidate not in network:
                continue
            if best is None or network.prefixlen > best.prefixlen:
                best = network
        return best

    def is_allowed(self, address: str) -> bool:
        """Return whether ``address`` falls inside any allowlisted network."""
        return self.match(address) is not None

    def to_strings(self) -> list[str]:
        """Return the allowlist networks in canonical CIDR notation."""
        return [network.with_prefixlen for network in self.networks]


def build_allowlist(cidrs: Iterable[str]) -> CidrAllowlist:
    """Build a :class:`CidrAllowlist` from CIDR strings.

    A bare ``str`` is rejected (it would otherwise be iterated character by
    character). An empty iterable yields an allowlist that allows nothing.
    """
    if isinstance(cidrs, (str, bytes)):
        raise AllowlistError("cidrs must be an iterable of strings, not a single string")
    try:
        items = list(cidrs)
    except TypeError as exc:
        raise AllowlistError(
            f"cidrs must be an iterable of strings, got {type(cidrs).__name__}"
        ) from exc
    networks = {parse_network(item) for item in items}
    return CidrAllowlist(networks=tuple(sorted(networks, key=_sort_key)))


def is_allowed(address: str, cidrs: Iterable[str]) -> bool:
    """Return whether ``address`` matches any network in ``cidrs``."""
    return build_allowlist(cidrs).is_allowed(address)


def filter_allowed(addresses: Iterable[str], cidrs: Iterable[str]) -> list[str]:
    """Return the addresses from ``addresses`` that are allowed, in input order.

    Every address is validated; one invalid entry raises :class:`AllowlistError`.
    """
    if isinstance(addresses, (str, bytes)):
        raise AllowlistError("addresses must be an iterable of strings, not a single string")
    allowlist = build_allowlist(cidrs)
    return [address for address in addresses if allowlist.is_allowed(address)]
