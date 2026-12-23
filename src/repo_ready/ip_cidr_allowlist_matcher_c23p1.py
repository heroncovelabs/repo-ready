"""Match IPv4 and IPv6 addresses against CIDR allowlists.

Pure standard library (:mod:`ipaddress`).  Inputs are strict:

- addresses and CIDR entries must be non-empty strings with no whitespace;
- IPv6 zone identifiers (``fe80::1%eth0``) are rejected;
- CIDR entries must carry an explicit prefix length and must not have host
  bits set (``10.0.0.1/8`` is rejected; use ``10.0.0.0/8``).

:class:`AllowlistMatcher` stores the de-duplicated networks in a canonical
order.  :meth:`AllowlistMatcher.match` returns the most specific (longest
prefix) network containing an address, or ``None``.  An address only matches
networks of its own IP version.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from typing import Union

__all__ = ["AllowlistMatcher", "IPAddress", "IPNetwork", "parse_address", "parse_network"]

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]


def _clean(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {value!r}")
    if not value:
        raise ValueError(f"{field} must not be empty")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"{field} must not contain whitespace: {value!r}")
    if "%" in value:
        raise ValueError(f"{field} must not contain an IPv6 zone identifier: {value!r}")
    return value


def parse_address(value: str) -> IPAddress:
    """Return ``value`` as an IPv4 or IPv6 address object.

    Raises :class:`ValueError` for non-strings, empty or whitespace-padded
    text, zone identifiers and anything :mod:`ipaddress` rejects.
    """
    text = _clean(value, "address")
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        raise ValueError(f"invalid IP address: {text!r}") from None


def parse_network(value: str) -> IPNetwork:
    """Return ``value`` as a strict IPv4 or IPv6 network object.

    The prefix length is mandatory and no host bits may be set.  Raises
    :class:`ValueError` otherwise.
    """
    text = _clean(value, "CIDR")
    if "/" not in text:
        raise ValueError(f"CIDR must include a prefix length: {text!r}")
    try:
        return ipaddress.ip_network(text, strict=True)
    except ValueError:
        raise ValueError(f"invalid CIDR network: {text!r}") from None


def _network_order(network: IPNetwork) -> tuple[int, int, int]:
    return (network.version, int(network.network_address), network.prefixlen)


class AllowlistMatcher:
    """An immutable allowlist of IPv4 and IPv6 networks.

    Raises :class:`ValueError` when ``cidrs`` is a bare string, is empty, or
    contains any malformed entry.
    """

    def __init__(self, cidrs: Iterable[str]) -> None:
        if isinstance(cidrs, str):
            raise ValueError("cidrs must be an iterable of CIDR strings, not one string")
        networks = {parse_network(cidr) for cidr in cidrs}
        if not networks:
            raise ValueError("allowlist must contain at least one CIDR")
        self._networks: tuple[IPNetwork, ...] = tuple(sorted(networks, key=_network_order))

    @property
    def networks(self) -> tuple[str, ...]:
        """The canonical, de-duplicated, sorted CIDR strings of the allowlist."""
        return tuple(str(network) for network in self._networks)

    def match(self, address: str) -> str | None:
        """Return the most specific allowlisted CIDR containing ``address``, or ``None``.

        Raises :class:`ValueError` when ``address`` is malformed.
        """
        ip = parse_address(address)
        best: IPNetwork | None = None
        for network in self._networks:
            if network.version != ip.version or ip not in network:
                continue
            if best is None or network.prefixlen > best.prefixlen:
                best = network
        return None if best is None else str(best)

    def allows(self, address: str) -> bool:
        """Return ``True`` when ``address`` falls inside any allowlisted network."""
        return self.match(address) is not None
