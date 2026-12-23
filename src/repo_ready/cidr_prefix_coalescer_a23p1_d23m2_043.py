"""CIDR prefix coalescer: merge adjacent and overlapping networks.

Given any mix of IPv4 and IPv6 CIDR networks, ``coalesce_networks`` returns
the minimal list of prefixes covering exactly the same addresses.  Networks
contained in another are dropped and sibling halves are merged into their
parent prefix, repeatedly, until nothing more can be combined.

Output is canonical and deterministic: all IPv4 networks come first, then all
IPv6 networks, each group sorted by network address and then prefix length,
and string output uses the compressed form produced by :mod:`ipaddress`
(for example ``2001:db8::/32``).  The result does not depend on input order
or duplicates.

Inputs may be strings such as ``"10.0.0.0/24"`` or ``"2001:db8::/48"``, bare
addresses (treated as single-host ``/32`` or ``/128`` prefixes), or existing
:class:`ipaddress.IPv4Network` / :class:`ipaddress.IPv6Network` objects.  By
default host bits must be zero; pass ``strict=False`` to mask them off
instead.  Invalid values raise ``TypeError`` or ``ValueError`` naming the
position of the offending entry.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from typing import TypeAlias

IPNetwork: TypeAlias = ipaddress.IPv4Network | ipaddress.IPv6Network
NetworkInput: TypeAlias = str | IPNetwork


def parse_network(value: NetworkInput, *, strict: bool = True) -> IPNetwork:
    """Parse ``value`` into an IPv4 or IPv6 network.

    Surrounding whitespace in strings is ignored.  Raises ``TypeError`` when
    ``value`` is neither a string nor a network object, and ``ValueError``
    when the string is empty, malformed, or (with ``strict=True``) has host
    bits set.
    """
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise TypeError(f"network must be a str or ip network, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError("network must be a non-empty string")
    try:
        return ipaddress.ip_network(text, strict=strict)
    except ValueError as exc:
        raise ValueError(f"invalid CIDR network {text!r}: {exc}") from None


def coalesce_networks(networks: Iterable[NetworkInput], *, strict: bool = True) -> list[IPNetwork]:
    """Return the minimal sorted list of networks covering ``networks``.

    IPv4 results precede IPv6 results; each group is sorted by address and
    prefix length.  An empty input yields an empty list.  Raises
    ``TypeError`` when ``networks`` is a bare string or not iterable, and
    ``TypeError``/``ValueError`` (prefixed with the entry index) for invalid
    entries.
    """
    if isinstance(networks, (str, bytes)):
        raise TypeError("networks must be an iterable of networks, not a single string")
    try:
        entries = iter(networks)
    except TypeError:
        raise TypeError(f"networks must be iterable, got {type(networks).__name__}") from None

    ipv4: list[ipaddress.IPv4Network] = []
    ipv6: list[ipaddress.IPv6Network] = []
    for index, entry in enumerate(entries):
        try:
            network = parse_network(entry, strict=strict)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"networks[{index}]: {exc}") from None
        if isinstance(network, ipaddress.IPv4Network):
            ipv4.append(network)
        else:
            ipv6.append(network)

    merged: list[IPNetwork] = []
    merged.extend(sorted(ipaddress.collapse_addresses(ipv4)))
    merged.extend(sorted(ipaddress.collapse_addresses(ipv6)))
    return merged


def coalesce_cidrs(networks: Iterable[NetworkInput], *, strict: bool = True) -> list[str]:
    """Return ``coalesce_networks`` output as canonical CIDR strings."""
    return [network.with_prefixlen for network in coalesce_networks(networks, strict=strict)]
