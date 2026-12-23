"""Parse ``/etc/hosts`` format files into address-to-hostname mappings.

Each line is an IPv4 or IPv6 address followed by one or more hostnames,
separated by blanks. ``#`` starts a comment that runs to the end of the line,
and blank lines are ignored.

Two kinds of issue are flagged, and a flagged line contributes nothing to the
entries or the mapping:

``invalid_ip``
    The first field is not an address accepted by :mod:`ipaddress` (for
    example ``256.0.0.1``, ``127.1``, a CIDR prefix or a bare hostname).
``missing_hostname``
    The address is valid but no hostname follows it.

Addresses are reported in the canonical form of :mod:`ipaddress`, so different
spellings of one address share a mapping key. IPv6 zone identifiers such as
``fe80::1%lo0`` are accepted and kept. Hostnames are not validated.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path

__all__ = ["parse_hosts", "parse_hosts_file"]

_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_FIELD = re.compile(r"[^ \t\v\f]+")


def parse_hosts(text: str) -> dict:
    """Parse the contents of a hosts file.

    Returns a dict with:

    - ``entries``: per valid line in file order, ``{"line", "address",
      "version", "hostnames"}`` where ``line`` is 1-based, ``version`` is
      ``4`` or ``6`` and ``hostnames`` are as written
    - ``mapping``: canonical address -> hostnames, merged across lines in
      first-seen order; names differing only in case are listed once, using
      the first spelling
    - ``issues``: per flagged line in file order, ``{"line", "kind",
      "address", "hostnames"}`` where ``address`` is the field as written
    - ``ok``: true when there are no issues
    """
    entries: list[dict] = []
    issues: list[dict] = []
    # address -> {case-folded hostname: first spelling}
    names_by_address: dict[str, dict[str, str]] = {}

    for number, line in enumerate(_LINE_BREAK.split(text.removeprefix("\ufeff")), start=1):
        fields = _FIELD.findall(line.partition("#")[0])
        if not fields:
            continue
        raw_address, *hostnames = fields

        try:
            address = ipaddress.ip_address(raw_address)
        except ValueError:
            kind = "invalid_ip"
        else:
            kind = None if hostnames else "missing_hostname"
        if kind:
            issues.append({"line": number, "kind": kind, "address": raw_address, "hostnames": hostnames})
            continue

        canonical = str(address)
        entries.append(
            {"line": number, "address": canonical, "version": address.version, "hostnames": hostnames}
        )
        names = names_by_address.setdefault(canonical, {})
        for hostname in hostnames:
            names.setdefault(hostname.casefold(), hostname)

    return {
        "entries": entries,
        "mapping": {address: list(names.values()) for address, names in names_by_address.items()},
        "issues": issues,
        "ok": not issues,
    }


def parse_hosts_file(path: str | Path) -> dict:
    """Read ``path`` and parse it with :func:`parse_hosts`.

    Undecodable bytes are replaced rather than rejected, so a stray byte in a
    comment does not hide the other entries. A missing or unreadable file
    raises ``OSError``.
    """
    return parse_hosts(Path(path).read_text(encoding="utf-8", errors="replace"))
