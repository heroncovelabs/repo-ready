"""Deterministic parser for ``/etc/resolv.conf`` files.

The rules follow ``resolv.conf(5)`` as implemented by glibc:

- ``nameserver ADDRESS``: one IPv4 or IPv6 address (optionally with a ``%zone``),
  reported in canonical form and in file order. glibc only uses the first
  :data:`MAX_NAMESERVERS`; all are kept here and the extra ones are reported.
- ``domain NAME`` and ``search NAME...``: the last such line wins.
- ``options OPTION...``: options accumulate across lines and a repeated option
  keeps its last value. Flags are typed as ``True`` and ``ndots``, ``timeout``
  and ``attempts`` as ``int``, capped at the values in :data:`INTEGER_OPTION_CAPS`.

Lines starting with ``#`` or ``;`` are comments. Unlike glibc, leading
whitespace before a keyword is accepted and a later token starting with ``#`` or
``;`` begins a trailing comment. Keywords and option names are case-sensitive.

Anything that cannot be used is never guessed at: it is recorded as a
:class:`ResolvConfIssue` and otherwise skipped, so parsing any text succeeds.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

__all__ = [
    "FLAG_OPTIONS",
    "INTEGER_OPTION_CAPS",
    "MAX_NAMESERVERS",
    "ResolvConf",
    "ResolvConfIssue",
    "parse_resolv_conf",
    "parse_resolv_conf_file",
]

MAX_NAMESERVERS = 3

INTEGER_OPTION_CAPS: Mapping[str, int] = MappingProxyType({"attempts": 5, "ndots": 15, "timeout": 30})

FLAG_OPTIONS: frozenset[str] = frozenset(
    {
        "debug",
        "edns0",
        "inet6",
        "ip6-bytestring",
        "ip6-dotint",
        "no-aaaa",
        "no-check-names",
        "no-ip6-dotint",
        "no-reload",
        "no-tld-query",
        "rotate",
        "single-request",
        "single-request-reopen",
        "trust-ad",
        "use-vc",
    }
)

_TOKEN = re.compile(r"[^ \t\r\f\v]+")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class ResolvConfIssue:
    """A problem found on a 1-based ``line``.

    ``code`` is one of ``missing_value``, ``extra_value``, ``invalid_nameserver``,
    ``excess_nameserver``, ``unknown_directive``, ``unknown_option``,
    ``invalid_option_value`` or ``capped_option_value``. ``token`` is the
    offending text, or the keyword when a value is missing.
    """

    line: int
    code: str
    token: str


@dataclass(frozen=True)
class ResolvConf:
    """Parsed contents of a ``resolv.conf`` file.

    ``options`` holds only the options present in the file, sorted by name, as a
    read-only mapping. ``issues`` are in file order.
    """

    nameservers: tuple[str, ...]
    search: tuple[str, ...]
    options: Mapping[str, bool | int]
    issues: tuple[ResolvConfIssue, ...]

    def to_dict(self) -> dict:
        """Return a JSON-serialisable copy of the parsed data."""
        return {
            "nameservers": list(self.nameservers),
            "search": list(self.search),
            "options": dict(self.options),
            "issues": [{"line": i.line, "code": i.code, "token": i.token} for i in self.issues],
        }


def _tokens(line: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN.findall(line):
        if token.startswith(("#", ";")):
            break
        tokens.append(token)
    return tokens


def _canonical_address(value: str) -> str | None:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return None


def _parse_option(token: str) -> tuple[str, bool | int | None, str | None]:
    """Return ``(name, value, issue_code)``; a ``None`` value means "skip"."""
    name, separator, raw = token.partition(":")
    if name in FLAG_OPTIONS:
        if separator:
            return name, None, "invalid_option_value"
        return name, True, None
    if name not in INTEGER_OPTION_CAPS:
        return name, None, "unknown_option"
    if not _DIGITS.fullmatch(raw):
        return name, None, "invalid_option_value"
    cap = INTEGER_OPTION_CAPS[name]
    digits = raw.lstrip("0") or "0"
    # Compare lengths first: int() rejects extremely long digit strings.
    if len(digits) > len(str(cap)) or int(digits) > cap:
        return name, cap, "capped_option_value"
    return name, int(digits), None


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse the text of a ``resolv.conf`` file.

    Raises ``TypeError`` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    nameservers: list[str] = []
    search: tuple[str, ...] = ()
    options: dict[str, bool | int] = {}
    issues: list[ResolvConfIssue] = []

    for number, line in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        tokens = _tokens(line)
        if not tokens:
            continue
        keyword, values = tokens[0], tokens[1:]

        def report(code: str, token: str) -> None:
            issues.append(ResolvConfIssue(number, code, token))

        if keyword not in ("nameserver", "domain", "search", "options"):
            report("unknown_directive", keyword)
        elif not values:
            report("missing_value", keyword)
        elif keyword == "search":
            search = tuple(values)
        elif keyword == "options":
            for token in values:
                name, value, code = _parse_option(token)
                if code is not None:
                    report(code, token)
                if value is not None:
                    options[name] = value
        else:
            value = values[0]
            if keyword == "domain":
                search = (value,)
            else:
                address = _canonical_address(value)
                if address is None:
                    report("invalid_nameserver", value)
                else:
                    nameservers.append(address)
                    if len(nameservers) > MAX_NAMESERVERS:
                        report("excess_nameserver", value)
            for extra in values[1:]:
                report("extra_value", extra)

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=search,
        options=MappingProxyType(dict(sorted(options.items()))),
        issues=tuple(issues),
    )


def parse_resolv_conf_file(path: str | Path = "/etc/resolv.conf") -> ResolvConf:
    """Read and parse ``path``, replacing bytes that are not valid UTF-8.

    Raises ``OSError`` (for example ``FileNotFoundError``) if it cannot be read.
    """
    return parse_resolv_conf(Path(path).read_bytes().decode("utf-8", errors="replace"))
