"""Parse ``resolv.conf`` files into nameservers, search domains and typed options.

Syntax
------
Lines are separated by ``\\n``; fields are separated by ASCII whitespace.  A
field that starts with ``#`` or ``;`` begins a comment that runs to the end of
the line.  Directive and option names are case-sensitive.

``nameserver ADDRESS``
    Exactly one IPv4 or IPv6 address (an IPv6 ``%zone`` suffix is allowed).
    Addresses are kept as written, in file order, including duplicates and any
    beyond the three that common resolvers use.
``search DOMAIN...`` and ``domain DOMAIN``
    Both set the search list, and the last such line wins.  ``domain`` takes
    exactly one name.  Names are kept as written.
``options OPTION...``
    Options accumulate across lines.  ``ndots``, ``timeout`` and ``attempts``
    require a non-negative decimal value (``name:N``); the last value wins and
    values are not clamped.  The names in :data:`FLAG_OPTIONS` take no value.
    Any other option is preserved verbatim in ``unknown_options``.

Other directives (such as ``sortlist``) are not interpreted; they are preserved
in ``unknown_directives``.  Malformed input raises :class:`ResolvConfError`.

Only the Python standard library is used; results are fully deterministic.
"""

import ipaddress
import os
import re
from dataclasses import dataclass

__all__ = [
    "FLAG_OPTIONS",
    "INTEGER_OPTIONS",
    "ResolvConf",
    "ResolvConfError",
    "parse_resolv_conf",
    "parse_resolv_conf_file",
]

INTEGER_OPTIONS = frozenset({"attempts", "ndots", "timeout"})

FLAG_OPTIONS = frozenset(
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

_SEPARATOR = re.compile(r"[ \t\r\f\v]+")


class ResolvConfError(ValueError):
    """Malformed ``resolv.conf`` content; ``line`` is the 1-based line number."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class ResolvConf:
    """The parsed contents of a ``resolv.conf`` file.

    ``options`` holds ``(name, value)`` pairs sorted by name, where the value is
    an ``int`` for integer options and ``True`` for flags.  ``unknown_options``
    and ``unknown_directives`` keep file order.
    """

    nameservers: tuple[str, ...] = ()
    search: tuple[str, ...] = ()
    options: tuple[tuple[str, int | bool], ...] = ()
    unknown_options: tuple[str, ...] = ()
    unknown_directives: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def to_dict(self) -> dict:
        """Return a new JSON-serialisable dict with a stable key order."""
        return {
            "nameservers": list(self.nameservers),
            "search": list(self.search),
            "options": dict(self.options),
            "unknown_options": list(self.unknown_options),
            "unknown_directives": [
                [name, list(arguments)] for name, arguments in self.unknown_directives
            ],
        }


def _fields(line: str) -> list[str]:
    """Split ``line`` into fields, dropping any comment."""
    fields: list[str] = []
    for item in _SEPARATOR.split(line):
        if item.startswith(("#", ";")):
            break
        if item:
            fields.append(item)
    return fields


def _nameserver(arguments: list[str], line: int) -> str:
    if len(arguments) != 1:
        raise ResolvConfError(line, f"nameserver takes exactly one address, got {len(arguments)}")
    address = arguments[0]
    try:
        ipaddress.ip_address(address)
    except ValueError:
        raise ResolvConfError(line, f"invalid nameserver address {address!r}") from None
    return address


def _option(token: str, line: int) -> tuple[str, int | bool] | None:
    """Return the typed ``(name, value)`` for ``token``, or ``None`` if unknown."""
    name, colon, raw = token.partition(":")
    if name in FLAG_OPTIONS:
        if colon:
            raise ResolvConfError(line, f"option {name!r} takes no value")
        return name, True
    if name not in INTEGER_OPTIONS:
        return None
    message = f"option {name!r} requires a non-negative integer, got {token!r}"
    if not (raw.isascii() and raw.isdigit()):
        raise ResolvConfError(line, message)
    try:
        return name, int(raw)
    except ValueError:  # Exceeds the interpreter's integer digit limit.
        raise ResolvConfError(line, message) from None


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse the contents of a ``resolv.conf`` file.

    Args:
        text: The file contents.  Empty text gives an empty :class:`ResolvConf`.

    Returns:
        The parsed configuration.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ResolvConfError: A line contains a NUL character, a directive has no
            argument or too many, an address is invalid, or a known option has
            a missing, unexpected or non-integer value.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    nameservers: list[str] = []
    search: tuple[str, ...] = ()
    options: dict[str, int | bool] = {}
    unknown_options: list[str] = []
    unknown_directives: list[tuple[str, tuple[str, ...]]] = []

    for number, line in enumerate(text.split("\n"), start=1):
        if "\0" in line:
            raise ResolvConfError(number, "NUL character")
        fields = _fields(line)
        if not fields:
            continue
        keyword, arguments = fields[0], fields[1:]
        if keyword not in ("nameserver", "domain", "search", "options"):
            unknown_directives.append((keyword, tuple(arguments)))
            continue
        if not arguments:
            raise ResolvConfError(number, f"{keyword} requires an argument")

        if keyword == "nameserver":
            nameservers.append(_nameserver(arguments, number))
        elif keyword == "domain":
            if len(arguments) != 1:
                raise ResolvConfError(number, f"domain takes exactly one name, got {len(arguments)}")
            search = (arguments[0],)
        elif keyword == "search":
            search = tuple(arguments)
        else:
            for token in arguments:
                option = _option(token, number)
                if option is None:
                    unknown_options.append(token)
                else:
                    options[option[0]] = option[1]

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=search,
        options=tuple(sorted(options.items())),
        unknown_options=tuple(unknown_options),
        unknown_directives=tuple(unknown_directives),
    )


def parse_resolv_conf_file(path: str | os.PathLike = "/etc/resolv.conf") -> ResolvConf:
    """Read ``path`` as UTF-8 and parse it with :func:`parse_resolv_conf`.

    Args:
        path: File to read; defaults to ``/etc/resolv.conf``.

    Returns:
        The parsed configuration.

    Raises:
        OSError: The file cannot be read (for example ``FileNotFoundError``).
        ResolvConfError: The file is not valid UTF-8 or is malformed.
    """
    with open(os.fspath(path), "rb") as handle:
        data = handle.read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ResolvConfError(data.count(b"\n", 0, exc.start) + 1, "invalid UTF-8") from None
    return parse_resolv_conf(text)
