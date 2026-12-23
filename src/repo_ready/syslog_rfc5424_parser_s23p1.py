"""Strict, deterministic parser for RFC 5424 syslog messages.

``parse_syslog`` accepts a single message in the RFC 5424 wire format::

    <PRI>VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID SP MSGID
    SP STRUCTURED-DATA [SP MSG]

and returns a frozen :class:`SyslogMessage`.  ``PRI`` is split into its
facility (``PRI // 8``) and severity (``PRI % 8``); the timestamp becomes a
timezone-aware :class:`~datetime.datetime`; NILVALUE (``-``) header fields
become ``None``; structured data is decoded into :class:`SDElement` values with
``\\"``, ``\\\\`` and ``\\]`` escapes resolved; a leading UTF-8 BOM is removed
from the message.  Nothing is stripped or normalised otherwise, so the same
input always yields the same output.

Any deviation from the grammar raises :class:`SyslogParseError` (a
:class:`ValueError`) describing the first problem found; non-``str`` input
raises :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

NILVALUE = "-"
MAX_PRI = 191
MAX_HOSTNAME_LEN = 255
MAX_APP_NAME_LEN = 48
MAX_PROCID_LEN = 128
MAX_MSGID_LEN = 32
MAX_SD_NAME_LEN = 32

FACILITY_NAMES: tuple[str, ...] = (
    "kern", "user", "mail", "daemon", "auth", "syslog", "lpr", "news",
    "uucp", "cron", "authpriv", "ftp", "ntp", "audit", "alert", "clock",
    "local0", "local1", "local2", "local3", "local4", "local5", "local6", "local7",
)  # fmt: skip
SEVERITY_NAMES: tuple[str, ...] = (
    "emerg", "alert", "crit", "err", "warning", "notice", "info", "debug",
)  # fmt: skip

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_PRI_VERSION_RE = re.compile(r"<(0|[1-9][0-9]{0,2})>([1-9][0-9]{0,2})(?= |$)")
_TIMESTAMP_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?"
    r"(?:Z|[+-][0-9]{2}:[0-9]{2})"
)


class SyslogParseError(ValueError):
    """Raised when a message does not follow the RFC 5424 grammar."""


@dataclass(frozen=True)
class SDElement:
    """One ``[SD-ID PARAM="value" ...]`` structured-data element."""

    sd_id: str
    params: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 message; NILVALUE header fields are ``None``."""

    facility: int
    severity: int
    version: int
    timestamp: datetime | None
    hostname: str | None
    app_name: str | None
    procid: str | None
    msgid: str | None
    structured_data: tuple[SDElement, ...]
    message: str | None

    @property
    def priority(self) -> int:
        """Return the original PRI value (``facility * 8 + severity``)."""
        return self.facility * 8 + self.severity

    @property
    def facility_name(self) -> str:
        """Return the conventional keyword for :attr:`facility`."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """Return the conventional keyword for :attr:`severity`."""
        return SEVERITY_NAMES[self.severity]


def decode_pri(pri: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``.

    Raises :class:`SyslogParseError` when ``pri`` is outside ``0..191``.
    """
    if isinstance(pri, bool) or not isinstance(pri, int):
        raise TypeError(f"PRI must be an int, got {type(pri).__name__}")
    if not 0 <= pri <= MAX_PRI:
        raise SyslogParseError(f"PRI {pri} is outside 0..{MAX_PRI}")
    return divmod(pri, 8)


def parse_syslog(line: str) -> SyslogMessage:
    """Parse one RFC 5424 message; see the module docstring for details."""
    if not isinstance(line, str):
        raise TypeError(f"syslog message must be a str, got {type(line).__name__}")
    if not line:
        raise SyslogParseError("empty syslog message")

    head = _PRI_VERSION_RE.match(line)
    if head is None:
        raise SyslogParseError("message must start with '<PRI>VERSION' followed by a space")
    facility, severity = decode_pri(int(head.group(1)))
    version = int(head.group(2))

    pos = head.end()
    fields: list[str] = []
    for _ in range(5):
        if line[pos : pos + 1] != " ":
            raise SyslogParseError("header is truncated: expected SP-separated fields")
        end = line.find(" ", pos + 1)
        end = len(line) if end == -1 else end
        fields.append(line[pos + 1 : end])
        pos = end
    raw_timestamp, raw_hostname, raw_app_name, raw_procid, raw_msgid = fields
    timestamp = _parse_timestamp(raw_timestamp)
    hostname = _header_field("HOSTNAME", raw_hostname, MAX_HOSTNAME_LEN)
    app_name = _header_field("APP-NAME", raw_app_name, MAX_APP_NAME_LEN)
    procid = _header_field("PROCID", raw_procid, MAX_PROCID_LEN)
    msgid = _header_field("MSGID", raw_msgid, MAX_MSGID_LEN)

    if line[pos : pos + 1] != " ":
        raise SyslogParseError("header is truncated: missing STRUCTURED-DATA")
    structured_data, pos = _parse_structured_data(line, pos + 1)

    message: str | None = None
    if pos < len(line):
        if line[pos] != " ":
            raise SyslogParseError("STRUCTURED-DATA must be followed by a space or end of message")
        message = line[pos + 1 :].removeprefix(_BOM)

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=version,
        timestamp=timestamp,
        hostname=hostname,
        app_name=app_name,
        procid=procid,
        msgid=msgid,
        structured_data=structured_data,
        message=message,
    )


def _is_printusascii(text: str) -> bool:
    return all("!" <= ch <= "~" for ch in text)


def _header_field(name: str, value: str, max_len: int) -> str | None:
    if not value:
        raise SyslogParseError(f"{name} is empty; use '-' for a missing value")
    if len(value) > max_len:
        raise SyslogParseError(f"{name} is longer than {max_len} characters")
    if not _is_printusascii(value):
        raise SyslogParseError(f"{name} contains non-printable or non-ASCII characters")
    return None if value == NILVALUE else value


def _parse_timestamp(value: str) -> datetime | None:
    if value == NILVALUE:
        return None
    if not _TIMESTAMP_RE.fullmatch(value):
        raise SyslogParseError(f"invalid TIMESTAMP {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise SyslogParseError(f"invalid TIMESTAMP {value!r}: {exc}") from None


def _parse_sd_name(line: str, pos: int, what: str, stop: str) -> tuple[str, int]:
    end = pos
    while end < len(line) and line[end] not in stop:
        end += 1
    name = line[pos:end]
    if not name:
        raise SyslogParseError(f"empty {what} in STRUCTURED-DATA")
    if len(name) > MAX_SD_NAME_LEN:
        raise SyslogParseError(f"{what} {name!r} is longer than {MAX_SD_NAME_LEN} characters")
    if not _is_printusascii(name) or any(ch in '=]"' for ch in name):
        raise SyslogParseError(f"{what} {name!r} contains invalid characters")
    return name, end


def _parse_param_value(line: str, pos: int) -> tuple[str, int]:
    chars: list[str] = []
    while pos < len(line):
        ch = line[pos]
        if ch == "\\" and line[pos + 1 : pos + 2] in ('"', "\\", "]"):
            chars.append(line[pos + 1])
            pos += 2
        elif ch == '"':
            return "".join(chars), pos + 1
        else:
            chars.append(ch)
            pos += 1
    raise SyslogParseError("unterminated PARAM-VALUE in STRUCTURED-DATA")


def _parse_structured_data(line: str, pos: int) -> tuple[tuple[SDElement, ...], int]:
    if line[pos : pos + 1] == NILVALUE:
        return (), pos + 1
    if line[pos : pos + 1] != "[":
        raise SyslogParseError("STRUCTURED-DATA must be '-' or start with '['")

    elements: list[SDElement] = []
    seen_ids: set[str] = set()
    while line[pos : pos + 1] == "[":
        sd_id, pos = _parse_sd_name(line, pos + 1, "SD-ID", " ]")
        if sd_id in seen_ids:
            raise SyslogParseError(f"duplicate SD-ID {sd_id!r}")
        seen_ids.add(sd_id)
        params: list[tuple[str, str]] = []
        while line[pos : pos + 1] == " ":
            param_name, pos = _parse_sd_name(line, pos + 1, "PARAM-NAME", " =]")
            if line[pos : pos + 2] != '="':
                raise SyslogParseError(f"PARAM-NAME {param_name!r} must be followed by '=\"'")
            value, pos = _parse_param_value(line, pos + 2)
            params.append((param_name, value))
        if line[pos : pos + 1] != "]":
            raise SyslogParseError(f"SD-ELEMENT {sd_id!r} is not closed with ']'")
        pos += 1
        elements.append(SDElement(sd_id, tuple(params)))
    return tuple(elements), pos
