"""Parse RFC 5424 syslog messages into a structured, immutable record.

A message has the shape::

    <PRI>VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID SP MSGID SP
    STRUCTURED-DATA [SP MSG]

:func:`parse_syslog_message` validates every header field against the RFC
grammar and returns a :class:`SyslogMessage`.  Header fields holding the
NILVALUE ``-`` are returned as ``None``.  Structured data is validated and kept
verbatim; the free-form message is returned unchanged except for a leading
UTF-8 byte order mark, which RFC 5424 uses only as an encoding marker.

Invalid input raises :class:`ValueError` (or :class:`TypeError` for non-string
input) with a message naming the offending field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

NILVALUE = "-"
MAX_PRIORITY = 191

FACILITY_NAMES = (
    "kern",
    "user",
    "mail",
    "daemon",
    "auth",
    "syslog",
    "lpr",
    "news",
    "uucp",
    "cron",
    "authpriv",
    "ftp",
    "ntp",
    "audit",
    "alert",
    "clock",
    "local0",
    "local1",
    "local2",
    "local3",
    "local4",
    "local5",
    "local6",
    "local7",
)
SEVERITY_NAMES = (
    "emerg",
    "alert",
    "crit",
    "err",
    "warning",
    "notice",
    "info",
    "debug",
)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_HOSTNAME_MAX = 255
_APP_NAME_MAX = 48
_PROCID_MAX = 128
_MSGID_MAX = 32

_PRI_VERSION_RE = re.compile(r"<(?P<pri>[0-9]{1,3})>(?P<version>[1-9][0-9]{0,2}) ")
_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?P<offset>Z|[+-][0-9]{2}:[0-9]{2})"
)
# SD-NAME: 1-32 printable US-ASCII characters except '=', SP, ']' and '"'.
_SD_NAME = r'[!#-<>-\\^-~]{1,32}'
# PARAM-VALUE: any characters, with '"' and '\' escaped by a backslash.
_SD_PARAM_VALUE = r'(?:[^"\\]|\\.)*'
_SD_ELEMENT = rf'\[{_SD_NAME}(?: {_SD_NAME}="{_SD_PARAM_VALUE}")*\]'
_STRUCTURED_DATA_RE = re.compile(rf"-|(?:{_SD_ELEMENT})+", re.DOTALL)


@dataclass(frozen=True)
class SyslogMessage:
    """One parsed RFC 5424 syslog message.

    ``priority`` is the raw PRI value; ``facility`` and ``severity`` are
    derived from it.  ``timestamp`` is timezone-aware.  Header fields that held
    the NILVALUE are ``None``.  ``message`` is ``""`` when the MSG part is
    absent.
    """

    priority: int
    facility: int
    severity: int
    version: int
    timestamp: datetime | None
    hostname: str | None
    app_name: str | None
    procid: str | None
    msgid: str | None
    structured_data: str | None
    message: str

    @property
    def facility_name(self) -> str:
        """Conventional keyword for the facility, such as ``"auth"``."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """Conventional keyword for the severity, such as ``"err"``."""
        return SEVERITY_NAMES[self.severity]


def decode_priority(priority: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``.

    Raises:
        TypeError: if ``priority`` is not an ``int``.
        ValueError: if ``priority`` is outside ``0..191``.
    """
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise TypeError("priority must be an int")
    if not 0 <= priority <= MAX_PRIORITY:
        raise ValueError(f"PRI must be between 0 and {MAX_PRIORITY}, got {priority}")
    return divmod(priority, 8)


def parse_timestamp(value: str) -> datetime | None:
    """Parse an RFC 5424 TIMESTAMP into an aware :class:`datetime`.

    The NILVALUE ``-`` yields ``None``.  Fractions of a second may have up to
    six digits and the ``T``/``Z`` separators must be upper case.  Leap
    seconds (``:60``) are not representable and are rejected.

    Raises:
        TypeError: if ``value`` is not a string.
        ValueError: if ``value`` is not a valid timestamp.
    """
    if not isinstance(value, str):
        raise TypeError("timestamp must be a str")
    if value == NILVALUE:
        return None
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid TIMESTAMP: {value!r}")

    offset = match.group("offset")
    if offset == "Z":
        tz = timezone.utc
    else:
        offset_hours, offset_minutes = int(offset[1:3]), int(offset[4:6])
        if offset_hours > 23 or offset_minutes > 59:
            raise ValueError(f"invalid TIMESTAMP offset: {value!r}")
        delta = timedelta(hours=offset_hours, minutes=offset_minutes)
        tz = timezone(-delta if offset[0] == "-" else delta)

    fraction = match.group("fraction") or ""
    try:
        return datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            int(fraction.ljust(6, "0")),
            tzinfo=tz,
        )
    except ValueError:
        raise ValueError(f"invalid TIMESTAMP: {value!r}") from None


def _header_field(value: str, name: str, max_length: int) -> str | None:
    """Validate a printable US-ASCII header field, mapping ``-`` to ``None``."""
    if value == NILVALUE:
        return None
    if not 1 <= len(value) <= max_length:
        raise ValueError(f"{name} must be 1 to {max_length} characters long")
    if not all("!" <= char <= "~" for char in value):
        raise ValueError(f"{name} must contain only printable US-ASCII characters")
    return value


def parse_syslog_message(text: str) -> SyslogMessage:
    """Parse one RFC 5424 syslog message.

    The whole string is treated as a single message; transport framing such
    as a trailing newline is not removed and becomes part of ``message``.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if any part of the message violates RFC 5424.
    """
    if not isinstance(text, str):
        raise TypeError("syslog message must be a str")
    if not text:
        raise ValueError("syslog message is empty")

    head = _PRI_VERSION_RE.match(text)
    if head is None:
        raise ValueError("syslog message must start with '<PRI>VERSION '")
    facility, severity = decode_priority(int(head.group("pri")))

    parts = text[head.end() :].split(" ", 5)
    if len(parts) < 6:
        raise ValueError("syslog header is truncated")
    timestamp, hostname, app_name, procid, msgid, remainder = parts

    sd_match = _STRUCTURED_DATA_RE.match(remainder)
    if sd_match is None:
        raise ValueError("malformed STRUCTURED-DATA")
    structured_data = sd_match.group()
    tail = remainder[sd_match.end() :]
    if tail and not tail.startswith(" "):
        raise ValueError("STRUCTURED-DATA must be followed by a space or end")

    return SyslogMessage(
        priority=int(head.group("pri")),
        facility=facility,
        severity=severity,
        version=int(head.group("version")),
        timestamp=parse_timestamp(timestamp),
        hostname=_header_field(hostname, "HOSTNAME", _HOSTNAME_MAX),
        app_name=_header_field(app_name, "APP-NAME", _APP_NAME_MAX),
        procid=_header_field(procid, "PROCID", _PROCID_MAX),
        msgid=_header_field(msgid, "MSGID", _MSGID_MAX),
        structured_data=None if structured_data == NILVALUE else structured_data,
        message=tail[1:].removeprefix(_BOM),
    )
