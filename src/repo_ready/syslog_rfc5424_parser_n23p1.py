"""Parse RFC 5424 syslog messages into a typed, deterministic record.

The parser follows the RFC 5424 ABNF::

    SYSLOG-MSG = HEADER SP STRUCTURED-DATA [SP MSG]
    HEADER     = PRI VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID
                 SP MSGID

The PRI value is split into facility (``PRI // 8``) and severity
(``PRI % 8``).  Header fields holding the NILVALUE ``-`` are reported as
``None``.  The timestamp is returned as a timezone-aware
:class:`datetime.datetime`.  Structured data is validated and kept verbatim;
a leading UTF-8 byte order mark on the message is removed.

Any input that does not conform raises :class:`SyslogParseError`, a
:class:`ValueError` subclass; non-``str`` input raises :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

NILVALUE = "-"
MAX_PRIVAL = 191

FACILITY_NAMES: tuple[str, ...] = (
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
SEVERITY_NAMES: tuple[str, ...] = (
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
_PRI_VERSION_RE = re.compile(r"<(?P<pri>[0-9]{1,3})>(?P<version>[1-9][0-9]{0,2})")
_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?P<offset>Z|[+-][0-9]{2}:[0-9]{2})"
)
_SD_NAME_RE = re.compile(r"[!#-<>-\\^-~]{1,32}")  # PRINTUSASCII minus = ] " SP

# (field name, maximum length) for the space-separated header fields.
_HEADER_FIELDS: tuple[tuple[str, int], ...] = (
    ("hostname", 255),
    ("app_name", 48),
    ("procid", 128),
    ("msgid", 32),
)


class SyslogParseError(ValueError):
    """Raised when a message does not conform to RFC 5424."""


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 message; NILVALUE fields are ``None``."""

    facility: int
    severity: int
    version: int
    timestamp: datetime | None
    hostname: str | None
    app_name: str | None
    procid: str | None
    msgid: str | None
    structured_data: str | None
    message: str | None

    @property
    def facility_name(self) -> str:
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        return SEVERITY_NAMES[self.severity]


def parse_pri(pri: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``."""
    if isinstance(pri, bool) or not isinstance(pri, int):
        raise TypeError("PRI must be an int")
    if not 0 <= pri <= MAX_PRIVAL:
        raise SyslogParseError(f"PRI must be between 0 and {MAX_PRIVAL}, got {pri}")
    return divmod(pri, 8)


def parse_timestamp(value: str) -> datetime | None:
    """Parse an RFC 5424 TIMESTAMP; the NILVALUE yields ``None``."""
    if value == NILVALUE:
        return None
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise SyslogParseError(f"invalid timestamp: {value!r}")
    parts = match.groupdict()
    offset = parts["offset"]
    if offset == "Z":
        tz = timezone.utc
    else:
        offset_hours, offset_minutes = int(offset[1:3]), int(offset[4:6])
        if offset_hours > 23 or offset_minutes > 59:
            raise SyslogParseError(f"invalid timestamp offset: {value!r}")
        delta = timedelta(hours=offset_hours, minutes=offset_minutes)
        tz = timezone(-delta if offset[0] == "-" else delta)
    fraction = parts["fraction"] or ""
    try:
        return datetime(
            int(parts["year"]),
            int(parts["month"]),
            int(parts["day"]),
            int(parts["hour"]),
            int(parts["minute"]),
            int(parts["second"]),
            int(fraction.ljust(6, "0")) if fraction else 0,
            tzinfo=tz,
        )
    except ValueError as exc:
        raise SyslogParseError(f"invalid timestamp: {value!r}") from exc


def parse_syslog_message(line: str) -> SyslogMessage:
    """Parse one RFC 5424 syslog message.

    A single trailing ``\\n`` (or ``\\r\\n``) is ignored so lines read from a
    file can be passed directly.
    """
    if not isinstance(line, str):
        raise TypeError("syslog message must be a str")
    if line.endswith("\r\n"):
        line = line[:-2]
    elif line.endswith("\n"):
        line = line[:-1]

    match = _PRI_VERSION_RE.match(line)
    if match is None:
        raise SyslogParseError("message must start with <PRI>VERSION")
    facility, severity = parse_pri(int(match["pri"]))
    version = int(match["version"])
    pos = match.end()

    timestamp_token, pos = _next_token(line, pos, "timestamp")
    timestamp = parse_timestamp(timestamp_token)

    fields: dict[str, str | None] = {}
    for name, max_length in _HEADER_FIELDS:
        token, pos = _next_token(line, pos, name)
        if len(token) > max_length:
            raise SyslogParseError(f"{name} exceeds {max_length} characters")
        if not token.isascii() or not token.isprintable():
            raise SyslogParseError(f"{name} must be printable US-ASCII")
        fields[name] = None if token == NILVALUE else token

    if not line.startswith(" ", pos):
        raise SyslogParseError("missing structured data")
    sd_start = pos + 1
    pos = _skip_structured_data(line, sd_start)
    structured_data = line[sd_start:pos]

    message: str | None = None
    if pos < len(line):
        if line[pos] != " ":
            raise SyslogParseError("structured data must be followed by a space")
        message = line[pos + 1 :]
        if message.startswith(_BOM):
            message = message[len(_BOM) :]

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=version,
        timestamp=timestamp,
        hostname=fields["hostname"],
        app_name=fields["app_name"],
        procid=fields["procid"],
        msgid=fields["msgid"],
        structured_data=None if structured_data == NILVALUE else structured_data,
        message=message,
    )


def _next_token(line: str, pos: int, name: str) -> tuple[str, int]:
    """Read ``SP token`` starting at ``pos``; return the token and end index."""
    if not line.startswith(" ", pos):
        raise SyslogParseError(f"missing {name}")
    start = pos + 1
    end = line.find(" ", start)
    if end == -1:
        end = len(line)
    if end == start:
        raise SyslogParseError(f"empty {name}")
    return line[start:end], end


def _skip_structured_data(line: str, pos: int) -> int:
    """Validate STRUCTURED-DATA at ``pos`` and return the index after it."""
    if line.startswith(NILVALUE, pos):
        return pos + 1
    if not line.startswith("[", pos):
        raise SyslogParseError("structured data must be '-' or start with '['")
    while line.startswith("[", pos):
        pos = _skip_sd_element(line, pos + 1)
    return pos


def _skip_sd_element(line: str, pos: int) -> int:
    """Validate ``SD-ID *(SP SD-PARAM) "]"`` and return the index after it."""
    match = _SD_NAME_RE.match(line, pos)
    if match is None:
        raise SyslogParseError("invalid SD-ID")
    pos = match.end()
    while line.startswith(" ", pos):
        match = _SD_NAME_RE.match(line, pos + 1)
        if match is None:
            raise SyslogParseError("invalid SD-PARAM name")
        pos = match.end()
        if not line.startswith('="', pos):
            raise SyslogParseError('SD-PARAM name must be followed by ="')
        pos = _skip_param_value(line, pos + 2)
    if not line.startswith("]", pos):
        raise SyslogParseError("unterminated SD-ELEMENT")
    return pos + 1


def _skip_param_value(line: str, pos: int) -> int:
    """Skip a PARAM-VALUE body up to and including its closing quote."""
    while pos < len(line):
        char = line[pos]
        if char == "\\":
            pos += 2
        elif char == '"':
            return pos + 1
        elif char == "]":
            raise SyslogParseError("unescaped ']' in PARAM-VALUE")
        else:
            pos += 1
    raise SyslogParseError("unterminated PARAM-VALUE")
