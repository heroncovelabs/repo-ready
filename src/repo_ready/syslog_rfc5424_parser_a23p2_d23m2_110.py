"""Parse RFC 5424 syslog messages into a typed, immutable record.

The grammar implemented is the one from RFC 5424 section 6::

    SYSLOG-MSG = HEADER SP STRUCTURED-DATA [SP MSG]
    HEADER     = PRI VERSION SP TIMESTAMP SP HOSTNAME
                 SP APP-NAME SP PROCID SP MSGID

The NILVALUE ``-`` maps to ``None`` for the timestamp, hostname, app-name,
procid, msgid and structured data.  Structured data is validated so the start
of the free-form message can be located unambiguously, and is returned as its
raw text.  A leading UTF-8 byte order mark on the message is removed; the rest
of the message is returned verbatim (including any trailing newline).

Every violation of the grammar raises :class:`SyslogParseError`, a
:class:`ValueError` subclass whose message names the offending field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

NILVALUE = "-"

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

_MAX_PRIVAL = len(FACILITY_NAMES) * len(SEVERITY_NAMES) - 1  # 191
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

_PRI_VERSION_RE = re.compile(
    r"<(?P<pri>0|[1-9][0-9]{0,2})>(?P<version>[1-9][0-9]{0,2})"
)
_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?:(?P<utc>Z)|(?P<sign>[+-])(?P<off_hour>[0-9]{2}):(?P<off_minute>[0-9]{2}))"
)
# SD-NAME: 1-32 PRINTUSASCII characters except '=', SP, ']' and '"'.
_SD_NAME = r"[\x21\x23-\x3c\x3e-\x5c\x5e-\x7e]{1,32}"
# PARAM-VALUE: any characters, with '"', '\' and ']' escaped by a backslash.
_SD_ELEMENT_RE = re.compile(
    rf'\[{_SD_NAME}(?: {_SD_NAME}="(?:[^"\\]|\\.)*")*\]', re.DOTALL
)

# Header fields after PRI/VERSION, with their RFC 5424 maximum lengths.
_HEADER_FIELDS: tuple[tuple[str, int], ...] = (
    ("hostname", 255),
    ("app-name", 48),
    ("procid", 128),
    ("msgid", 32),
)


class SyslogParseError(ValueError):
    """Raised when a message does not follow the RFC 5424 grammar."""


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 syslog message.

    ``timestamp`` is timezone-aware.  ``structured_data`` holds the raw
    structured-data text, and ``message`` is ``None`` when the message part
    is absent (as opposed to present but empty).
    """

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
    def priority(self) -> int:
        """The PRIVAL the message was sent with."""
        return self.facility * len(SEVERITY_NAMES) + self.severity

    @property
    def facility_name(self) -> str:
        """The conventional keyword for :attr:`facility`, e.g. ``local0``."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """The conventional keyword for :attr:`severity`, e.g. ``err``."""
        return SEVERITY_NAMES[self.severity]


def parse_priority(prival: int) -> tuple[int, int]:
    """Split a PRIVAL into ``(facility, severity)``.

    Raises :class:`SyslogParseError` when ``prival`` is outside ``0..191``
    and :class:`TypeError` when it is not an ``int``.
    """
    if isinstance(prival, bool) or not isinstance(prival, int):
        raise TypeError(f"priority must be an int, got {type(prival).__name__}")
    if not 0 <= prival <= _MAX_PRIVAL:
        raise SyslogParseError(f"priority {prival} is outside 0..{_MAX_PRIVAL}")
    return divmod(prival, len(SEVERITY_NAMES))


def parse_timestamp(text: str) -> datetime | None:
    """Parse an RFC 5424 TIMESTAMP into an aware :class:`datetime`.

    Returns ``None`` for the NILVALUE.  Leap seconds, lowercase ``t``/``z``,
    missing offsets and out-of-range components are rejected.
    """
    if text == NILVALUE:
        return None
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise SyslogParseError(f"invalid timestamp {text!r}")
    if match["utc"]:
        tz = timezone.utc
    else:
        off_hour, off_minute = int(match["off_hour"]), int(match["off_minute"])
        if off_hour > 23 or off_minute > 59:
            raise SyslogParseError(f"invalid timestamp offset in {text!r}")
        offset = timedelta(hours=off_hour, minutes=off_minute)
        tz = timezone(-offset if match["sign"] == "-" else offset)
    fraction = match["fraction"] or ""
    try:
        return datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            int(fraction.ljust(6, "0")),
            tzinfo=tz,
        )
    except ValueError as exc:
        raise SyslogParseError(f"invalid timestamp {text!r}: {exc}") from None


def _parse_header_field(name: str, value: str, max_length: int) -> str | None:
    """Validate a PRINTUSASCII header field, mapping NILVALUE to ``None``."""
    if not value:
        raise SyslogParseError(f"empty {name}")
    if len(value) > max_length:
        raise SyslogParseError(f"{name} exceeds {max_length} characters")
    if any(not "\x21" <= char <= "\x7e" for char in value):
        raise SyslogParseError(
            f"{name} contains non-printable or non-ASCII characters"
        )
    return None if value == NILVALUE else value


def _structured_data_end(text: str) -> int:
    """Return the index just past the STRUCTURED-DATA at the start of ``text``."""
    if text.startswith(NILVALUE):
        return len(NILVALUE)
    position = 0
    while match := _SD_ELEMENT_RE.match(text, position):
        position = match.end()
    if position == 0:
        raise SyslogParseError("invalid structured data")
    return position


def parse_syslog_message(line: str) -> SyslogMessage:
    """Parse one RFC 5424 syslog message.

    Raises :class:`TypeError` when ``line`` is not a ``str`` and
    :class:`SyslogParseError` when it does not follow the grammar.
    """
    if not isinstance(line, str):
        raise TypeError(f"syslog message must be a str, got {type(line).__name__}")
    parts = line.split(" ", 6)
    if len(parts) < 7:
        raise SyslogParseError("message is missing header fields or structured data")
    pri_version, raw_timestamp, *raw_fields, rest = parts

    match = _PRI_VERSION_RE.fullmatch(pri_version)
    if match is None:
        raise SyslogParseError(f"invalid PRI or VERSION {pri_version!r}")
    facility, severity = parse_priority(int(match["pri"]))
    timestamp = parse_timestamp(raw_timestamp)
    hostname, app_name, procid, msgid = (
        _parse_header_field(name, value, max_length)
        for (name, max_length), value in zip(_HEADER_FIELDS, raw_fields)
    )

    sd_end = _structured_data_end(rest)
    structured_data = rest[:sd_end]
    if sd_end == len(rest):
        message = None
    elif rest[sd_end] == " ":
        message = rest[sd_end + 1 :].removeprefix(_BOM)
    else:
        raise SyslogParseError("structured data must be followed by a space")

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=int(match["version"]),
        timestamp=timestamp,
        hostname=hostname,
        app_name=app_name,
        procid=procid,
        msgid=msgid,
        structured_data=None if structured_data == NILVALUE else structured_data,
        message=message,
    )
