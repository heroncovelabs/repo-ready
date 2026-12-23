"""Parse RFC 5424 syslog messages into a typed, immutable record.

The grammar implemented is the one from RFC 5424 section 6::

    SYSLOG-MSG = HEADER SP STRUCTURED-DATA [SP MSG]
    HEADER     = PRI VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID
                 SP MSGID

Header fields holding the NILVALUE ``-`` are returned as ``None``.  The
structured data is validated and kept verbatim; the free-form message has a
leading UTF-8 byte order mark removed and is otherwise returned unchanged.
Any deviation from the grammar raises :class:`SyslogParseError`.

Leap seconds (``:60``) are rejected because :class:`datetime.datetime`
cannot represent them.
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
    "security",
    "console",
    "solaris-cron",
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
_HEADER_RE = re.compile(
    r"<(?P<prival>0|[1-9][0-9]{0,2})>(?P<version>[1-9][0-9]{0,2}) "
)
_TIMESTAMP_RE = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"T(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d{1,6}))?"
    r"(?P<offset>Z|[+-]\d{2}:\d{2})\Z"
)
_SD_NAME_EXCLUDED = frozenset('= ]"')

# Maximum lengths of the printable-ASCII header fields (RFC 5424 section 6).
_FIELD_LIMITS: tuple[tuple[str, int], ...] = (
    ("hostname", 255),
    ("app-name", 48),
    ("procid", 128),
    ("msgid", 32),
)


class SyslogParseError(ValueError):
    """Raised when a message does not conform to RFC 5424."""


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 syslog message.

    Fields carrying the NILVALUE are ``None``.  ``structured_data`` is the
    raw, validated structured-data text and ``message`` is ``None`` when the
    message part is absent.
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
        """The PRI value, ``facility * 8 + severity``."""
        return self.facility * 8 + self.severity

    @property
    def facility_name(self) -> str:
        """The conventional keyword of the facility, e.g. ``"local4"``."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """The conventional keyword of the severity, e.g. ``"err"``."""
        return SEVERITY_NAMES[self.severity]


def decode_priority(prival: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``."""
    if isinstance(prival, bool) or not isinstance(prival, int):
        raise TypeError("prival must be an int")
    if not 0 <= prival <= MAX_PRIVAL:
        raise SyslogParseError(f"PRI value {prival} is outside 0..{MAX_PRIVAL}")
    return divmod(prival, 8)


def parse_timestamp(text: str) -> datetime | None:
    """Parse an RFC 5424 TIMESTAMP into an aware datetime (``-`` is ``None``)."""
    if text == NILVALUE:
        return None
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise SyslogParseError(f"malformed timestamp {text!r}")
    offset = match["offset"]
    if offset == "Z":
        tz = timezone.utc
    else:
        hours, minutes = int(offset[1:3]), int(offset[4:6])
        if hours > 23 or minutes > 59:
            raise SyslogParseError(f"invalid time offset in {text!r}")
        delta = timedelta(hours=hours, minutes=minutes)
        tz = timezone(-delta if offset[0] == "-" else delta)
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


def parse_syslog_message(line: str) -> SyslogMessage:
    """Parse one RFC 5424 syslog message.

    Raises :class:`TypeError` for non-string input and
    :class:`SyslogParseError` for any grammar violation.
    """
    if not isinstance(line, str):
        raise TypeError("syslog message must be a str")
    header = _HEADER_RE.match(line)
    if header is None:
        raise SyslogParseError("message must start with '<PRI>VERSION '")
    facility, severity = decode_priority(int(header["prival"]))
    rest = line[header.end():]

    timestamp_text, rest = _take_field(rest, "timestamp")
    timestamp = parse_timestamp(timestamp_text)

    fields: list[str | None] = []
    for name, limit in _FIELD_LIMITS:
        value, rest = _take_field(rest, name)
        if len(value) > limit:
            raise SyslogParseError(f"{name} exceeds {limit} characters")
        if not all("!" <= char <= "~" for char in value):
            raise SyslogParseError(f"{name} must be printable US-ASCII")
        fields.append(None if value == NILVALUE else value)
    hostname, app_name, procid, msgid = fields

    sd_end = _structured_data_end(rest)
    structured_data = None if rest[:sd_end] == NILVALUE else rest[:sd_end]
    rest = rest[sd_end:]
    if not rest:
        message = None
    elif rest[0] == " ":
        message = rest[1:].removeprefix(_BOM)
    else:
        raise SyslogParseError("structured data must be followed by a space")

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=int(header["version"]),
        timestamp=timestamp,
        hostname=hostname,
        app_name=app_name,
        procid=procid,
        msgid=msgid,
        structured_data=structured_data,
        message=message,
    )


def _take_field(text: str, name: str) -> tuple[str, str]:
    """Split ``text`` at the first space into a non-empty field and the rest."""
    value, separator, rest = text.partition(" ")
    if not value:
        raise SyslogParseError(f"{name} is empty")
    if not separator:
        raise SyslogParseError(f"message ends after {name}")
    return value, rest


def _structured_data_end(text: str) -> int:
    """Return the index just past the STRUCTURED-DATA at the start of ``text``."""
    if text.startswith(NILVALUE) and (len(text) == 1 or text[1] == " "):
        return 1
    if not text.startswith("["):
        raise SyslogParseError("structured data must be '-' or start with '['")
    pos = 0
    while pos < len(text) and text[pos] == "[":
        pos = _sd_name_end(text, pos + 1, "SD-ID")
        while text[pos : pos + 1] == " ":
            pos = _sd_name_end(text, pos + 1, "PARAM-NAME")
            if text[pos : pos + 2] != '="':
                raise SyslogParseError('SD-PARAM must be name="value"')
            pos = _sd_value_end(text, pos + 2)
        if text[pos : pos + 1] != "]":
            raise SyslogParseError("unterminated SD-ELEMENT")
        pos += 1
    return pos


def _sd_name_end(text: str, start: int, name: str) -> int:
    """Return the index just past an SD-NAME beginning at ``start``."""
    pos = start
    while pos < len(text) and _is_sd_name_char(text[pos]):
        pos += 1
    if not 1 <= pos - start <= 32:
        raise SyslogParseError(f"{name} must be 1 to 32 printable characters")
    return pos


def _is_sd_name_char(char: str) -> bool:
    """Return whether ``char`` may appear in an SD-NAME."""
    return "!" <= char <= "~" and char not in _SD_NAME_EXCLUDED


def _sd_value_end(text: str, start: int) -> int:
    """Return the index just past the closing quote of a PARAM-VALUE."""
    pos = start
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
        elif char == '"':
            return pos + 1
        elif char == "]":
            raise SyslogParseError("unescaped ']' in PARAM-VALUE")
        else:
            pos += 1
    raise SyslogParseError("unterminated PARAM-VALUE")
