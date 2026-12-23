"""Parse RFC 5424 syslog messages into a structured, immutable record.

The grammar handled here is the RFC 5424 ``SYSLOG-MSG`` production::

    <PRI>VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID SP MSGID
        SP STRUCTURED-DATA [SP MSG]

``PRI`` is decoded into its facility and severity, ``TIMESTAMP`` into a
timezone-aware :class:`~datetime.datetime`, and the NILVALUE ``-`` into
``None``.  Structured data is validated for well-formed brackets and quoting
and returned verbatim.  A leading UTF-8 byte order mark on ``MSG`` is removed.

Any input that does not follow the grammar raises :class:`SyslogParseError`
with a message naming the offending part; non-string input raises
:class:`TypeError`.  Parsing is pure, so equal input always yields equal output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

NILVALUE = "-"
MAX_PRI = 191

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

# Maximum lengths of the header fields, from RFC 5424 section 6.
_MAX_FIELD_LENGTHS = {
    "hostname": 255,
    "app-name": 48,
    "procid": 128,
    "msgid": 32,
}
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_PRI_VERSION_RE = re.compile(r"\A<(?P<pri>\d{1,3})>(?P<version>\d{1,2}) ")
_TIMESTAMP_RE = re.compile(
    r"\A(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"T(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d{1,6}))?"
    r"(?P<offset>Z|[+-]\d{2}:\d{2})\Z"
)


class SyslogParseError(ValueError):
    """Raised when a message does not conform to RFC 5424."""


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 message.

    Header fields holding the NILVALUE ``-`` are ``None``.  ``message`` is the
    free-form ``MSG`` part, or an empty string when the message has none.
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
    message: str

    @property
    def pri(self) -> int:
        """The original PRI value, ``facility * 8 + severity``."""
        return self.facility * 8 + self.severity

    @property
    def facility_name(self) -> str:
        """The conventional keyword for :attr:`facility`, e.g. ``"local0"``."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """The conventional keyword for :attr:`severity`, e.g. ``"err"``."""
        return SEVERITY_NAMES[self.severity]


def decode_pri(pri: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``.

    Raises :class:`SyslogParseError` if ``pri`` is outside ``0..191``.
    """
    if isinstance(pri, bool) or not isinstance(pri, int):
        raise TypeError(f"PRI must be an int, got {type(pri).__name__}")
    if not 0 <= pri <= MAX_PRI:
        raise SyslogParseError(f"PRI {pri} is outside the range 0..{MAX_PRI}")
    return divmod(pri, 8)


def parse_timestamp(value: str) -> datetime | None:
    """Parse an RFC 5424 ``TIMESTAMP`` into a timezone-aware datetime.

    Returns ``None`` for the NILVALUE.  Leap seconds (``:60``) are rejected
    because :class:`~datetime.datetime` cannot represent them.
    """
    if value == NILVALUE:
        return None
    match = _TIMESTAMP_RE.match(value)
    if match is None:
        raise SyslogParseError(f"invalid timestamp {value!r}")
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
            tzinfo=_parse_offset(match["offset"]),
        )
    except ValueError as exc:
        raise SyslogParseError(f"invalid timestamp {value!r}: {exc}") from None


def parse_syslog(line: str) -> SyslogMessage:
    """Parse one RFC 5424 message.

    A single trailing ``"\\n"`` or ``"\\r\\n"`` is ignored so lines read from a
    file can be passed directly.
    """
    if not isinstance(line, str):
        raise TypeError(f"syslog message must be a str, got {type(line).__name__}")
    line = line.removesuffix("\n").removesuffix("\r")
    if not line:
        raise SyslogParseError("empty syslog message")

    match = _PRI_VERSION_RE.match(line)
    if match is None:
        raise SyslogParseError("message must start with '<PRI>VERSION '")
    pri_text, version_text = match["pri"], match["version"]
    if len(pri_text) > 1 and pri_text.startswith("0"):
        raise SyslogParseError(f"PRI {pri_text!r} has a leading zero")
    if version_text.startswith("0"):
        raise SyslogParseError(f"invalid version {version_text!r}")
    facility, severity = decode_pri(int(pri_text))

    fields = line[match.end() :].split(" ", 5)
    if len(fields) < 6:
        raise SyslogParseError("message header is missing fields")
    timestamp_text, hostname, app_name, procid, msgid, rest = fields

    structured_data, remainder = _split_structured_data(rest)
    if remainder and not remainder.startswith(" "):
        raise SyslogParseError("structured data must be followed by a space")

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=int(version_text),
        timestamp=parse_timestamp(timestamp_text),
        hostname=_header_field("hostname", hostname),
        app_name=_header_field("app-name", app_name),
        procid=_header_field("procid", procid),
        msgid=_header_field("msgid", msgid),
        structured_data=structured_data,
        message=remainder[1:].removeprefix(_BOM),
    )


def _parse_offset(offset: str) -> timezone:
    if offset == "Z":
        return timezone.utc
    # _TIMESTAMP_RE guarantees the shape "+HH:MM" / "-HH:MM".
    hours, minutes = int(offset[1:3]), int(offset[4:6])
    if hours > 23 or minutes > 59:
        raise SyslogParseError(f"invalid time offset {offset!r}")
    delta = timedelta(hours=hours, minutes=minutes)
    return timezone(-delta if offset.startswith("-") else delta)


def _header_field(name: str, value: str) -> str | None:
    if not value:
        raise SyslogParseError(f"{name} is empty")
    if not all("!" <= char <= "~" for char in value):
        raise SyslogParseError(f"{name} contains non-printable ASCII characters")
    if len(value) > _MAX_FIELD_LENGTHS[name]:
        raise SyslogParseError(
            f"{name} exceeds {_MAX_FIELD_LENGTHS[name]} characters"
        )
    return None if value == NILVALUE else value


def _split_structured_data(text: str) -> tuple[str | None, str]:
    """Split ``STRUCTURED-DATA [SP MSG]`` into the raw SD and the remainder."""
    if text.startswith(NILVALUE):
        return None, text[len(NILVALUE) :]
    if not text.startswith("["):
        raise SyslogParseError("structured data must be '-' or start with '['")
    end = 0
    while end < len(text) and text[end] == "[":
        end = _scan_sd_element(text, end)
    return text[:end], text[end:]


def _scan_sd_element(text: str, start: int) -> int:
    """Return the index just past the SD-ELEMENT beginning at ``start``."""
    if start + 1 >= len(text) or text[start + 1] in " ]=\"":
        raise SyslogParseError("structured data element is missing its SD-ID")
    in_quotes = False
    index = start + 1
    while index < len(text):
        char = text[index]
        if in_quotes:
            if char == "\\":
                index += 1
            elif char == '"':
                in_quotes = False
        elif char == '"':
            in_quotes = True
        elif char == "]":
            return index + 1
        index += 1
    raise SyslogParseError("unterminated structured data element")
