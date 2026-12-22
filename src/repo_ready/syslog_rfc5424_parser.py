"""Parse RFC 5424 syslog messages into a structured, immutable record.

The parser follows the ABNF of RFC 5424 section 6::

    SYSLOG-MSG = HEADER SP STRUCTURED-DATA [SP MSG]
    HEADER     = PRI VERSION SP TIMESTAMP SP HOSTNAME SP APP-NAME SP PROCID
                 SP MSGID

The PRI value is split into its facility (``PRI // 8``) and severity
(``PRI % 8``).  Header fields holding the NILVALUE ``-`` are returned as
``None``.  Structured data is validated and kept verbatim so that the start of
the free-form message can be located reliably; a leading UTF-8 byte order mark
on the message is removed.

Parsing is strict: any deviation from the grammar raises
:class:`SyslogParseError` with a message naming the offending field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

NILVALUE = "-"
SUPPORTED_VERSION = 1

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

_MAX_PRI = len(FACILITY_NAMES) * len(SEVERITY_NAMES) - 1
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

_PRI_RE = re.compile(r"<(?P<pri>0|[1-9][0-9]{0,2})>")
_VERSION_RE = re.compile(r"[1-9][0-9]{0,2}")
_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?P<offset>Z|[+-][0-9]{2}:[0-9]{2})"
)
_PRINTUSASCII_RE = re.compile(r"[\x21-\x7e]+")
# SD-NAME: printable US-ASCII except '=', SP, ']' and '"'.
_SD_NAME_RE = re.compile(r'[!#-<>-\\^-~]+')
_MAX_SD_NAME = 32

# Maximum lengths of the header fields (RFC 5424 section 6.2).
_FIELD_LIMITS: tuple[tuple[str, int], ...] = (
    ("hostname", 255),
    ("app_name", 48),
    ("procid", 128),
    ("msgid", 32),
)


class SyslogParseError(ValueError):
    """Raised when a message does not conform to RFC 5424."""


@dataclass(frozen=True)
class SyslogMessage:
    """A parsed RFC 5424 syslog message.

    Fields that carried the NILVALUE ``-`` are ``None``.  ``structured_data``
    is the raw, validated STRUCTURED-DATA text.  ``message`` is ``None`` when
    the message has no MSG part.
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
        """The original PRI value."""
        return self.facility * len(SEVERITY_NAMES) + self.severity

    @property
    def facility_name(self) -> str:
        """The conventional keyword for the facility, e.g. ``"local4"``."""
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        """The conventional keyword for the severity, e.g. ``"notice"``."""
        return SEVERITY_NAMES[self.severity]


def split_priority(pri: int) -> tuple[int, int]:
    """Split a PRI value into ``(facility, severity)``.

    Raises :class:`SyslogParseError` when ``pri`` is outside ``0..191``.
    """
    if isinstance(pri, bool) or not isinstance(pri, int):
        raise SyslogParseError(f"PRI must be an integer, got {type(pri).__name__}")
    if not 0 <= pri <= _MAX_PRI:
        raise SyslogParseError(f"PRI {pri} is outside the range 0..{_MAX_PRI}")
    return divmod(pri, len(SEVERITY_NAMES))


def parse_timestamp(value: str) -> datetime | None:
    """Parse an RFC 5424 TIMESTAMP into a timezone-aware datetime.

    Returns ``None`` for the NILVALUE.  Raises :class:`SyslogParseError` for
    malformed or out-of-range timestamps.
    """
    if value == NILVALUE:
        return None
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise SyslogParseError(f"invalid TIMESTAMP {value!r}")
    offset = match["offset"]
    if offset == "Z":
        tzinfo = timezone.utc
    else:
        hours, minutes = int(offset[1:3]), int(offset[4:6])
        if hours > 23 or minutes > 59:
            raise SyslogParseError(f"invalid TIMESTAMP offset {offset!r}")
        delta = timedelta(hours=hours, minutes=minutes)
        tzinfo = timezone(-delta if offset[0] == "-" else delta)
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
            tzinfo=tzinfo,
        )
    except ValueError as exc:
        raise SyslogParseError(f"invalid TIMESTAMP {value!r}: {exc}") from None


def parse_syslog_message(line: str) -> SyslogMessage:
    """Parse one RFC 5424 syslog message.

    A single trailing line terminator (``\\n`` or ``\\r\\n``) is ignored.
    Raises :class:`SyslogParseError` (a :class:`ValueError`) when ``line`` is
    not a string or does not follow the RFC 5424 grammar.
    """
    if not isinstance(line, str):
        raise SyslogParseError(
            f"syslog message must be a str, got {type(line).__name__}"
        )
    if line.endswith("\r\n"):
        line = line[:-2]
    elif line.endswith("\n"):
        line = line[:-1]
    if not line:
        raise SyslogParseError("syslog message is empty")

    pri_match = _PRI_RE.match(line)
    if pri_match is None:
        raise SyslogParseError("missing or malformed PRI")
    facility, severity = split_priority(int(pri_match["pri"]))
    pos = pri_match.end()

    version_text, pos = _next_token(line, pos, "VERSION")
    if _VERSION_RE.fullmatch(version_text) is None:
        raise SyslogParseError(f"invalid VERSION {version_text!r}")
    version = int(version_text)
    if version != SUPPORTED_VERSION:
        raise SyslogParseError(f"unsupported VERSION {version}")

    timestamp_text, pos = _next_token(line, pos, "TIMESTAMP")
    timestamp = parse_timestamp(timestamp_text)

    header: dict[str, str | None] = {}
    for field, limit in _FIELD_LIMITS:
        label = field.upper().replace("_", "-")
        text, pos = _next_token(line, pos, label)
        header[field] = _header_value(text, label, limit)

    structured_data, pos = _parse_structured_data(line, pos)

    message: str | None = None
    if pos < len(line):
        if line[pos] != " ":
            raise SyslogParseError("expected SP between STRUCTURED-DATA and MSG")
        message = line[pos + 1 :].removeprefix(_BOM)

    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=version,
        timestamp=timestamp,
        hostname=header["hostname"],
        app_name=header["app_name"],
        procid=header["procid"],
        msgid=header["msgid"],
        structured_data=structured_data,
        message=message,
    )


def _next_token(line: str, pos: int, label: str) -> tuple[str, int]:
    """Return the token starting at ``pos`` and the index after its trailing SP.

    Every header token is followed by exactly one SP.
    """
    end = line.find(" ", pos)
    if end == -1:
        raise SyslogParseError(f"message ends before {label}")
    token = line[pos:end]
    if not token:
        raise SyslogParseError(f"{label} is empty")
    return token, end + 1


def _header_value(text: str, label: str, limit: int) -> str | None:
    if text == NILVALUE:
        return None
    if _PRINTUSASCII_RE.fullmatch(text) is None:
        raise SyslogParseError(f"{label} contains non-printable ASCII characters")
    if len(text) > limit:
        raise SyslogParseError(f"{label} exceeds {limit} characters")
    return text


def _parse_structured_data(line: str, pos: int) -> tuple[str | None, int]:
    """Validate STRUCTURED-DATA at ``pos``; return its raw text and end index."""
    if line.startswith(NILVALUE, pos):
        end = pos + len(NILVALUE)
        if end < len(line) and line[end] != " ":
            raise SyslogParseError("malformed STRUCTURED-DATA")
        return None, end
    if not line.startswith("[", pos):
        raise SyslogParseError("missing STRUCTURED-DATA")
    start = pos
    while pos < len(line) and line[pos] == "[":
        pos = _parse_sd_element(line, pos + 1)
    return line[start:pos], pos


def _parse_sd_element(line: str, pos: int) -> int:
    """Validate one SD-ELEMENT whose ``[`` precedes ``pos``; return index after ``]``."""
    pos = _parse_sd_name(line, pos, "SD-ID")
    while True:
        if pos >= len(line):
            raise SyslogParseError("unterminated SD-ELEMENT")
        if line[pos] == "]":
            return pos + 1
        if line[pos] != " ":
            raise SyslogParseError("expected SP or ']' in SD-ELEMENT")
        pos = _parse_sd_name(line, pos + 1, "PARAM-NAME")
        if not line.startswith('="', pos):
            raise SyslogParseError('expected \'="\' after PARAM-NAME')
        pos = _parse_param_value(line, pos + 2)


def _parse_sd_name(line: str, pos: int, label: str) -> int:
    match = _SD_NAME_RE.match(line, pos)
    if match is None:
        raise SyslogParseError(f"invalid {label} in STRUCTURED-DATA")
    if len(match[0]) > _MAX_SD_NAME:
        raise SyslogParseError(f"{label} exceeds {_MAX_SD_NAME} characters")
    return match.end()


def _parse_param_value(line: str, pos: int) -> int:
    """Skip a PARAM-VALUE whose opening quote precedes ``pos``."""
    while pos < len(line):
        char = line[pos]
        if char == "\\":
            pos += 2
            continue
        if char == '"':
            return pos + 1
        if char == "]":
            raise SyslogParseError("unescaped ']' in PARAM-VALUE")
        pos += 1
    raise SyslogParseError("unterminated PARAM-VALUE")
