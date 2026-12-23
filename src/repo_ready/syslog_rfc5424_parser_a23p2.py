"""Parse RFC 5424 syslog messages into a structured, immutable record.

:func:`parse_syslog_message` validates the header strictly against the
RFC 5424 ABNF (PRI, VERSION, TIMESTAMP, HOSTNAME, APP-NAME, PROCID, MSGID),
parses STRUCTURED-DATA so the free-form MSG can be located reliably, and
returns a :class:`SyslogMessage`.  Header fields carrying the NILVALUE ``-``
are reported as ``None``.  Any deviation from the grammar raises
:class:`SyslogParseError` with a message naming the offending field.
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

_MAX_PRIVAL = len(FACILITY_NAMES) * len(SEVERITY_NAMES) - 1
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_PARAM_ESCAPABLE = frozenset('"\\]')
_SD_NAME_FORBIDDEN = frozenset('= ]"')

_PRI_RE = re.compile(r"<(?P<prival>\d{1,3})>", re.ASCII)
_VERSION_RE = re.compile(r"[1-9]\d{0,2}", re.ASCII)
_PRINTUSASCII_RE = re.compile(r"[!-~]+")
_TIMESTAMP_RE = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"T(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d{1,6}))?"
    r"(?P<offset>Z|[+-]\d{2}:\d{2})",
    re.ASCII,
)

# Maximum field lengths from the RFC 5424 ABNF.
_MAX_HOSTNAME = 255
_MAX_APP_NAME = 48
_MAX_PROCID = 128
_MAX_MSGID = 32
_MAX_SD_NAME = 32


class SyslogParseError(ValueError):
    """Raised when input is not a valid RFC 5424 syslog message."""


@dataclass(frozen=True)
class StructuredDataElement:
    """One ``[SD-ID param="value" ...]`` element, params in message order."""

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
    structured_data: tuple[StructuredDataElement, ...]
    message: str

    @property
    def facility_name(self) -> str:
        return FACILITY_NAMES[self.facility]

    @property
    def severity_name(self) -> str:
        return SEVERITY_NAMES[self.severity]


def parse_syslog_message(line: str) -> SyslogMessage:
    """Parse a single RFC 5424 syslog message.

    A trailing ``\\n`` or ``\\r\\n`` (as left by line-oriented transports) is
    ignored, and a leading UTF-8 BOM on MSG is stripped.  MSG is ``""`` when
    the message has none.
    """
    if not isinstance(line, str):
        raise TypeError(f"syslog message must be str, not {type(line).__name__}")
    text = line.removesuffix("\n").removesuffix("\r")

    pri_match = _PRI_RE.match(text)
    if pri_match is None:
        raise SyslogParseError("missing or malformed PRI")
    prival = int(pri_match["prival"])
    if prival > _MAX_PRIVAL:
        raise SyslogParseError(f"PRI value {prival} exceeds {_MAX_PRIVAL}")
    facility, severity = divmod(prival, len(SEVERITY_NAMES))

    parts = text[pri_match.end() :].split(" ", 6)
    if len(parts) < 7:
        raise SyslogParseError("truncated header")
    raw_version, raw_timestamp, raw_hostname, raw_app_name, raw_procid, raw_msgid, rest = (
        parts
    )

    if _VERSION_RE.fullmatch(raw_version) is None:
        raise SyslogParseError(f"invalid VERSION {raw_version!r}")

    # Validate in field order so errors name the first offending field.
    timestamp = _parse_timestamp(raw_timestamp)
    hostname = _header_field("HOSTNAME", raw_hostname, _MAX_HOSTNAME)
    app_name = _header_field("APP-NAME", raw_app_name, _MAX_APP_NAME)
    procid = _header_field("PROCID", raw_procid, _MAX_PROCID)
    msgid = _header_field("MSGID", raw_msgid, _MAX_MSGID)
    structured_data, message = _parse_structured_data_and_message(rest)
    return SyslogMessage(
        facility=facility,
        severity=severity,
        version=int(raw_version),
        timestamp=timestamp,
        hostname=hostname,
        app_name=app_name,
        procid=procid,
        msgid=msgid,
        structured_data=structured_data,
        message=message,
    )


def _header_field(name: str, value: str, max_length: int) -> str | None:
    if value == NILVALUE:
        return None
    if _PRINTUSASCII_RE.fullmatch(value) is None:
        raise SyslogParseError(f"{name} must be non-empty printable US-ASCII")
    if len(value) > max_length:
        raise SyslogParseError(f"{name} longer than {max_length} characters")
    return value


def _parse_timestamp(value: str) -> datetime | None:
    if value == NILVALUE:
        return None
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise SyslogParseError(f"malformed TIMESTAMP {value!r}")

    offset = match["offset"]
    if offset == "Z":
        tz = timezone.utc
    else:
        offset_hours, offset_minutes = int(offset[1:3]), int(offset[4:6])
        if offset_hours > 23 or offset_minutes > 59:
            raise SyslogParseError(f"invalid TIMESTAMP offset {offset!r}")
        delta = timedelta(hours=offset_hours, minutes=offset_minutes)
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
        raise SyslogParseError(f"invalid TIMESTAMP {value!r}: {exc}") from None


def _parse_structured_data_and_message(
    text: str,
) -> tuple[tuple[StructuredDataElement, ...], str]:
    elements: list[StructuredDataElement] = []
    if text.startswith(NILVALUE):
        pos = len(NILVALUE)
    elif text.startswith("["):
        pos = 0
        seen_ids: set[str] = set()
        while pos < len(text) and text[pos] == "[":
            element, pos = _parse_sd_element(text, pos)
            if element.sd_id in seen_ids:
                raise SyslogParseError(f"duplicate SD-ID {element.sd_id!r}")
            seen_ids.add(element.sd_id)
            elements.append(element)
    else:
        raise SyslogParseError("missing STRUCTURED-DATA")

    if pos == len(text):
        message = ""
    elif text[pos] == " ":
        message = text[pos + 1 :].removeprefix(_BOM)
    else:
        raise SyslogParseError("expected space after STRUCTURED-DATA")
    return tuple(elements), message


def _parse_sd_element(text: str, pos: int) -> tuple[StructuredDataElement, int]:
    sd_id, pos = _read_sd_name(text, pos + 1, "SD-ID")
    params: list[tuple[str, str]] = []
    while True:
        if pos >= len(text):
            raise SyslogParseError(f"unterminated SD-ELEMENT {sd_id!r}")
        if text[pos] == "]":
            return StructuredDataElement(sd_id, tuple(params)), pos + 1
        if text[pos] != " ":
            raise SyslogParseError(f"malformed SD-ELEMENT {sd_id!r}")
        name, pos = _read_sd_name(text, pos + 1, "PARAM-NAME")
        if not text.startswith('="', pos):
            raise SyslogParseError(f"PARAM-NAME {name!r} must be followed by '=\"'")
        value, pos = _read_param_value(text, pos + 2)
        params.append((name, value))


def _read_sd_name(text: str, pos: int, label: str) -> tuple[str, int]:
    end = pos
    while end < len(text) and "!" <= text[end] <= "~":
        if text[end] in _SD_NAME_FORBIDDEN:
            break
        end += 1
    name = text[pos:end]
    if not name:
        raise SyslogParseError(f"empty or invalid {label}")
    if len(name) > _MAX_SD_NAME:
        raise SyslogParseError(f"{label} longer than {_MAX_SD_NAME} characters")
    return name, end


def _read_param_value(text: str, pos: int) -> tuple[str, int]:
    chars: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == '"':
            return "".join(chars), pos + 1
        if char == "\\" and pos + 1 < len(text) and text[pos + 1] in _PARAM_ESCAPABLE:
            chars.append(text[pos + 1])
            pos += 2
            continue
        # RFC 5424 6.3.3: a backslash before any other character is literal.
        chars.append(char)
        pos += 1
    raise SyslogParseError("unterminated PARAM-VALUE")
