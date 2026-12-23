"""Parse RFC 5424 syslog messages into a typed, deterministic structure.

:func:`parse_rfc5424` splits a single syslog message into its PRI (facility
and severity), VERSION, TIMESTAMP, HOSTNAME, APP-NAME, PROCID, MSGID,
STRUCTURED-DATA and MSG parts.  NILVALUE fields (``-``) are returned as
``None``.  Any text that does not follow the grammar raises
:class:`SyslogParseError`; a non-``str`` argument raises :class:`TypeError`.

Structured data is scanned, not interpreted: the raw ``[...]`` text is
returned unchanged so that the message body can be located reliably.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

NILVALUE = "-"
PRIVAL_MAX = 191

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# PRI = "<" PRIVAL ">" with PRIVAL = 1*3DIGIT, followed by VERSION and a SP.
_PRI_VERSION_RE = re.compile(r"<([0-9]{1,3})>([1-9][0-9]{0,2}) ")
# RFC 3339 timestamp; the specification requires an uppercase "T" and "Z".
_TIMESTAMP_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})"
)
_PRINTABLE_RE = re.compile(r"[!-~]+")
_SD_NAME_CHARS = frozenset(chr(c) for c in range(33, 127)) - {"=", "]", '"'}

_FIELD_LIMITS: dict[str, int] = {
    "HOSTNAME": 255,
    "APP-NAME": 48,
    "PROCID": 128,
    "MSGID": 32,
}
_SD_NAME_MAX = 32


class SyslogParseError(ValueError):
    """Raised when a string is not a valid RFC 5424 syslog message."""


@dataclass(frozen=True)
class Rfc5424Message:
    """The parsed parts of an RFC 5424 syslog message.

    ``facility`` is 0-23 and ``severity`` is 0-7, derived from PRIVAL as
    ``PRIVAL // 8`` and ``PRIVAL % 8``.  ``timestamp`` is timezone-aware, or
    ``None`` for NILVALUE.  ``structured_data`` is the raw SD text, or
    ``None`` for NILVALUE.  ``message`` is ``None`` when the message has no
    MSG part, and has any leading UTF-8 byte order mark removed.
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


def _nil_or(value: str, name: str) -> str | None:
    """Return ``value`` as a field, ``None`` for NILVALUE, or raise."""
    if value == NILVALUE:
        return None
    limit = _FIELD_LIMITS[name]
    if len(value) > limit or not _PRINTABLE_RE.fullmatch(value):
        raise SyslogParseError(f"invalid {name} field: {value!r}")
    return value


def _next_field(text: str, pos: int, name: str) -> tuple[str, int]:
    """Return the SP-terminated field starting at ``pos`` and the next position."""
    end = text.find(" ", pos)
    if end == -1:
        raise SyslogParseError(f"missing {name} field or structured data")
    return text[pos:end], end + 1


def _parse_timestamp(value: str) -> datetime | None:
    if value == NILVALUE:
        return None
    if not _TIMESTAMP_RE.fullmatch(value):
        raise SyslogParseError(f"invalid TIMESTAMP field: {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise SyslogParseError(f"invalid TIMESTAMP field: {value!r}") from exc


def _scan_name(text: str, pos: int, what: str) -> int:
    """Advance over an SD-NAME starting at ``pos`` and return the end index."""
    start = pos
    while pos < len(text) and text[pos] in _SD_NAME_CHARS:
        pos += 1
    length = pos - start
    if length == 0 or length > _SD_NAME_MAX:
        raise SyslogParseError(f"invalid structured data {what} name")
    return pos


def _scan_structured_data(text: str, pos: int) -> int:
    """Return the index just past the SD-ELEMENTs that start at ``pos``."""
    while pos < len(text) and text[pos] == "[":
        pos = _scan_name(text, pos + 1, "element")
        while True:
            if pos >= len(text):
                raise SyslogParseError("unterminated structured data element")
            if text[pos] == "]":
                pos += 1
                break
            if text[pos] != " ":
                raise SyslogParseError("invalid structured data element")
            pos = _scan_name(text, pos + 1, "parameter")
            if text[pos : pos + 2] != '="':
                raise SyslogParseError("invalid structured data parameter")
            pos += 2
            pos = _scan_param_value(text, pos)
    return pos


def _scan_param_value(text: str, pos: int) -> int:
    """Advance over a quoted PARAM-VALUE whose opening quote was consumed."""
    while True:
        if pos >= len(text):
            raise SyslogParseError("unterminated structured data parameter value")
        ch = text[pos]
        if ch == "\\" and pos + 1 < len(text) and text[pos + 1] in '"\\]':
            pos += 2
        elif ch == '"':
            return pos + 1
        else:
            pos += 1


def parse_rfc5424(text: str) -> Rfc5424Message:
    """Parse one RFC 5424 syslog message.

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`SyslogParseError` if it does not match the RFC 5424 grammar.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")

    match = _PRI_VERSION_RE.match(text)
    if match is None:
        raise SyslogParseError("invalid PRI or VERSION header")
    prival = int(match.group(1))
    if prival > PRIVAL_MAX:
        raise SyslogParseError(f"PRIVAL out of range: {prival}")
    facility, severity = divmod(prival, 8)
    version = int(match.group(2))
    pos = match.end()

    raw_timestamp, pos = _next_field(text, pos, "TIMESTAMP")
    timestamp = _parse_timestamp(raw_timestamp)

    raw_hostname, pos = _next_field(text, pos, "HOSTNAME")
    hostname = _nil_or(raw_hostname, "HOSTNAME")

    raw_app_name, pos = _next_field(text, pos, "APP-NAME")
    app_name = _nil_or(raw_app_name, "APP-NAME")

    raw_procid, pos = _next_field(text, pos, "PROCID")
    procid = _nil_or(raw_procid, "PROCID")

    raw_msgid, pos = _next_field(text, pos, "MSGID")
    msgid = _nil_or(raw_msgid, "MSGID")

    structured_data: str | None
    if pos < len(text) and text[pos] == NILVALUE:
        structured_data = None
        pos += 1
    elif pos < len(text) and text[pos] == "[":
        end = _scan_structured_data(text, pos)
        structured_data = text[pos:end]
        pos = end
    else:
        raise SyslogParseError("missing structured data")

    message: str | None
    if pos == len(text):
        message = None
    elif text[pos] == " ":
        message = text[pos + 1 :]
        if message.startswith(_BOM):
            message = message[len(_BOM) :]
    else:
        raise SyslogParseError("unexpected character after structured data")

    return Rfc5424Message(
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
