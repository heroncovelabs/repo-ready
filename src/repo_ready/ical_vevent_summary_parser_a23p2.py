"""Extract UID, SUMMARY, DTSTART and DTEND from iCalendar ``VEVENT`` blocks.

The parser follows the RFC 5545 content-line rules that matter for this
summary:

* Lines are unfolded first: a physical line starting with a space or a
  horizontal tab continues the previous line, with that single leading
  whitespace character removed.  ``CRLF`` and bare ``LF`` endings are accepted.
* Property names and component names are case-insensitive.
* ``SUMMARY`` text escapes (``\\\\``, ``\\;``, ``\\,``, ``\\n``/``\\N``) are decoded.
* Properties of components nested in a ``VEVENT`` (such as ``VALARM``) are
  ignored.

Only UTC date-times (``YYYYMMDDTHHMMSSZ``) are accepted for ``DTSTART`` and
``DTEND``; floating times, ``TZID`` references and ``VALUE=DATE`` values are
rejected because converting them to UTC would depend on the host's time zone
data.  Every malformed input raises :class:`ICalParseError` carrying the
physical line number where the offending content line starts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

_EVENT_FIELDS = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_UTC_DATETIME_RE = re.compile(r"^\d{8}T\d{6}Z$")
_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_TEXT_ESCAPES = {"\\": "\\", ";": ";", ",": ",", "n": "\n", "N": "\n"}


class ICalParseError(ValueError):
    """Raised when iCalendar input is malformed or unsupported."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        super().__init__(f"line {line}: {message}" if line is not None else message)


@dataclass(frozen=True)
class ContentLine:
    """One unfolded content line and the physical line number it starts on."""

    line_number: int
    name: str
    params: tuple[tuple[str, str], ...]
    value: str


@dataclass(frozen=True)
class VEvent:
    """Summary of one ``VEVENT`` with timestamps as aware UTC datetimes."""

    uid: str
    summary: str
    dtstart: datetime
    dtend: datetime | None


def unfold_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, content)`` pairs after RFC 5545 unfolding.

    Line numbers are 1-based and refer to the first physical line of each
    logical line.  Blank lines are dropped.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    logical: list[tuple[int, str]] = []
    for number, physical in enumerate(_LINE_BREAK_RE.split(text), start=1):
        if physical[:1] in (" ", "\t"):
            if not logical:
                raise ICalParseError("continuation line without a preceding line", number)
            start, content = logical[-1]
            logical[-1] = (start, content + physical[1:])
        elif physical:
            logical.append((number, physical))
    return logical


def parse_content_line(line: str, line_number: int = 1) -> ContentLine:
    """Split ``NAME;PARAM=VALUE:value`` into its parts.

    Colons and semicolons inside double-quoted parameter values are honoured.
    Names are upper-cased; parameter values keep their case without quotes.
    """
    in_quotes = False
    separator = -1
    for index, char in enumerate(line):
        if char == '"':
            in_quotes = not in_quotes
        elif char == ":" and not in_quotes:
            separator = index
            break
    if separator < 0:
        raise ICalParseError("content line has no ':' separator", line_number)

    head, value = line[:separator], line[separator + 1 :]
    name, *raw_params = _split_unquoted(head, ";")
    if not _NAME_RE.match(name):
        raise ICalParseError(f"invalid property name {name!r}", line_number)

    params: list[tuple[str, str]] = []
    for raw in raw_params:
        key, eq, param_value = raw.partition("=")
        if not eq or not _NAME_RE.match(key):
            raise ICalParseError(f"invalid parameter {raw!r}", line_number)
        if len(param_value) >= 2 and param_value[0] == param_value[-1] == '"':
            param_value = param_value[1:-1]
        params.append((key.upper(), param_value))
    return ContentLine(line_number, name.upper(), tuple(params), value)


def unescape_text(value: str, line_number: int = 1) -> str:
    """Decode RFC 5545 TEXT escapes, rejecting unknown or dangling escapes."""
    out: list[str] = []
    chars = iter(value)
    for char in chars:
        if char != "\\":
            out.append(char)
            continue
        escaped = next(chars, None)
        if escaped is None or escaped not in _TEXT_ESCAPES:
            raise ICalParseError(f"invalid text escape in {value!r}", line_number)
        out.append(_TEXT_ESCAPES[escaped])
    return "".join(out)


def parse_utc_datetime(value: str, line_number: int = 1) -> datetime:
    """Parse ``YYYYMMDDTHHMMSSZ`` into an aware UTC :class:`datetime`."""
    if not _UTC_DATETIME_RE.match(value):
        raise ICalParseError(
            f"expected UTC date-time YYYYMMDDTHHMMSSZ, got {value!r}", line_number
        )
    try:
        parsed = datetime.strptime(value, "%Y%m%dT%H%M%SZ")
    except ValueError as exc:
        raise ICalParseError(f"invalid date-time {value!r}", line_number) from exc
    return parsed.replace(tzinfo=timezone.utc)


def parse_vevents(text: str) -> list[VEvent]:
    """Parse every ``VEVENT`` in ``text`` and return them in document order.

    ``UID`` and ``DTSTART`` are required; ``SUMMARY`` defaults to ``""`` and
    ``DTEND`` to ``None``.  Each property may appear at most once per event and
    ``DTEND`` must not precede ``DTSTART``.
    """
    events: list[VEvent] = []
    stack: list[str] = []
    current: dict[str, ContentLine] = {}
    event_start = 0

    for line_number, raw in unfold_lines(text):
        line = parse_content_line(raw, line_number)
        if line.name in ("BEGIN", "END"):
            component = line.value.strip().upper()
            if not _NAME_RE.match(component):
                raise ICalParseError(f"invalid component name {line.value!r}", line_number)
            if line.name == "BEGIN":
                if component == "VEVENT" and "VEVENT" in stack:
                    raise ICalParseError("nested VEVENT is not allowed", line_number)
                if component == "VEVENT":
                    current, event_start = {}, line_number
                stack.append(component)
                continue
            if not stack or stack[-1] != component:
                expected = stack[-1] if stack else "nothing"
                raise ICalParseError(
                    f"END:{component} does not match open {expected}", line_number
                )
            stack.pop()
            if component == "VEVENT":
                events.append(_build_event(current, event_start))
            continue

        if stack and stack[-1] == "VEVENT" and line.name in _EVENT_FIELDS:
            if line.name in current:
                raise ICalParseError(f"duplicate {line.name} in VEVENT", line_number)
            current[line.name] = line

    if stack:
        raise ICalParseError(f"unterminated component {stack[-1]}")
    return events


def _build_event(fields: dict[str, ContentLine], event_start: int) -> VEvent:
    for required in ("UID", "DTSTART"):
        if required not in fields:
            raise ICalParseError(f"VEVENT is missing {required}", event_start)

    uid_line = fields["UID"]
    uid = uid_line.value.strip()
    if not uid:
        raise ICalParseError("UID must not be empty", uid_line.line_number)

    summary_line = fields.get("SUMMARY")
    summary = (
        unescape_text(summary_line.value, summary_line.line_number)
        if summary_line
        else ""
    )

    dtstart = _event_datetime(fields["DTSTART"])
    dtend: datetime | None = None
    dtend_line = fields.get("DTEND")
    if dtend_line is not None:
        dtend = _event_datetime(dtend_line)
        if dtend < dtstart:
            raise ICalParseError("DTEND precedes DTSTART", dtend_line.line_number)
    return VEvent(uid=uid, summary=summary, dtstart=dtstart, dtend=dtend)


def _event_datetime(line: ContentLine) -> datetime:
    for key, value in line.params:
        if key == "TZID":
            raise ICalParseError(
                f"{line.name} with TZID is not supported; use UTC", line.line_number
            )
        if key == "VALUE" and value.upper() != "DATE-TIME":
            raise ICalParseError(
                f"{line.name} VALUE={value} is not supported", line.line_number
            )
    return parse_utc_datetime(line.value.strip(), line.line_number)


def _split_unquoted(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    in_quotes = False
    start = 0
    for index, char in enumerate(text):
        if char == '"':
            in_quotes = not in_quotes
        elif char == separator and not in_quotes:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts
