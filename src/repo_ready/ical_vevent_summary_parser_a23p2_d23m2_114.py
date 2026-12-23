"""Extract event summaries from the ``VEVENT`` blocks of iCalendar text.

:func:`parse_vevents` unfolds content lines (RFC 5545 section 3.1) and returns
the ``UID``, ``SUMMARY``, ``DTSTART`` and ``DTEND`` of every ``VEVENT`` in
document order.  Timestamps must use the UTC form ``YYYYMMDDTHHMMSSZ``;
floating times, ``TZID`` local times and date-only values are rejected rather
than guessed at.

``UID`` and ``DTSTART`` are required; ``SUMMARY`` and ``DTEND`` are optional.
Other properties, content outside ``VEVENT`` blocks and the properties of
components nested in an event (such as ``VALARM``) are ignored.  Error messages
give line numbers but never include document content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_EVENT = "VEVENT"
_PROPERTIES = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})

# Not str.splitlines(): it also splits on characters that are legal in values.
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_PARAM_VALUE = r'(?:"[^"]*"|[^";:,]*)'
_CONTENT_LINE_RE = re.compile(
    r"(?P<name>[A-Za-z0-9-]+)"
    rf"(?P<params>(?:;[A-Za-z0-9-]+={_PARAM_VALUE}(?:,{_PARAM_VALUE})*)*)"
    r":(?P<value>.*)"
)
_PARAM_RE = re.compile(
    rf";(?P<name>[A-Za-z0-9-]+)=(?P<value>{_PARAM_VALUE}(?:,{_PARAM_VALUE})*)"
)
_UTC_RE = re.compile(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z", re.ASCII)
_TEXT_ESCAPE_RE = re.compile(r"\\([\\;,nN])")


@dataclass(frozen=True)
class VEventSummary:
    """The extracted fields of one ``VEVENT``.

    ``dtstart`` and ``dtend`` are timezone-aware UTC datetimes.  ``summary``
    and ``dtend`` are ``None`` when the event does not declare them.
    """

    uid: str
    summary: str | None
    dtstart: datetime
    dtend: datetime | None


def unfold_lines(text: str) -> tuple[tuple[int, str], ...]:
    """Split iCalendar text into unfolded logical lines.

    A line starting with a space or tab continues the previous line; exactly
    that one leading character is removed.  CRLF, LF and CR line endings are
    accepted and a leading byte order mark is ignored.

    Returns ``(line_number, line)`` pairs, where ``line_number`` is the 1-based
    physical line on which the logical line starts.  Empty lines are kept.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if the first line is a continuation line.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    logical: list[tuple[int, list[str]]] = []
    physical = _LINE_BREAK_RE.split(text.removeprefix(_BOM))
    for number, line in enumerate(physical, start=1):
        if line.startswith((" ", "\t")):
            if not logical:
                raise ValueError("line 1: continuation line has no preceding line")
            logical[-1][1].append(line[1:])
        else:
            logical.append((number, [line]))
    return tuple((number, "".join(parts)) for number, parts in logical)


def _unescape_text(value: str) -> str:
    """Decode the RFC 5545 ``TEXT`` escapes; other backslashes are kept."""
    return _TEXT_ESCAPE_RE.sub(
        lambda match: "\n" if match.group(1) in "nN" else match.group(1), value
    )


def _parse_utc(name: str, params: str, value: str, number: int) -> datetime:
    """Parse a ``DTSTART``/``DTEND`` value that must be a UTC date-time."""
    for param in _PARAM_RE.finditer(params):
        key = param.group("name").upper()
        if key == "TZID" or (
            key == "VALUE" and param.group("value").upper() != "DATE-TIME"
        ):
            raise ValueError(f"line {number}: {name} must be a UTC date-time")
    match = _UTC_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"line {number}: {name} must be a UTC date-time")
    year, month, day, hour, minute, second = map(int, match.groups())
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        raise ValueError(f"line {number}: {name} is out of range") from None


def _build_event(
    properties: dict[str, tuple[int, str, str]], begin: int
) -> VEventSummary:
    """Validate the collected properties of the event starting at ``begin``."""
    for required in ("UID", "DTSTART"):
        if required not in properties:
            raise ValueError(f"line {begin}: VEVENT is missing {required}")

    uid_number, _, raw_uid = properties["UID"]
    if not raw_uid:
        raise ValueError(f"line {uid_number}: UID must not be empty")

    times: dict[str, datetime] = {}
    for name in ("DTSTART", "DTEND"):
        if name in properties:
            number, params, value = properties[name]
            times[name] = _parse_utc(name, params, value, number)

    summary = properties.get("SUMMARY")
    return VEventSummary(
        uid=_unescape_text(raw_uid),
        summary=None if summary is None else _unescape_text(summary[2]),
        dtstart=times["DTSTART"],
        dtend=times.get("DTEND"),
    )


def parse_vevents(text: str) -> tuple[VEventSummary, ...]:
    """Parse every ``VEVENT`` block in ``text``, in document order.

    Property and component names are case-insensitive.  Text without any
    ``VEVENT`` (including empty text) yields an empty tuple.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if a line inside an event is not a valid content line; if
            ``BEGIN``/``END`` lines are unbalanced or events are nested; if an
            event repeats an extracted property, lacks ``UID`` or ``DTSTART``,
            or has an empty ``UID``; or if ``DTSTART``/``DTEND`` is not a valid
            UTC date-time.
    """
    events: list[VEventSummary] = []
    begin: int | None = None  # line of the open BEGIN:VEVENT
    nested: list[str] = []
    properties: dict[str, tuple[int, str, str]] = {}

    for number, line in unfold_lines(text):
        if not line:
            continue
        match = _CONTENT_LINE_RE.fullmatch(line)
        if match is None:
            if begin is not None:
                raise ValueError(f"line {number}: malformed content line")
            continue

        name = match.group("name").upper()
        value = match.group("value")
        component = value.upper()

        if begin is None:
            if name == "BEGIN" and component == _EVENT:
                begin = number
                properties = {}
            elif name == "END" and component == _EVENT:
                raise ValueError(f"line {number}: END:VEVENT without BEGIN:VEVENT")
        elif name == "BEGIN":
            if component == _EVENT:
                raise ValueError(f"line {number}: VEVENT blocks must not be nested")
            nested.append(component)
        elif name == "END":
            if nested and nested[-1] == component:
                nested.pop()
            elif not nested and component == _EVENT:
                events.append(_build_event(properties, begin))
                begin = None
            else:
                raise ValueError(f"line {number}: mismatched END line")
        elif not nested and name in _PROPERTIES:
            if name in properties:
                raise ValueError(f"line {number}: duplicate {name} property")
            properties[name] = (number, match.group("params"), value)

    if begin is not None:
        raise ValueError(f"line {begin}: VEVENT is not terminated")
    return tuple(events)
