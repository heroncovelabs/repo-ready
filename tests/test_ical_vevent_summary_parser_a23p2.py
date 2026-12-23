import dataclasses
import unittest
from datetime import datetime, timezone

from repo_ready.ical_vevent_summary_parser_a23p2 import (
    ContentLine,
    ICalParseError,
    VEvent,
    parse_content_line,
    parse_utc_datetime,
    parse_vevents,
    unescape_text,
    unfold_lines,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def calendar(*lines: str) -> str:
    return "\r\n".join(("BEGIN:VCALENDAR", "VERSION:2.0", *lines, "END:VCALENDAR")) + "\r\n"


class TestUnfoldLines(unittest.TestCase):
    def test_space_and_tab_continuations_are_joined(self) -> None:
        text = "SUMMARY:Quarterly\r\n  planning\r\n\tsession\r\nUID:1\r\n"
        self.assertEqual(
            unfold_lines(text),
            [(1, "SUMMARY:Quarterly planningsession"), (4, "UID:1")],
        )

    def test_mixed_line_endings_and_blank_lines(self) -> None:
        self.assertEqual(
            unfold_lines("A:1\nB:2\r\rC:3\r\n"),
            [(1, "A:1"), (2, "B:2"), (4, "C:3")],
        )

    def test_unicode_line_separator_is_not_a_line_break(self) -> None:
        line = "SUMMARY:a\N{LINE SEPARATOR}b"
        self.assertEqual(unfold_lines(line), [(1, line)])

    def test_empty_input(self) -> None:
        self.assertEqual(unfold_lines(""), [])

    def test_leading_continuation_is_rejected(self) -> None:
        with self.assertRaises(ICalParseError) as ctx:
            unfold_lines(" orphan\r\nUID:1")
        self.assertEqual(ctx.exception.line, 1)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            unfold_lines(b"BEGIN:VEVENT")  # type: ignore[arg-type]


class TestParseContentLine(unittest.TestCase):
    def test_simple_property(self) -> None:
        self.assertEqual(
            parse_content_line("summary:Hello: world", 7),
            ContentLine(7, "SUMMARY", (), "Hello: world"),
        )

    def test_parameters_with_quoted_separators(self) -> None:
        line = parse_content_line('ATTENDEE;CN="Doe; Jane";DIR="ldap://x:389":mailto:j@x')
        self.assertEqual(line.name, "ATTENDEE")
        self.assertEqual(line.params, (("CN", "Doe; Jane"), ("DIR", "ldap://x:389")))
        self.assertEqual(line.value, "mailto:j@x")

    def test_empty_value_is_allowed(self) -> None:
        self.assertEqual(parse_content_line("SUMMARY:").value, "")

    def test_missing_colon(self) -> None:
        with self.assertRaises(ICalParseError) as ctx:
            parse_content_line("SUMMARY no colon", 3)
        self.assertEqual(ctx.exception.line, 3)
        self.assertIn("line 3", str(ctx.exception))

    def test_invalid_name(self) -> None:
        for raw in (":value", "BAD NAME:value", "BAD_NAME:x"):
            with self.subTest(raw=raw), self.assertRaises(ICalParseError):
                parse_content_line(raw)

    def test_invalid_parameter(self) -> None:
        for raw in ("DTSTART;TZID:x", "DTSTART;=x:y", "DTSTART;A B=c:y"):
            with self.subTest(raw=raw), self.assertRaises(ICalParseError):
                parse_content_line(raw)


class TestUnescapeText(unittest.TestCase):
    def test_known_escapes(self) -> None:
        self.assertEqual(unescape_text(r"a\, b\; c\\d\ne\Nf"), "a, b; c\\d\ne\nf")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(unescape_text("Plain text"), "Plain text")

    def test_invalid_escapes(self) -> None:
        for raw in ("bad\\x", "dangling\\"):
            with self.subTest(raw=raw), self.assertRaises(ICalParseError):
                unescape_text(raw)


class TestParseUtcDatetime(unittest.TestCase):
    def test_valid_utc(self) -> None:
        parsed = parse_utc_datetime("20240229T235959Z")
        self.assertEqual(parsed, utc(2024, 2, 29, 23, 59, 59))
        self.assertIs(parsed.tzinfo, timezone.utc)

    def test_rejects_non_utc_forms(self) -> None:
        for raw in ("20240101T090000", "20240101", "2024-01-01T09:00:00Z", "20240101T0900Z", ""):
            with self.subTest(raw=raw), self.assertRaises(ICalParseError):
                parse_utc_datetime(raw)

    def test_rejects_impossible_dates(self) -> None:
        for raw in ("20230229T000000Z", "20241301T000000Z", "20240101T250000Z"):
            with self.subTest(raw=raw), self.assertRaises(ICalParseError):
                parse_utc_datetime(raw)


class TestParseVevents(unittest.TestCase):
    def test_happy_path_multiple_events_in_order(self) -> None:
        text = calendar(
            "BEGIN:VEVENT",
            "UID:evt-2@example.com",
            "DTSTART:20240305T140000Z",
            "DTEND:20240305T150000Z",
            "SUMMARY:Design review",
            "END:VEVENT",
            "BEGIN:VEVENT",
            "UID:evt-1@example.com",
            "SUMMARY:Stand-up",
            "DTSTART:20240301T090000Z",
            "DTEND:20240301T091500Z",
            "END:VEVENT",
        )
        self.assertEqual(
            parse_vevents(text),
            [
                VEvent(
                    "evt-2@example.com",
                    "Design review",
                    utc(2024, 3, 5, 14),
                    utc(2024, 3, 5, 15),
                ),
                VEvent(
                    "evt-1@example.com",
                    "Stand-up",
                    utc(2024, 3, 1, 9),
                    utc(2024, 3, 1, 9, 15),
                ),
            ],
        )

    def test_folded_and_escaped_summary(self) -> None:
        text = calendar(
            "BEGIN:VEVENT",
            "UID:fold-",
            " 123",
            "SUMMARY:Lunch\\, then a very long",
            "  description\\nsecond line",
            "DTSTART:20240101T",
            "\t120000Z",
            "END:VEVENT",
        )
        (event,) = parse_vevents(text)
        self.assertEqual(event.uid, "fold-123")
        self.assertEqual(event.summary, "Lunch, then a very long description\nsecond line")
        self.assertEqual(event.dtstart, utc(2024, 1, 1, 12))

    def test_optional_fields_default(self) -> None:
        (event,) = parse_vevents("BEGIN:VEVENT\nUID:x\nDTSTART:20240101T000000Z\nEND:VEVENT\n")
        self.assertEqual(event.summary, "")
        self.assertIsNone(event.dtend)

    def test_case_insensitive_names_and_value_param(self) -> None:
        text = (
            "begin:vevent\n"
            "uid:lower\n"
            "dtstart;value=date-time:20240101T000000Z\n"
            "dtend:20240101T000000Z\n"
            "end:VEvent\n"
        )
        (event,) = parse_vevents(text)
        self.assertEqual(event.uid, "lower")
        self.assertEqual(event.dtend, event.dtstart)

    def test_nested_component_properties_are_ignored(self) -> None:
        text = calendar(
            "BEGIN:VEVENT",
            "UID:outer",
            "DTSTART:20240101T100000Z",
            "BEGIN:VALARM",
            "SUMMARY:Alarm text",
            "UID:alarm-uid",
            "END:VALARM",
            "SUMMARY:Outer",
            "END:VEVENT",
        )
        self.assertEqual(
            parse_vevents(text),
            [VEvent("outer", "Outer", utc(2024, 1, 1, 10), None)],
        )

    def test_properties_outside_vevent_are_ignored(self) -> None:
        text = calendar(
            "BEGIN:VTODO",
            "UID:todo",
            "SUMMARY:Not an event",
            "END:VTODO",
            "BEGIN:VEVENT",
            "UID:evt",
            "DTSTART:20240101T100000Z",
            "END:VEVENT",
        )
        self.assertEqual([e.uid for e in parse_vevents(text)], ["evt"])

    def test_no_events(self) -> None:
        self.assertEqual(parse_vevents(""), [])
        self.assertEqual(parse_vevents(calendar()), [])

    def test_output_is_deterministic(self) -> None:
        text = calendar(
            "BEGIN:VEVENT",
            "UID:a",
            "DTSTART:20240101T100000Z",
            "END:VEVENT",
        )
        self.assertEqual(parse_vevents(text), parse_vevents(text))

    def test_event_is_frozen(self) -> None:
        (event,) = parse_vevents("BEGIN:VEVENT\nUID:x\nDTSTART:20240101T000000Z\nEND:VEVENT")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.uid = "y"  # type: ignore[misc]

    def assert_error(self, text: str, fragment: str, line: int | None = None) -> None:
        with self.assertRaises(ICalParseError) as ctx:
            parse_vevents(text)
        self.assertIn(fragment, str(ctx.exception))
        self.assertEqual(ctx.exception.line, line)

    def test_missing_required_fields(self) -> None:
        self.assert_error(
            "BEGIN:VEVENT\nDTSTART:20240101T000000Z\nEND:VEVENT", "missing UID", 1
        )
        self.assert_error("BEGIN:VEVENT\nUID:x\nEND:VEVENT", "missing DTSTART", 1)

    def test_empty_uid(self) -> None:
        self.assert_error(
            "BEGIN:VEVENT\nUID:  \nDTSTART:20240101T000000Z\nEND:VEVENT", "UID", 2
        )

    def test_duplicate_property(self) -> None:
        self.assert_error(
            "BEGIN:VEVENT\nUID:a\nUID:b\nDTSTART:20240101T000000Z\nEND:VEVENT",
            "duplicate UID",
            3,
        )

    def test_dtend_before_dtstart(self) -> None:
        self.assert_error(
            "BEGIN:VEVENT\nUID:a\nDTSTART:20240102T000000Z\n"
            "DTEND:20240101T000000Z\nEND:VEVENT",
            "DTEND precedes DTSTART",
            4,
        )

    def test_unsupported_time_forms(self) -> None:
        cases = {
            "DTSTART;TZID=Europe/Paris:20240101T100000": "TZID",
            "DTSTART;VALUE=DATE:20240101": "VALUE=DATE",
            "DTSTART:20240101T100000": "UTC date-time",
        }
        for prop, fragment in cases.items():
            with self.subTest(prop=prop):
                self.assert_error(
                    f"BEGIN:VEVENT\nUID:a\n{prop}\nEND:VEVENT", fragment, 3
                )

    def test_invalid_summary_escape(self) -> None:
        self.assert_error(
            "BEGIN:VEVENT\nUID:a\nDTSTART:20240101T000000Z\nSUMMARY:bad\\q\nEND:VEVENT",
            "escape",
            4,
        )

    def test_unterminated_event(self) -> None:
        self.assert_error("BEGIN:VEVENT\nUID:a\nDTSTART:20240101T000000Z\n", "unterminated component VEVENT")

    def test_mismatched_end(self) -> None:
        self.assert_error("BEGIN:VEVENT\nUID:a\nEND:VTODO\n", "does not match open VEVENT", 3)
        self.assert_error("END:VEVENT\n", "does not match open nothing", 1)

    def test_nested_vevent(self) -> None:
        self.assert_error("BEGIN:VEVENT\nBEGIN:VEVENT\n", "nested VEVENT", 2)

    def test_invalid_component_name(self) -> None:
        self.assert_error("BEGIN:\n", "invalid component name", 1)

    def test_malformed_content_line(self) -> None:
        self.assert_error("BEGIN:VEVENT\nnot a property\n", "no ':' separator", 2)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_vevents(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
