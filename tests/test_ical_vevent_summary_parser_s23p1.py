import dataclasses
import unittest
from datetime import datetime, timezone

from repo_ready.ical_vevent_summary_parser_s23p1 import VEventSummary, parse_vevents

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
START = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
END = datetime(2026, 1, 2, 4, 0, 0, tzinfo=timezone.utc)


def event(*lines: str) -> str:
    return "\r\n".join(("BEGIN:VEVENT", *lines, "END:VEVENT", ""))


def only(*lines: str) -> VEventSummary:
    (parsed,) = parse_vevents(event(*lines))
    return parsed


class TestExtraction(unittest.TestCase):
    def test_full_calendar_in_document_order(self) -> None:
        text = (
            "BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            + event(
                "UID:b@example.com",
                "SUMMARY:Second by name",
                "DTSTART:20260102T030405Z",
                "DTEND:20260102T040000Z",
                "LOCATION:ignored",
            )
            + event("UID:a@example.com")
            + "END:VCALENDAR\r\n"
        )
        self.assertEqual(
            parse_vevents(text),
            (
                VEventSummary("b@example.com", "Second by name", START, END),
                VEventSummary("a@example.com", None, None, None),
            ),
        )

    def test_input_without_events(self) -> None:
        for text in ("", "\r\n", "BEGIN:VCALENDAR\r\nUID:x\r\nEND:VCALENDAR\r\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_vevents(text), ())

    def test_names_case_bom_and_blank_lines(self) -> None:
        text = BOM + "begin:vevent\n\nuid:x\ndtStart:20260102T030405Z\nEnd:VEvent"
        self.assertEqual(parse_vevents(text), (VEventSummary("x", None, START, None),))

    def test_parameters_with_quoted_delimiters(self) -> None:
        parsed = only(
            'SUMMARY;ALTREP="http://example.com/a;b:c";LANGUAGE=en:Title: part; two',
            "DTSTART;VALUE=DATE-TIME:20260102T030405Z",
            'DTEND;X-NOTE="TZID=Nowhere":20260102T040000Z',
        )
        self.assertEqual(parsed.summary, "Title: part; two")
        self.assertEqual((parsed.dtstart, parsed.dtend), (START, END))

    def test_nested_components_are_ignored(self) -> None:
        parsed = only(
            "BEGIN:VALARM",
            "SUMMARY:Alarm",
            "UID:alarm",
            "END:VALARM",
            "SUMMARY:Event",
        )
        self.assertEqual((parsed.uid, parsed.summary), (None, "Event"))

    def test_text_escapes(self) -> None:
        parsed = only(r"SUMMARY:a\, b\; c\\n d\ne\Nf", r"UID:x\,y")
        self.assertEqual(parsed.summary, "a, b; c\\n d\ne\nf")
        self.assertEqual(parsed.uid, "x,y")

    def test_unicode_line_separator_stays_in_value(self) -> None:
        self.assertEqual(only("SUMMARY:a\u2028b").summary, "a\u2028b")

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            only("UID:x").uid = "y"  # type: ignore[misc]


class TestUnfolding(unittest.TestCase):
    def test_space_and_tab_folds_for_each_line_ending(self) -> None:
        lines = (
            "BEGIN:VEV",
            " ENT",
            "SUM",
            "\tMARY:Hello",
            "  wor",
            " ld",
            "DTSTART:20260102T",
            " 030405Z",
            "END:VEVENT",
        )
        for newline in ("\r\n", "\n", "\r"):
            with self.subTest(newline=newline):
                self.assertEqual(
                    parse_vevents(newline.join(lines) + newline),
                    (VEventSummary(None, "Hello world", START, None),),
                )

    def test_escape_split_across_a_fold(self) -> None:
        self.assertEqual(only("SUMMARY:a\\", " ,b").summary, "a,b")


class TestErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            parse_vevents(text)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_vevents(b"BEGIN:VEVENT")  # type: ignore[arg-type]

    def test_non_utc_times(self) -> None:
        for line in (
            "DTSTART:20260102T030405",
            "DTSTART:20260102",
            "DTSTART:20260102T030405+0100",
            "DTSTART;VALUE=DATE:20260102",
            "DTSTART;TZID=Europe/Paris:20260102T030405",
            "DTSTART;tzid=Europe/Paris:20260102T030405Z",
        ):
            with self.subTest(line=line):
                self.assert_rejected(event(line), "not a UTC date-time at line 2")

    def test_out_of_range_time(self) -> None:
        self.assert_rejected(event("DTEND:20260230T000000Z"), "DTEND is out of range")

    def test_repeated_property(self) -> None:
        self.assert_rejected(event("UID:a", "uid:b"), "repeated UID at line 3")

    def test_malformed_line_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_vevents(event("secret-token"))
        self.assertEqual(str(caught.exception), "malformed content line at line 2")

    def test_leading_continuation(self) -> None:
        self.assert_rejected(" UID:x", "continuation without a content line")

    def test_structure(self) -> None:
        for text, message in (
            ("BEGIN:VEVENT\nUID:x\n", "unterminated component"),
            ("END:VEVENT\n", "unmatched END at line 1"),
            ("BEGIN:VEVENT\nEND:VCALENDAR\n", "unmatched END at line 2"),
            ("BEGIN:VEVENT\nBEGIN:VEVENT\n", "nested VEVENT at line 2"),
        ):
            with self.subTest(text=text):
                self.assert_rejected(text, message)


if __name__ == "__main__":
    unittest.main()
