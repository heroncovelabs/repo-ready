import dataclasses
import unittest
from datetime import datetime, timezone

from repo_ready.ical_vevent_summary_parser_m23p1 import VEventSummary, parse_vevents

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
START = datetime(2026, 3, 1, 9, 30, 0, tzinfo=timezone.utc)
END = datetime(2026, 3, 1, 10, 45, 15, tzinfo=timezone.utc)
UID = "UID:a@example.com"
DTSTART = "DTSTART:20260301T093000Z"
DTEND = "DTEND:20260301T104515Z"


def event(*lines: str, newline: str = "\r\n") -> str:
    return newline.join(("BEGIN:VEVENT", *lines, "END:VEVENT", ""))


def only(*lines: str) -> VEventSummary:
    (result,) = parse_vevents(event(*lines))
    return result


class TestHappyPaths(unittest.TestCase):
    def test_extracts_all_properties(self) -> None:
        self.assertEqual(
            only(UID, "SUMMARY:Planning", DTSTART, DTEND),
            VEventSummary("a@example.com", "Planning", START, END),
        )

    def test_events_keep_document_order_inside_calendar(self) -> None:
        text = (
            "BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            + event("UID:z", DTSTART)
            + event("UID:a", DTSTART)
            + "END:VCALENDAR\r\n"
        )
        self.assertEqual([item.uid for item in parse_vevents(text)], ["z", "a"])

    def test_line_endings_and_bom(self) -> None:
        for newline in ("\r\n", "\n", "\r"):
            with self.subTest(newline=newline):
                text = BOM + event(UID, DTSTART, DTEND, newline=newline)
                self.assertEqual(
                    parse_vevents(text),
                    (VEventSummary("a@example.com", None, START, END),),
                )

    def test_names_are_case_insensitive_and_params_ignored(self) -> None:
        text = (
            "begin:vevent\nuid:x\n"
            'summary;ALTREP="cid:a;b":Hi: there\n'
            "dtstart;value=date-time:20260301T093000Z\nend:vevent"
        )
        self.assertEqual(
            parse_vevents(text), (VEventSummary("x", "Hi: there", START, None),)
        )

    def test_result_is_frozen(self) -> None:
        result = only(UID, DTSTART)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.uid = "b"  # type: ignore[misc]


class TestUnfoldingAndText(unittest.TestCase):
    def test_unfolds_space_and_tab_continuations(self) -> None:
        result = only(
            "UID:abc",
            " def",
            "SUMMARY:Hello",
            "  wor",
            "\tld",
            "DTSTART:20260301T",
            " 093000Z",
        )
        self.assertEqual(result, VEventSummary("abcdef", "Hello world", START, None))

    def test_unfolds_property_name_and_begin_line(self) -> None:
        text = "BEGIN:VEV\n ENT\nUI\n D:x\n" + DTSTART + "\nEND:VEVENT\n"
        self.assertEqual(parse_vevents(text)[0].uid, "x")

    def test_text_escapes(self) -> None:
        result = only(UID, r"SUMMARY:a\, b\; c\\n d\ne\Nf \q", DTSTART)
        self.assertEqual(result.summary, "a, b; c\\n d\ne\nf \\q")

    def test_empty_summary_is_kept(self) -> None:
        self.assertEqual(only(UID, "SUMMARY:", DTSTART).summary, "")

    def test_unicode_line_separator_is_not_a_line_break(self) -> None:
        result = only(UID, "SUMMARY:a\u2028b", DTSTART)
        self.assertEqual(result.summary, "a\u2028b")


class TestScoping(unittest.TestCase):
    def test_nested_alarm_properties_are_ignored(self) -> None:
        result = only(
            UID,
            "BEGIN:VALARM",
            "UID:alarm",
            "SUMMARY:alarm",
            "END:VALARM",
            DTSTART,
        )
        self.assertEqual(result, VEventSummary("a@example.com", None, START, None))

    def test_other_components_are_ignored(self) -> None:
        text = "BEGIN:VTODO\nUID:t\nDTSTART:bad\nEND:VTODO\n"
        self.assertEqual(parse_vevents(text), ())

    def test_inputs_without_events(self) -> None:
        for text in ("", "\r\n\r\n", BOM, "not a calendar"):
            with self.subTest(text=text):
                self.assertEqual(parse_vevents(text), ())


class TestErrors(unittest.TestCase):
    def assert_invalid(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            parse_vevents(text)

    def test_non_string_input(self) -> None:
        for value in (None, b"BEGIN:VEVENT", 1):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_vevents(value)  # type: ignore[arg-type]

    def test_missing_required_properties(self) -> None:
        self.assert_invalid(event(DTSTART), "line 1: VEVENT is missing UID")
        self.assert_invalid(event(UID), "line 1: VEVENT is missing DTSTART")

    def test_empty_uid(self) -> None:
        self.assert_invalid(event("UID:", DTSTART), "line 2: UID is empty")

    def test_duplicate_properties(self) -> None:
        for line in (UID, "SUMMARY:s", DTSTART, DTEND):
            name = line.split(":")[0]
            with self.subTest(name=name):
                lines = dict.fromkeys((UID, "SUMMARY:s", DTSTART, DTEND))
                self.assert_invalid(event(*lines, line), f"line 6: duplicate {name}")

    def test_non_utc_or_impossible_timestamps(self) -> None:
        bad = (
            "DTSTART:20260301T093000",
            "DTSTART:20260301",
            "DTSTART:20260301T093000+0100",
            "DTSTART:20260230T093000Z",
            "DTSTART:20260301T240000Z",
            "DTSTART;TZID=Europe/Paris:20260301T093000Z",
            "DTSTART;VALUE=DATE:20260301T093000Z",
            "DTSTART:",
        )
        for line in bad:
            with self.subTest(line=line):
                self.assert_invalid(event(UID, line), "line 3: DTSTART is not")

    def test_invalid_dtend(self) -> None:
        self.assert_invalid(event(UID, DTSTART, "DTEND:soon"), "line 4: DTEND is not")

    def test_malformed_line_in_event_does_not_leak_content(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_vevents(event(UID, "secret hunter2", DTSTART))
        self.assertEqual(str(caught.exception), "line 3: malformed content line")

    def test_leading_continuation(self) -> None:
        self.assert_invalid(" BEGIN:VEVENT", "line 1: continuation")

    def test_unbalanced_components(self) -> None:
        self.assert_invalid("BEGIN:VEVENT\nUID:x\n", "unterminated")
        self.assert_invalid("BEGIN:VCALENDAR\n", "unterminated")
        self.assert_invalid("END:VEVENT\n", "line 1: END does not match")
        self.assert_invalid(
            "BEGIN:VEVENT\nEND:VCALENDAR\n", "line 2: END does not match"
        )

    def test_nested_event(self) -> None:
        self.assert_invalid("BEGIN:VEVENT\nBEGIN:VEVENT\n", "line 2: nested VEVENT")


if __name__ == "__main__":
    unittest.main()
