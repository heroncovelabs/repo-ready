import unittest
from datetime import datetime, timezone

from repo_ready.ical_vevent_summary_parser_a23p1 import (
    ICalParseError,
    VEventSummary,
    parse_utc_timestamp,
    parse_vevents,
    unescape_text,
    unfold_lines,
)


def ev(*lines: str) -> str:
    return "\r\n".join(["BEGIN:VCALENDAR", "BEGIN:VEVENT", *lines, "END:VEVENT", "END:VCALENDAR", ""])


BASE = ["UID:a@x", "SUMMARY:Hi", "DTSTART:20240102T030405Z", "DTEND:20240102T040405Z"]


def utc(*a: int) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


class UnfoldTests(unittest.TestCase):
    def test_unfold_space_and_tab(self):
        self.assertEqual(unfold_lines("A:b\r\n c\r\n\td\r\nE:f"), ["A:bcd", "E:f"])

    def test_unfold_lf_only(self):
        self.assertEqual(unfold_lines("A:b\n c"), ["A:bc"])

    def test_leading_continuation_raises(self):
        with self.assertRaises(ICalParseError):
            unfold_lines(" x")

    def test_non_string(self):
        with self.assertRaises(ICalParseError):
            unfold_lines(None)  # type: ignore[arg-type]


class TimestampTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_utc_timestamp("20240229T235959Z"), utc(2024, 2, 29, 23, 59, 59))

    def test_invalid(self):
        for bad in ["20240102T030405", "20240102", "20230229T000000Z", "20240102T250000Z", "", "x"]:
            with self.subTest(bad=bad), self.assertRaises(ICalParseError):
                parse_utc_timestamp(bad)


class UnescapeTests(unittest.TestCase):
    def test_unescape(self):
        self.assertEqual(unescape_text("a\\, b\\; c\\\\ d\\nE\\N"), "a, b; c\\ d\nE\n")

    def test_trailing_backslash_kept(self):
        self.assertEqual(unescape_text("a\\"), "a\\")


class ParseTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(
            parse_vevents(ev(*BASE)),
            [VEventSummary("a@x", "Hi", utc(2024, 1, 2, 3, 4, 5), utc(2024, 1, 2, 4, 4, 5))],
        )

    def test_empty_and_no_events(self):
        self.assertEqual(parse_vevents(""), [])
        self.assertEqual(parse_vevents("BEGIN:VCALENDAR\nEND:VCALENDAR\n"), [])

    def test_folded_summary(self):
        text = ev("UID:a@x", "SUMMARY:Long sum", " mary here", *BASE[2:])
        self.assertEqual(parse_vevents(text)[0].summary, "Long summary here")

    def test_params_and_case(self):
        text = ev(
            "uid:a@x",
            "SUMMARY;LANGUAGE=en:Hello\\, world",
            "dtstart;VALUE=DATE-TIME:20240102T030405Z",
            BASE[3],
        )
        e = parse_vevents(text)[0]
        self.assertEqual((e.uid, e.summary), ("a@x", "Hello, world"))

    def test_multiple_in_order(self):
        text = ev(*BASE) + ev("UID:b@x", *BASE[1:])
        self.assertEqual([e.uid for e in parse_vevents(text)], ["a@x", "b@x"])

    def test_nested_alarm_ignored(self):
        text = ev(*BASE, "BEGIN:VALARM", "SUMMARY:ignored", "END:VALARM")
        self.assertEqual(parse_vevents(text)[0].summary, "Hi")

    def test_other_properties_ignored_and_colon_in_value(self):
        text = ev("UID:a@x", "SUMMARY:Meet: now", "LOCATION:Room", *BASE[2:])
        self.assertEqual(parse_vevents(text)[0].summary, "Meet: now")

    def test_zero_length_event(self):
        text = ev("UID:a@x", "SUMMARY:s", "DTSTART:20240102T030405Z", "DTEND:20240102T030405Z")
        e = parse_vevents(text)[0]
        self.assertEqual(e.dtstart, e.dtend)

    def test_deterministic(self):
        self.assertEqual(parse_vevents(ev(*BASE)), parse_vevents(ev(*BASE)))


class ErrorTests(unittest.TestCase):
    def assertBad(self, text: str):
        with self.assertRaises(ICalParseError):
            parse_vevents(text)

    def test_missing_each_field(self):
        for i in range(4):
            lines = BASE[:i] + BASE[i + 1:]
            with self.subTest(missing=BASE[i]):
                self.assertBad(ev(*lines))

    def test_empty_uid(self):
        self.assertBad(ev("UID:", *BASE[1:]))

    def test_non_utc_dtstart(self):
        self.assertBad(ev(*BASE[:2], "DTSTART;TZID=Europe/Paris:20240102T030405", BASE[3]))

    def test_date_only(self):
        self.assertBad(ev(*BASE[:2], "DTSTART;VALUE=DATE:20240102", BASE[3]))

    def test_end_before_start(self):
        self.assertBad(ev(*BASE[:3], "DTEND:20240101T000000Z"))

    def test_duplicate(self):
        self.assertBad(ev(*BASE, "UID:other"))

    def test_unterminated(self):
        self.assertBad("BEGIN:VEVENT\n" + "\n".join(BASE))

    def test_nested_begin(self):
        self.assertBad("BEGIN:VEVENT\nBEGIN:VEVENT\nEND:VEVENT\nEND:VEVENT")

    def test_stray_end(self):
        self.assertBad("END:VEVENT")

    def test_unterminated_nested(self):
        self.assertBad(ev(*BASE, "BEGIN:VALARM"))

    def test_malformed_line(self):
        self.assertBad(ev(*BASE, "NOCOLON"))

    def test_stray_nested_end(self):
        self.assertBad(ev(*BASE, "END:VALARM"))


if __name__ == "__main__":
    unittest.main()
