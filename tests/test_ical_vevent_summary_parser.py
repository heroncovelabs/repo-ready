import unittest
from datetime import datetime, timezone

from repo_ready.ical_vevent_summary_parser import (
    ICalError,
    parse_utc_timestamp,
    parse_vevents,
    unfold_lines,
)


def ev(*body: str) -> str:
    return "\r\n".join(["BEGIN:VCALENDAR", "BEGIN:VEVENT", *body, "END:VEVENT", "END:VCALENDAR"])


BASE = ["UID:a@x", "SUMMARY:Hi", "DTSTART:20240102T030405Z"]


class TestParser(unittest.TestCase):
    def test_basic(self) -> None:
        (e,) = parse_vevents(ev(*BASE, "DTEND:20240102T040405Z"))
        self.assertEqual(e.uid, "a@x")
        self.assertEqual(e.summary, "Hi")
        self.assertEqual(e.dtstart, datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
        self.assertEqual(e.dtend, datetime(2024, 1, 2, 4, 4, 5, tzinfo=timezone.utc))

    def test_no_dtend_and_lf(self) -> None:
        (e,) = parse_vevents(ev(*BASE).replace("\r\n", "\n"))
        self.assertIsNone(e.dtend)

    def test_unfolding(self) -> None:
        self.assertEqual(unfold_lines("A:b\r\n cd\r\n\te\r\nF:g"), ["A:bcde", "F:g"])
        (e,) = parse_vevents(ev("UID:a", "SUMMARY:Hel", " lo wor", "\tld", "DTSTART:20240102T030405Z"))
        self.assertEqual(e.summary, "Hello world")

    def test_leading_continuation(self) -> None:
        with self.assertRaises(ICalError):
            unfold_lines(" x")

    def test_escapes_and_params(self) -> None:
        (e,) = parse_vevents(ev("UID:a", r"SUMMARY;LANGUAGE=en:a\, b\; c\nd\\", *BASE[2:]))
        self.assertEqual(e.summary, "a, b; c\nd\\")

    def test_bad_escape(self) -> None:
        for s in (r"x\q", "x\\"):
            with self.assertRaises(ICalError):
                parse_vevents(ev("UID:a", "SUMMARY:" + s, BASE[2]))

    def test_multiple_and_order(self) -> None:
        text = ev(*BASE) + "\r\n" + ev("UID:b", "SUMMARY:Two", BASE[2])
        self.assertEqual([e.uid for e in parse_vevents(text)], ["a@x", "b"])

    def test_empty(self) -> None:
        self.assertEqual(parse_vevents(""), [])

    def test_nested_alarm_ignored(self) -> None:
        text = ev(*BASE, "BEGIN:VALARM", "SUMMARY:alarm", "UID:zzz", "END:VALARM")
        (e,) = parse_vevents(text)
        self.assertEqual((e.uid, e.summary), ("a@x", "Hi"))

    def test_case_insensitive_names(self) -> None:
        (e,) = parse_vevents(ev("uid:a", "summary:s", "dtstart:20240102T030405Z"))
        self.assertEqual(e.uid, "a")

    def test_timestamp_errors(self) -> None:
        for bad in ("20240102T030405", "20240102", "20241302T030405Z", "20240102T250405Z", "", "x"):
            with self.assertRaises(ICalError):
                parse_utc_timestamp(bad)
        with self.assertRaises(ICalError):
            parse_vevents(ev("UID:a", "SUMMARY:s", "DTSTART;TZID=Europe/Paris:20240102T030405Z"))
        with self.assertRaises(ICalError):
            parse_vevents(ev("UID:a", "SUMMARY:s", "DTSTART:20240102T030405"))

    def test_end_before_start(self) -> None:
        with self.assertRaises(ICalError):
            parse_vevents(ev(*BASE, "DTEND:20240101T030405Z"))

    def test_missing_required(self) -> None:
        for i in range(3):
            body = [b for j, b in enumerate(BASE) if j != i]
            with self.assertRaises(ICalError):
                parse_vevents(ev(*body))

    def test_empty_uid(self) -> None:
        with self.assertRaises(ICalError):
            parse_vevents(ev("UID:", "SUMMARY:s", BASE[2]))

    def test_duplicate(self) -> None:
        with self.assertRaises(ICalError):
            parse_vevents(ev(*BASE, "UID:b"))

    def test_structure_errors(self) -> None:
        for text in (
            "BEGIN:VEVENT\r\n" + "\r\n".join(BASE),
            "END:VEVENT",
            "BEGIN:VEVENT\r\nBEGIN:VEVENT\r\nEND:VEVENT",
            "BEGIN:VEVENT\r\nEND:VCALENDAR",
            "BEGIN:VCALENDAR\r\nnonsense",
        ):
            with self.assertRaises(ICalError):
                parse_vevents(text)

    def test_non_string(self) -> None:
        with self.assertRaises(ICalError):
            parse_vevents(b"x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
