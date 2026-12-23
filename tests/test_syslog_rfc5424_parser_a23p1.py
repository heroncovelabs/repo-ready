import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_a23p1 import (
    SyslogMessage,
    SyslogParseError,
    decode_pri,
    parse_syslog,
    parse_timestamp,
)

# Examples from RFC 5424 section 6.5.
RFC_EXAMPLE_1 = (
    "<34>1 2003-10-11T22:14:15.003Z mymachine.example.com su - ID47 - "
    "\N{ZERO WIDTH NO-BREAK SPACE}'su root' failed for lonvick on /dev/pts/8"
)
RFC_EXAMPLE_2 = (
    "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
    "%% It's time to make the do-nuts."
)
RFC_EXAMPLE_3 = (
    '<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 '
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"] '
    "An application event log entry..."
)
RFC_EXAMPLE_4 = (
    '<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 '
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
    '[examplePriority@32473 class="high"]'
)


class TestParseSyslogHappyPaths(unittest.TestCase):
    def test_rfc_example_without_structured_data(self) -> None:
        message = parse_syslog(RFC_EXAMPLE_1)
        self.assertEqual(
            message,
            SyslogMessage(
                facility=4,
                severity=2,
                version=1,
                timestamp=datetime(2003, 10, 11, 22, 14, 15, 3000, timezone.utc),
                hostname="mymachine.example.com",
                app_name="su",
                procid=None,
                msgid="ID47",
                structured_data=None,
                message="'su root' failed for lonvick on /dev/pts/8",
            ),
        )
        self.assertEqual(message.facility_name, "auth")
        self.assertEqual(message.severity_name, "crit")
        self.assertEqual(message.pri, 34)

    def test_rfc_example_with_negative_offset_and_microseconds(self) -> None:
        message = parse_syslog(RFC_EXAMPLE_2)
        self.assertEqual(message.facility, 20)
        self.assertEqual(message.facility_name, "local4")
        self.assertEqual(message.severity, 5)
        self.assertEqual(message.severity_name, "notice")
        self.assertEqual(
            message.timestamp,
            datetime(2003, 8, 24, 5, 14, 15, 3, timezone(timedelta(hours=-7))),
        )
        self.assertEqual(message.hostname, "192.0.2.1")
        self.assertEqual(message.app_name, "myproc")
        self.assertEqual(message.procid, "8710")
        self.assertIsNone(message.msgid)
        self.assertEqual(message.message, "%% It's time to make the do-nuts.")

    def test_rfc_example_with_structured_data_and_message(self) -> None:
        message = parse_syslog(RFC_EXAMPLE_3)
        self.assertEqual(
            message.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]',
        )
        self.assertEqual(message.app_name, "evntslog")
        self.assertEqual(message.message, "An application event log entry...")

    def test_rfc_example_with_multiple_sd_elements_and_no_message(self) -> None:
        message = parse_syslog(RFC_EXAMPLE_4)
        self.assertEqual(
            message.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
            '[examplePriority@32473 class="high"]',
        )
        self.assertEqual(message.message, "")

    def test_all_nil_header_fields(self) -> None:
        message = parse_syslog("<0>1 - - - - - -")
        self.assertEqual((message.facility, message.severity), (0, 0))
        self.assertEqual(message.facility_name, "kern")
        self.assertEqual(message.severity_name, "emerg")
        self.assertIsNone(message.timestamp)
        self.assertIsNone(message.hostname)
        self.assertIsNone(message.app_name)
        self.assertIsNone(message.procid)
        self.assertIsNone(message.msgid)
        self.assertIsNone(message.structured_data)
        self.assertEqual(message.message, "")

    def test_empty_message_after_separator(self) -> None:
        self.assertEqual(parse_syslog("<13>1 - host app - - - ").message, "")

    def test_message_keeps_inner_and_trailing_spaces(self) -> None:
        message = parse_syslog("<13>1 - host app - - -   spaced  out  ")
        self.assertEqual(message.message, "  spaced  out  ")

    def test_message_may_contain_unicode_and_brackets(self) -> None:
        message = parse_syslog("<13>1 - host app - - - [not sd] café ✓")
        self.assertIsNone(message.structured_data)
        self.assertEqual(message.message, "[not sd] café ✓")

    def test_trailing_newline_is_ignored(self) -> None:
        for suffix in ("\n", "\r\n"):
            with self.subTest(suffix=suffix):
                message = parse_syslog("<13>1 - host app - - - hello" + suffix)
                self.assertEqual(message.message, "hello")

    def test_two_digit_version(self) -> None:
        self.assertEqual(parse_syslog("<13>12 - - - - - -").version, 12)

    def test_maximum_pri(self) -> None:
        message = parse_syslog("<191>1 - - - - - -")
        self.assertEqual((message.facility, message.severity), (23, 7))
        self.assertEqual(message.facility_name, "local7")
        self.assertEqual(message.severity_name, "debug")

    def test_structured_data_with_escaped_characters(self) -> None:
        sd = r'[id@1 a="quote \" bracket \] slash \\" b="x y"]'
        message = parse_syslog(f"<13>1 - host app - - {sd} tail")
        self.assertEqual(message.structured_data, sd)
        self.assertEqual(message.message, "tail")

    def test_structured_data_with_empty_param_value_and_no_params(self) -> None:
        message = parse_syslog('<13>1 - host app - - [a b=""][c] msg')
        self.assertEqual(message.structured_data, '[a b=""][c]')
        self.assertEqual(message.message, "msg")

    def test_header_fields_at_maximum_length(self) -> None:
        hostname, app, procid, msgid = "h" * 255, "a" * 48, "p" * 128, "m" * 32
        message = parse_syslog(f"<13>1 - {hostname} {app} {procid} {msgid} -")
        self.assertEqual(message.hostname, hostname)
        self.assertEqual(message.app_name, app)
        self.assertEqual(message.procid, procid)
        self.assertEqual(message.msgid, msgid)

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_syslog(RFC_EXAMPLE_3), parse_syslog(RFC_EXAMPLE_3))

    def test_result_is_immutable(self) -> None:
        message = parse_syslog(RFC_EXAMPLE_1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            message.hostname = "other"  # type: ignore[misc]


class TestParseSyslogErrors(unittest.TestCase):
    def assert_invalid(self, line: str, fragment: str) -> None:
        with self.assertRaises(SyslogParseError) as ctx:
            parse_syslog(line)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (b"<13>1 - - - - - -", None, 42):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_syslog(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))

    def test_empty_input(self) -> None:
        for line in ("", "\n", "\r\n"):
            with self.subTest(line=line):
                self.assert_invalid(line, "empty")

    def test_malformed_pri_or_version(self) -> None:
        cases = (
            "13>1 - - - - - -",
            "<>1 - - - - - -",
            "<1a>1 - - - - - -",
            "<1234>1 - - - - - -",
            "<13> - - - - - -",
            "<13>1- - - - - -",
            "<13>123 - - - - - -",
            "<13>x - - - - - -",
            " <13>1 - - - - - -",
        )
        for line in cases:
            with self.subTest(line=line):
                self.assert_invalid(line, "<PRI>VERSION")

    def test_pri_out_of_range(self) -> None:
        self.assert_invalid("<192>1 - - - - - -", "outside the range")

    def test_pri_leading_zero(self) -> None:
        self.assert_invalid("<013>1 - - - - - -", "leading zero")

    def test_version_leading_zero(self) -> None:
        for line in ("<13>0 - - - - - -", "<13>01 - - - - - -"):
            with self.subTest(line=line):
                self.assert_invalid(line, "invalid version")

    def test_missing_header_fields(self) -> None:
        for line in ("<13>1 -", "<13>1 - host app - -", "<13>1 - - - - -"):
            with self.subTest(line=line):
                self.assert_invalid(line, "missing fields")

    def test_empty_header_field_from_double_space(self) -> None:
        self.assert_invalid("<13>1 - host  app - - -", "app-name is empty")

    def test_header_field_with_non_ascii(self) -> None:
        self.assert_invalid("<13>1 - hóst app - - -", "hostname contains")

    def test_header_field_with_control_character(self) -> None:
        self.assert_invalid("<13>1 - host ap\tp - - -", "app-name contains")

    def test_header_fields_too_long(self) -> None:
        cases = {
            "hostname": "<13>1 - " + "h" * 256 + " app - - -",
            "app-name": "<13>1 - host " + "a" * 49 + " - - -",
            "procid": "<13>1 - host app " + "p" * 129 + " - -",
            "msgid": "<13>1 - host app - " + "m" * 33 + " -",
        }
        for name, line in cases.items():
            with self.subTest(field=name):
                self.assert_invalid(line, f"{name} exceeds")

    def test_invalid_timestamp(self) -> None:
        self.assert_invalid("<13>1 2003-10-11 host app - - -", "invalid timestamp")

    def test_structured_data_not_nil_or_bracket(self) -> None:
        self.assert_invalid("<13>1 - host app - - hello", "must be '-'")

    def test_nil_structured_data_not_followed_by_space(self) -> None:
        self.assert_invalid("<13>1 - host app - - -hello", "followed by a space")

    def test_structured_data_not_followed_by_space(self) -> None:
        self.assert_invalid("<13>1 - host app - - [a]msg", "followed by a space")

    def test_unterminated_structured_data(self) -> None:
        cases = (
            "<13>1 - host app - - [a b=\"1\"",
            "<13>1 - host app - - [a b=\"1]\"",
            '<13>1 - host app - - [a b="x\\"]',
        )
        for line in cases:
            with self.subTest(line=line):
                self.assert_invalid(line, "unterminated")

    def test_structured_data_missing_sd_id(self) -> None:
        for sd in ("[]", "[ a]", "[", '[="x"]'):
            with self.subTest(sd=sd):
                self.assert_invalid(f"<13>1 - host app - - {sd}", "SD-ID")


class TestParseTimestamp(unittest.TestCase):
    def test_nil_value(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_valid_timestamps(self) -> None:
        cases = {
            "1985-04-12T23:20:50.52Z": datetime(
                1985, 4, 12, 23, 20, 50, 520000, timezone.utc
            ),
            "1985-04-12T19:20:50.52-04:00": datetime(
                1985, 4, 12, 19, 20, 50, 520000, timezone(timedelta(hours=-4))
            ),
            "2003-10-11T22:14:15Z": datetime(2003, 10, 11, 22, 14, 15, 0, timezone.utc),
            "2024-02-29T00:00:00+05:30": datetime(
                2024, 2, 29, 0, 0, 0, 0, timezone(timedelta(hours=5, minutes=30))
            ),
            "2003-08-24T05:14:15.000003-07:00": datetime(
                2003, 8, 24, 5, 14, 15, 3, timezone(timedelta(hours=-7))
            ),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                parsed = parse_timestamp(text)
                self.assertEqual(parsed, expected)
                assert parsed is not None
                self.assertEqual(parsed.utcoffset(), expected.utcoffset())

    def test_invalid_timestamps(self) -> None:
        cases = (
            "",
            "2003-10-11T22:14:15",  # missing offset
            "2003-10-11 22:14:15Z",  # space instead of T
            "2003-10-11t22:14:15z",  # lowercase separators
            "03-10-11T22:14:15Z",  # two-digit year
            "2003-10-11T22:14:15.1234567Z",  # more than six fraction digits
            "2003-10-11T22:14:15.Z",  # empty fraction
            "2003-10-11T22:14:15+0700",  # offset without colon
            "2003-13-11T22:14:15Z",  # month out of range
            "2003-02-29T22:14:15Z",  # not a leap year
            "2003-10-11T24:00:00Z",  # hour out of range
            "1990-12-31T23:59:60Z",  # leap second
            "2003-10-11T22:14:15+24:00",  # offset hour out of range
            "2003-10-11T22:14:15+05:60",  # offset minute out of range
        )
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(SyslogParseError):
                    parse_timestamp(text)


class TestDecodePri(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(decode_pri(0), (0, 0))
        self.assertEqual(decode_pri(7), (0, 7))
        self.assertEqual(decode_pri(8), (1, 0))
        self.assertEqual(decode_pri(165), (20, 5))
        self.assertEqual(decode_pri(191), (23, 7))

    def test_out_of_range(self) -> None:
        for pri in (-1, 192, 1000):
            with self.subTest(pri=pri):
                with self.assertRaises(SyslogParseError):
                    decode_pri(pri)

    def test_non_int(self) -> None:
        for pri in ("13", 13.0, True, None):
            with self.subTest(pri=pri):
                with self.assertRaises(TypeError):
                    decode_pri(pri)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
