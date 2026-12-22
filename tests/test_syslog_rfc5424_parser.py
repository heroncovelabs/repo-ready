import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser import (
    SyslogMessage,
    SyslogParseError,
    parse_syslog_message,
    parse_timestamp,
    split_priority,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# Examples from RFC 5424 section 6.5.
EXAMPLE_1 = (
    "<34>1 2003-10-11T22:14:15.003Z mymachine.example.com su - ID47 - "
    + BOM
    + "'su root' failed for lonvick on /dev/pts/8"
)
EXAMPLE_2 = (
    "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
    "%% It's time to make the do-nuts."
)
EXAMPLE_3 = (
    "<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 "
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"] '
    + BOM
    + "An application event log entry..."
)
EXAMPLE_4 = (
    "<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 "
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
    '[examplePriority@32473 class="high"]'
)

HEADER = "<13>1 2024-01-02T03:04:05Z host app 42 MID"


class TestParseSyslogMessageHappyPaths(unittest.TestCase):
    def test_rfc_example_1(self) -> None:
        msg = parse_syslog_message(EXAMPLE_1)
        self.assertEqual(
            msg,
            SyslogMessage(
                facility=4,
                severity=2,
                version=1,
                timestamp=datetime(2003, 10, 11, 22, 14, 15, 3000, tzinfo=timezone.utc),
                hostname="mymachine.example.com",
                app_name="su",
                procid=None,
                msgid="ID47",
                structured_data=None,
                message="'su root' failed for lonvick on /dev/pts/8",
            ),
        )
        self.assertEqual(msg.priority, 34)
        self.assertEqual(msg.facility_name, "auth")
        self.assertEqual(msg.severity_name, "crit")

    def test_rfc_example_2_with_negative_offset_and_microseconds(self) -> None:
        msg = parse_syslog_message(EXAMPLE_2)
        self.assertEqual((msg.facility, msg.severity), (20, 5))
        self.assertEqual(msg.facility_name, "local4")
        self.assertEqual(msg.severity_name, "notice")
        self.assertEqual(
            msg.timestamp,
            datetime(
                2003, 8, 24, 5, 14, 15, 3,
                tzinfo=timezone(timedelta(hours=-7)),
            ),
        )
        self.assertEqual(msg.hostname, "192.0.2.1")
        self.assertEqual(msg.app_name, "myproc")
        self.assertEqual(msg.procid, "8710")
        self.assertIsNone(msg.msgid)
        self.assertIsNone(msg.structured_data)
        self.assertEqual(msg.message, "%% It's time to make the do-nuts.")

    def test_rfc_example_3_with_structured_data_and_message(self) -> None:
        msg = parse_syslog_message(EXAMPLE_3)
        self.assertEqual(msg.app_name, "evntslog")
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]',
        )
        self.assertEqual(msg.message, "An application event log entry...")

    def test_rfc_example_4_multiple_sd_elements_without_message(self) -> None:
        msg = parse_syslog_message(EXAMPLE_4)
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
            '[examplePriority@32473 class="high"]',
        )
        self.assertIsNone(msg.message)

    def test_all_nil_fields(self) -> None:
        msg = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual((msg.facility, msg.severity), (0, 0))
        self.assertEqual(msg.facility_name, "kern")
        self.assertEqual(msg.severity_name, "emerg")
        self.assertIsNone(msg.timestamp)
        self.assertIsNone(msg.hostname)
        self.assertIsNone(msg.app_name)
        self.assertIsNone(msg.procid)
        self.assertIsNone(msg.msgid)
        self.assertIsNone(msg.structured_data)
        self.assertIsNone(msg.message)

    def test_max_priority(self) -> None:
        msg = parse_syslog_message("<191>1 - - - - - -")
        self.assertEqual((msg.facility, msg.severity), (23, 7))
        self.assertEqual(msg.facility_name, "local7")
        self.assertEqual(msg.severity_name, "debug")

    def test_empty_message_after_separator(self) -> None:
        self.assertEqual(parse_syslog_message(HEADER + " - ").message, "")

    def test_message_preserves_inner_and_trailing_spaces(self) -> None:
        msg = parse_syslog_message(HEADER + " -   spaced  out  ")
        self.assertEqual(msg.message, "  spaced  out  ")

    def test_message_without_bom_and_with_unicode(self) -> None:
        msg = parse_syslog_message(HEADER + " - café ✓")
        self.assertEqual(msg.message, "café ✓")

    def test_only_leading_bom_is_removed(self) -> None:
        msg = parse_syslog_message(HEADER + " - " + BOM + "a" + BOM)
        self.assertEqual(msg.message, "a" + BOM)

    def test_trailing_line_terminators_are_ignored(self) -> None:
        for suffix in ("\n", "\r\n"):
            with self.subTest(suffix=suffix):
                msg = parse_syslog_message(HEADER + " - hello" + suffix)
                self.assertEqual(msg.message, "hello")

    def test_message_containing_brackets_is_not_structured_data(self) -> None:
        msg = parse_syslog_message(HEADER + ' - [not="sd"]')
        self.assertIsNone(msg.structured_data)
        self.assertEqual(msg.message, '[not="sd"]')

    def test_sd_element_without_params(self) -> None:
        msg = parse_syslog_message(HEADER + " [origin] body")
        self.assertEqual(msg.structured_data, "[origin]")
        self.assertEqual(msg.message, "body")

    def test_escaped_characters_in_param_value(self) -> None:
        sd = r'[id@1 a="q\"uote" b="back\\slash" c="br\]acket" d=""]'
        msg = parse_syslog_message(HEADER + " " + sd + " tail")
        self.assertEqual(msg.structured_data, sd)
        self.assertEqual(msg.message, "tail")

    def test_param_value_may_contain_spaces_and_unicode(self) -> None:
        sd = '[id@1 note="a b é"]'
        self.assertEqual(parse_syslog_message(HEADER + " " + sd).structured_data, sd)

    def test_field_length_limits_are_inclusive(self) -> None:
        line = "<13>1 - {} {} {} {} -".format("h" * 255, "a" * 48, "p" * 128, "m" * 32)
        msg = parse_syslog_message(line)
        self.assertEqual(len(msg.hostname or ""), 255)
        self.assertEqual(len(msg.app_name or ""), 48)
        self.assertEqual(len(msg.procid or ""), 128)
        self.assertEqual(len(msg.msgid or ""), 32)

    def test_sd_name_length_limit_is_inclusive(self) -> None:
        sd = "[{} {}=\"v\"]".format("i" * 32, "n" * 32)
        self.assertEqual(parse_syslog_message(HEADER + " " + sd).structured_data, sd)

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_syslog_message(EXAMPLE_3), parse_syslog_message(EXAMPLE_3))

    def test_result_is_immutable(self) -> None:
        msg = parse_syslog_message(EXAMPLE_1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            msg.hostname = "other"  # type: ignore[misc]


class TestParseSyslogMessageErrors(unittest.TestCase):
    def assert_invalid(self, line: str, fragment: str) -> None:
        with self.assertRaises(SyslogParseError) as ctx:
            parse_syslog_message(line)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))

    def test_non_string_input(self) -> None:
        for value in (b"<13>1 - - - - - -", None, 13):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError) as ctx:
                    parse_syslog_message(value)  # type: ignore[arg-type]
                self.assertIn("must be a str", str(ctx.exception))

    def test_empty_input(self) -> None:
        for line in ("", "\n", "\r\n"):
            with self.subTest(line=line):
                self.assert_invalid(line, "empty")

    def test_malformed_pri(self) -> None:
        for line in (
            "13>1 - - - - - -",
            "<>1 - - - - - -",
            "<013>1 - - - - - -",
            "<1a>1 - - - - - -",
            "<1234>1 - - - - - -",
            "<-1>1 - - - - - -",
            " <13>1 - - - - - -",
        ):
            with self.subTest(line=line):
                self.assert_invalid(line, "PRI")

    def test_pri_out_of_range(self) -> None:
        self.assert_invalid("<192>1 - - - - - -", "outside the range")

    def test_invalid_version(self) -> None:
        for line in ("<13> - - - - - -", "<13>0 - - - - - -", "<13>v1 - - - - - -",
                     "<13>01 - - - - - -", "<13>1000 - - - - - -"):
            with self.subTest(line=line):
                self.assert_invalid(line, "VERSION")

    def test_unsupported_version(self) -> None:
        self.assert_invalid("<13>2 - - - - - -", "unsupported VERSION 2")

    def test_truncated_header(self) -> None:
        cases = {
            "<13>1": "VERSION",
            "<13>1 -": "TIMESTAMP",
            "<13>1 - -": "HOSTNAME",
            "<13>1 - - -": "APP-NAME",
            "<13>1 - - - -": "PROCID",
            "<13>1 - - - - -": "MSGID",
        }
        for line, label in cases.items():
            with self.subTest(line=line):
                self.assert_invalid(line, label)

    def test_missing_structured_data(self) -> None:
        self.assert_invalid(HEADER + " ", "missing STRUCTURED-DATA")
        self.assert_invalid(HEADER + " hello", "missing STRUCTURED-DATA")

    def test_double_space_between_fields(self) -> None:
        self.assert_invalid("<13>1  - - - - - -", "TIMESTAMP is empty")
        self.assert_invalid("<13>1 - host  app - - -", "APP-NAME is empty")

    def test_field_length_limits_exceeded(self) -> None:
        cases = {
            "<13>1 - {} - - - -".format("h" * 256): "HOSTNAME exceeds 255",
            "<13>1 - - {} - - -".format("a" * 49): "APP-NAME exceeds 48",
            "<13>1 - - - {} - -".format("p" * 129): "PROCID exceeds 128",
            "<13>1 - - - - {} -".format("m" * 33): "MSGID exceeds 32",
        }
        for line, fragment in cases.items():
            with self.subTest(fragment=fragment):
                self.assert_invalid(line, fragment)

    def test_non_printable_header_field(self) -> None:
        self.assert_invalid("<13>1 - höst - - - -", "HOSTNAME contains")
        self.assert_invalid("<13>1 - host a\tpp - - -", "APP-NAME contains")

    def test_nil_structured_data_followed_by_text(self) -> None:
        self.assert_invalid(HEADER + " -x", "malformed STRUCTURED-DATA")

    def test_message_not_separated_from_structured_data(self) -> None:
        self.assert_invalid(HEADER + " [id]body", "expected SP between")

    def test_malformed_sd_elements(self) -> None:
        cases = {
            HEADER + " []": "invalid SD-ID",
            HEADER + " [id": "unterminated SD-ELEMENT",
            HEADER + ' [id a="1"': "unterminated SD-ELEMENT",
            HEADER + " [id ]": "invalid PARAM-NAME",
            HEADER + " [id a]": "expected '=\"'",
            HEADER + " [id a=1]": "expected '=\"'",
            HEADER + ' [id a="1]': "unescaped ']'",
            HEADER + ' [id a="1': "unterminated PARAM-VALUE",
            HEADER + ' [id a="1\\': "unterminated PARAM-VALUE",
            HEADER + ' [id a="1"x]': "expected SP or ']'",
            HEADER + ' [i"d]': "expected SP or ']'",
            HEADER + " [{}]".format("i" * 33): "SD-ID exceeds 32",
            HEADER + ' [id {}="v"]'.format("n" * 33): "PARAM-NAME exceeds 32",
        }
        for line, fragment in cases.items():
            with self.subTest(line=line):
                self.assert_invalid(line, fragment)


class TestParseTimestamp(unittest.TestCase):
    def test_nil_value(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_valid_timestamps(self) -> None:
        cases = {
            "1985-04-12T23:20:50.52Z": datetime(
                1985, 4, 12, 23, 20, 50, 520000, tzinfo=timezone.utc
            ),
            "1985-04-12T19:20:50.52-04:00": datetime(
                1985, 4, 12, 19, 20, 50, 520000,
                tzinfo=timezone(-timedelta(hours=4)),
            ),
            "2003-10-11T22:14:15.003Z": datetime(
                2003, 10, 11, 22, 14, 15, 3000, tzinfo=timezone.utc
            ),
            "2024-02-29T00:00:00+05:30": datetime(
                2024, 2, 29, tzinfo=timezone(timedelta(hours=5, minutes=30))
            ),
            "2024-01-01T00:00:00+00:00": datetime(2024, 1, 1, tzinfo=timezone.utc),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                parsed = parse_timestamp(text)
                self.assertEqual(parsed, expected)
                self.assertEqual(parsed.utcoffset(), expected.utcoffset())  # type: ignore[union-attr]

    def test_invalid_formats(self) -> None:
        for text in (
            "",
            "2003-10-11 22:14:15Z",
            "2003-10-11T22:14:15",
            "2003-10-11T22:14:15z",
            "2003-10-11T22:14:15.0000003Z",
            "2003-10-11T22:14:15.Z",
            "03-10-11T22:14:15Z",
            "2003-10-11T22:14:15+0700",
            "Oct 11 22:14:15",
        ):
            with self.subTest(text=text):
                with self.assertRaises(SyslogParseError):
                    parse_timestamp(text)

    def test_out_of_range_values(self) -> None:
        for text in (
            "2003-13-11T22:14:15Z",
            "2003-02-30T22:14:15Z",
            "2003-10-11T24:00:00Z",
            "2003-10-11T22:60:15Z",
            "2003-10-11T22:14:60Z",
            "2003-10-11T22:14:15+24:00",
            "2003-10-11T22:14:15-05:60",
        ):
            with self.subTest(text=text):
                with self.assertRaises(SyslogParseError):
                    parse_timestamp(text)

    def test_invalid_timestamp_in_message(self) -> None:
        with self.assertRaises(SyslogParseError) as ctx:
            parse_syslog_message("<13>1 yesterday host app - - -")
        self.assertIn("invalid TIMESTAMP", str(ctx.exception))


class TestSplitPriority(unittest.TestCase):
    def test_valid_values(self) -> None:
        self.assertEqual(split_priority(0), (0, 0))
        self.assertEqual(split_priority(13), (1, 5))
        self.assertEqual(split_priority(34), (4, 2))
        self.assertEqual(split_priority(191), (23, 7))

    def test_out_of_range(self) -> None:
        for value in (-1, 192, 1000):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError):
                    split_priority(value)

    def test_non_integer(self) -> None:
        for value in (True, 1.0, "13", None):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError):
                    split_priority(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
