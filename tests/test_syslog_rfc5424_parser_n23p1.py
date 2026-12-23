import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_n23p1 import (
    SyslogMessage,
    SyslogParseError,
    parse_pri,
    parse_syslog_message,
    parse_timestamp,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# Examples from RFC 5424 section 6.5.
RFC_EXAMPLE_1 = (
    "<34>1 2003-10-11T22:14:15.003Z mymachine.example.com su - ID47 - "
    + BOM
    + "'su root' failed for lonvick on /dev/pts/8"
)
RFC_EXAMPLE_3 = (
    '<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 '
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"] '
    + BOM
    + "An application event log entry..."
)
RFC_EXAMPLE_4 = (
    '<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 '
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
    '[examplePriority@32473 class="high"]'
)


class TestParseSyslogMessage(unittest.TestCase):
    def test_rfc_example_with_message_and_bom(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_1)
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
        self.assertEqual(msg.facility_name, "auth")
        self.assertEqual(msg.severity_name, "crit")

    def test_rfc_example_with_offset_timestamp(self) -> None:
        msg = parse_syslog_message(
            "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
            "%% It's time to make the do-nuts."
        )
        self.assertEqual((msg.facility, msg.severity), (20, 5))
        self.assertEqual(msg.facility_name, "local4")
        self.assertEqual(msg.severity_name, "notice")
        self.assertEqual(
            msg.timestamp,
            datetime(
                2003, 8, 24, 5, 14, 15, 3, tzinfo=timezone(timedelta(hours=-7))
            ),
        )
        self.assertEqual(msg.hostname, "192.0.2.1")
        self.assertEqual(msg.app_name, "myproc")
        self.assertEqual(msg.procid, "8710")
        self.assertIsNone(msg.msgid)
        self.assertEqual(msg.message, "%% It's time to make the do-nuts.")

    def test_structured_data_with_message(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]',
        )
        self.assertEqual(msg.message, "An application event log entry...")

    def test_multiple_sd_elements_without_message(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_4)
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
            '[examplePriority@32473 class="high"]',
        )
        self.assertIsNone(msg.message)

    def test_all_nil_values(self) -> None:
        msg = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual(
            msg,
            SyslogMessage(0, 0, 1, None, None, None, None, None, None, None),
        )
        self.assertEqual(msg.facility_name, "kern")
        self.assertEqual(msg.severity_name, "emerg")

    def test_max_pri_and_multi_digit_version(self) -> None:
        msg = parse_syslog_message("<191>999 - host app - - -")
        self.assertEqual((msg.facility, msg.severity, msg.version), (23, 7, 999))
        self.assertEqual(msg.facility_name, "local7")
        self.assertEqual(msg.severity_name, "debug")

    def test_empty_message_after_space(self) -> None:
        self.assertEqual(parse_syslog_message("<13>1 - h a - - - ").message, "")

    def test_message_preserves_inner_and_trailing_spaces(self) -> None:
        msg = parse_syslog_message("<13>1 - h a - - -  two  spaces ")
        self.assertEqual(msg.message, " two  spaces ")

    def test_trailing_newline_is_ignored(self) -> None:
        self.assertEqual(parse_syslog_message("<13>1 - h a - - - hi\n").message, "hi")
        self.assertEqual(
            parse_syslog_message("<13>1 - h a - - - hi\r\n").message, "hi"
        )

    def test_escaped_characters_in_param_value(self) -> None:
        sd = r'[id@1 a="x\]y" b="q\"r" c="s\\"]'
        msg = parse_syslog_message(f"<13>1 - h a - - {sd} after")
        self.assertEqual(msg.structured_data, sd)
        self.assertEqual(msg.message, "after")

    def test_sd_element_without_params_and_empty_value(self) -> None:
        msg = parse_syslog_message('<13>1 - h a - - [origin][meta x=""]')
        self.assertEqual(msg.structured_data, '[origin][meta x=""]')

    def test_bom_only_stripped_at_start(self) -> None:
        msg = parse_syslog_message(f"<13>1 - h a - - - a{BOM}b")
        self.assertEqual(msg.message, f"a{BOM}b")

    def test_unicode_message(self) -> None:
        msg = parse_syslog_message("<13>1 - h a - - - café ✓")
        self.assertEqual(msg.message, "café ✓")

    def test_field_length_limits_accepted(self) -> None:
        msg = parse_syslog_message(
            f"<13>1 - {'h' * 255} {'a' * 48} {'p' * 128} {'m' * 32} -"
        )
        self.assertEqual(len(msg.hostname or ""), 255)
        self.assertEqual(len(msg.app_name or ""), 48)
        self.assertEqual(len(msg.procid or ""), 128)
        self.assertEqual(len(msg.msgid or ""), 32)

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(first, parse_syslog_message(RFC_EXAMPLE_3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.hostname = "other"  # type: ignore[misc]


class TestParseSyslogMessageErrors(unittest.TestCase):
    def assert_invalid(self, line: str) -> None:
        with self.assertRaises(SyslogParseError, msg=repr(line)):
            parse_syslog_message(line)

    def test_non_string_input(self) -> None:
        for value in (b"<13>1 - - - - - -", None, 13):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_syslog_message(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))

    def test_invalid_pri_and_version(self) -> None:
        for line in (
            "",
            "hello",
            "13>1 - - - - - -",
            "<>1 - - - - - -",
            "<1000>1 - - - - - -",
            "<192>1 - - - - - -",
            "<a>1 - - - - - -",
            "<13 - - - - - -",
            "<13> - - - - - -",
            "<13>0 - - - - - -",
            "<13>01 - - - - - -",
            "<13>1000 - - - - - -",
            "<13>x - - - - - -",
        ):
            with self.subTest(line=line):
                self.assert_invalid(line)

    def test_missing_or_empty_header_fields(self) -> None:
        for line in (
            "<13>1",
            "<13>1 -",
            "<13>1 - h",
            "<13>1 - h a",
            "<13>1 - h a -",
            "<13>1 - h a - -",
            "<13>1 - h a - - ",
            "<13>1  h a - - -",
            "<13>1 - h  a - - -",
            "<13>1\t- h a - - -",
        ):
            with self.subTest(line=line):
                self.assert_invalid(line)

    def test_field_length_limits_exceeded(self) -> None:
        for line in (
            f"<13>1 - {'h' * 256} a - - -",
            f"<13>1 - h {'a' * 49} - - -",
            f"<13>1 - h a {'p' * 129} - -",
            f"<13>1 - h a - {'m' * 33} -",
        ):
            with self.subTest(length=len(line)):
                self.assert_invalid(line)

    def test_non_ascii_or_control_in_header(self) -> None:
        for line in (
            "<13>1 - hé a - - -",
            "<13>1 - h a\x01 - - -",
            "<13>1 - h a - ID\x7f -",
        ):
            with self.subTest(line=line):
                self.assert_invalid(line)

    def test_invalid_timestamp_in_message(self) -> None:
        self.assert_invalid("<13>1 2003-10-11 h a - - -")

    def test_invalid_structured_data(self) -> None:
        for sd in (
            "x",
            "--",
            "-x",
            "[",
            "[]",
            "[id",
            "[id ]",
            "[id a]",
            "[id a=1]",
            '[id a="1"',
            '[id a="1]',
            '[id a="x]y"]',
            '[id a="1"b="2"]',
            '[id=x a="1"]',
            '[id a="1"]x',
            f"[{'i' * 33}]",
            '[id a="trail\\',
        ):
            with self.subTest(sd=sd):
                self.assert_invalid(f"<13>1 - h a - - {sd}")


class TestParseTimestamp(unittest.TestCase):
    def test_nil_value(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_valid_timestamps(self) -> None:
        cases = {
            "1985-04-12T23:20:50.52Z": datetime(
                1985, 4, 12, 23, 20, 50, 520000, tzinfo=timezone.utc
            ),
            "1985-04-12T19:20:50.52-04:00": datetime(
                1985, 4, 12, 19, 20, 50, 520000, tzinfo=timezone(timedelta(hours=-4))
            ),
            "2003-10-11T22:14:15Z": datetime(
                2003, 10, 11, 22, 14, 15, tzinfo=timezone.utc
            ),
            "2024-02-29T00:00:00.123456+05:30": datetime(
                2024,
                2,
                29,
                0,
                0,
                0,
                123456,
                tzinfo=timezone(timedelta(hours=5, minutes=30)),
            ),
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                result = parse_timestamp(value)
                assert result is not None
                self.assertEqual(result, expected)
                self.assertEqual(result.utcoffset(), expected.utcoffset())

    def test_invalid_timestamps(self) -> None:
        for value in (
            "",
            "2003-10-11",
            "2003-10-11T22:14:15",
            "2003-10-11 22:14:15Z",
            "2003-10-11t22:14:15Z",
            "2003-10-11T22:14:15z",
            "2003-10-11T22:14:15.Z",
            "2003-10-11T22:14:15.1234567Z",
            "2003-10-11T22:14:15+0700",
            "2003-10-11T22:14:15+24:00",
            "2003-10-11T22:14:15+07:60",
            "2003-13-11T22:14:15Z",
            "2023-02-29T22:14:15Z",
            "2003-10-11T24:00:00Z",
            "2003-10-11T22:14:60Z",
            "03-10-11T22:14:15Z",
        ):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError):
                    parse_timestamp(value)


class TestParsePri(unittest.TestCase):
    def test_split(self) -> None:
        self.assertEqual(parse_pri(0), (0, 0))
        self.assertEqual(parse_pri(34), (4, 2))
        self.assertEqual(parse_pri(165), (20, 5))
        self.assertEqual(parse_pri(191), (23, 7))

    def test_out_of_range(self) -> None:
        for value in (-1, 192, 1000):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError):
                    parse_pri(value)

    def test_wrong_type(self) -> None:
        for value in (True, "13", 13.0, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_pri(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
