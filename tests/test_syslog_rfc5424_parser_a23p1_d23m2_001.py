import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_a23p1_d23m2_001 import (
    SyslogMessage,
    SyslogParseError,
    decode_priority,
    parse_syslog_message,
    parse_timestamp,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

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
    def test_rfc_example_with_bom_message(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_1)
        self.assertEqual(
            parsed,
            SyslogMessage(
                facility=4,
                severity=2,
                version=1,
                timestamp=datetime(
                    2003, 10, 11, 22, 14, 15, 3000, tzinfo=timezone.utc
                ),
                hostname="mymachine.example.com",
                app_name="su",
                procid=None,
                msgid="ID47",
                structured_data=None,
                message="'su root' failed for lonvick on /dev/pts/8",
            ),
        )
        self.assertEqual(parsed.priority, 34)
        self.assertEqual(parsed.facility_name, "auth")
        self.assertEqual(parsed.severity_name, "crit")

    def test_all_nil_header_without_message(self) -> None:
        parsed = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual(
            parsed,
            SyslogMessage(0, 0, 1, None, None, None, None, None, None, None),
        )
        self.assertEqual(parsed.facility_name, "kern")
        self.assertEqual(parsed.severity_name, "emerg")

    def test_offset_timestamp_and_procid(self) -> None:
        parsed = parse_syslog_message(
            "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
            "%% It's time to make the do-nuts."
        )
        self.assertEqual(parsed.facility, 20)
        self.assertEqual(parsed.severity, 5)
        self.assertEqual(parsed.facility_name, "local4")
        self.assertEqual(parsed.severity_name, "notice")
        self.assertEqual(
            parsed.timestamp,
            datetime(
                2003, 8, 24, 5, 14, 15, 3,
                tzinfo=timezone(timedelta(hours=-7)),
            ),
        )
        self.assertEqual(parsed.hostname, "192.0.2.1")
        self.assertEqual(parsed.app_name, "myproc")
        self.assertEqual(parsed.procid, "8710")
        self.assertIsNone(parsed.msgid)
        self.assertEqual(parsed.message, "%% It's time to make the do-nuts.")

    def test_structured_data_and_message(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(
            parsed.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" '
            'eventID="1011"]',
        )
        self.assertEqual(parsed.message, "An application event log entry...")
        self.assertEqual(parsed.priority, 165)

    def test_multiple_sd_elements_without_message(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_4)
        self.assertTrue(parsed.structured_data.endswith('class="high"]'))
        self.assertTrue(parsed.structured_data.startswith("[exampleSDID"))
        self.assertIsNone(parsed.message)

    def test_escaped_characters_in_param_value(self) -> None:
        sd = r'[id@1 a="x\"y" b="back\\slash" c="close\]br"]'
        parsed = parse_syslog_message(f"<13>1 - h app - - {sd} tail")
        self.assertEqual(parsed.structured_data, sd)
        self.assertEqual(parsed.message, "tail")

    def test_sd_element_without_params(self) -> None:
        parsed = parse_syslog_message("<13>1 - h app - - [origin] m")
        self.assertEqual(parsed.structured_data, "[origin]")
        self.assertEqual(parsed.message, "m")

    def test_space_ends_structured_data(self) -> None:
        parsed = parse_syslog_message('<13>1 - - - - - [id a="v"] [id2]')
        self.assertEqual(parsed.structured_data, '[id a="v"]')
        self.assertEqual(parsed.message, "[id2]")

    def test_empty_message_after_space(self) -> None:
        self.assertEqual(parse_syslog_message("<13>1 - - - - - - ").message, "")

    def test_message_preserves_spaces_and_newlines(self) -> None:
        parsed = parse_syslog_message("<13>1 - - - - - -   a  b\n")
        self.assertEqual(parsed.message, "  a  b\n")

    def test_only_leading_bom_is_stripped(self) -> None:
        parsed = parse_syslog_message(f"<13>1 - - - - - - {BOM}x{BOM}")
        self.assertEqual(parsed.message, f"x{BOM}")

    def test_max_prival_and_version(self) -> None:
        parsed = parse_syslog_message("<191>999 - - - - - -")
        self.assertEqual((parsed.facility, parsed.severity), (23, 7))
        self.assertEqual(parsed.facility_name, "local7")
        self.assertEqual(parsed.severity_name, "debug")
        self.assertEqual(parsed.version, 999)

    def test_field_length_limits_accepted(self) -> None:
        parsed = parse_syslog_message(
            f"<13>1 - {'h' * 255} {'a' * 48} {'p' * 128} {'m' * 32} -"
        )
        self.assertEqual(len(parsed.hostname), 255)
        self.assertEqual(len(parsed.app_name), 48)
        self.assertEqual(len(parsed.procid), 128)
        self.assertEqual(len(parsed.msgid), 32)

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(first, parse_syslog_message(RFC_EXAMPLE_3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.hostname = "other"  # type: ignore[misc]


class TestParseSyslogMessageErrors(unittest.TestCase):
    def assert_rejected(self, line: str, fragment: str) -> None:
        with self.assertRaises(SyslogParseError) as ctx:
            parse_syslog_message(line)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (b"<13>1 - - - - - -", None, 13):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_syslog_message(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))

    def test_malformed_header(self) -> None:
        cases = [
            "",
            "13>1 - - - - - -",
            "<13 1 - - - - - -",
            "<>1 - - - - - -",
            "<013>1 - - - - - -",
            "<1000>1 - - - - - -",
            "<a>1 - - - - - -",
            "<13>0 - - - - - -",
            "<13>01 - - - - - -",
            "<13>1000 - - - - - -",
            "<13> - - - - - -",
            "<13>1",
            "<13>1- - - - - -",
        ]
        for line in cases:
            with self.subTest(line=line):
                self.assert_rejected(line, "<PRI>VERSION")

    def test_prival_out_of_range(self) -> None:
        self.assert_rejected("<192>1 - - - - - -", "outside 0..191")

    def test_truncated_header(self) -> None:
        cases = {
            "<13>1 -": "message ends after timestamp",
            "<13>1 - host": "message ends after hostname",
            "<13>1 - host app": "message ends after app-name",
            "<13>1 - host app 1": "message ends after procid",
            "<13>1 - host app 1 ID": "message ends after msgid",
        }
        for line, fragment in cases.items():
            with self.subTest(line=line):
                self.assert_rejected(line, fragment)

    def test_missing_structured_data(self) -> None:
        self.assert_rejected("<13>1 - - - - - ", "structured data must be")

    def test_double_space_makes_empty_field(self) -> None:
        self.assert_rejected("<13>1 -  - - - - -", "hostname is empty")
        self.assert_rejected("<13>1  - - - - - -", "timestamp is empty")

    def test_field_too_long(self) -> None:
        cases = {
            f"<13>1 - {'h' * 256} - - - -": "hostname exceeds 255",
            f"<13>1 - - {'a' * 49} - - -": "app-name exceeds 48",
            f"<13>1 - - - {'p' * 129} - -": "procid exceeds 128",
            f"<13>1 - - - - {'m' * 33} -": "msgid exceeds 32",
        }
        for line, fragment in cases.items():
            with self.subTest(fragment=fragment):
                self.assert_rejected(line, fragment)

    def test_non_printable_field(self) -> None:
        self.assert_rejected("<13>1 - h\tost - - - -", "hostname must be")
        self.assert_rejected("<13>1 - - appé - - -", "app-name must be")

    def test_bad_timestamp_propagates(self) -> None:
        self.assert_rejected("<13>1 yesterday - - - - -", "malformed timestamp")

    def test_malformed_structured_data(self) -> None:
        cases = {
            "x": "must be '-' or start with '['",
            "-x": "must be '-' or start with '['",
            "[]": "SD-ID must be",
            f"[{'i' * 33}]": "SD-ID must be",
            "[id": "unterminated SD-ELEMENT",
            "[id a]": "SD-PARAM must be",
            "[id a=1]": "SD-PARAM must be",
            '[id ="v"]': "PARAM-NAME must be",
            '[id a="v]': "unescaped ']'",
            '[id a="v': "unterminated PARAM-VALUE",
            '[id a="v\\': "unterminated PARAM-VALUE",
            '[id a="v"x]': "unterminated SD-ELEMENT",
        }
        for sd, fragment in cases.items():
            with self.subTest(sd=sd):
                self.assert_rejected(f"<13>1 - - - - - {sd}", fragment)

    def test_structured_data_must_be_followed_by_space(self) -> None:
        self.assert_rejected(
            "<13>1 - - - - - [id]msg", "must be followed by a space"
        )


class TestParseTimestamp(unittest.TestCase):
    def test_nil(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_valid_timestamps(self) -> None:
        cases = {
            "1985-04-12T23:20:50.52Z": datetime(
                1985, 4, 12, 23, 20, 50, 520000, tzinfo=timezone.utc
            ),
            "1985-04-12T19:20:50.52-04:00": datetime(
                1985, 4, 12, 19, 20, 50, 520000,
                tzinfo=timezone(timedelta(hours=-4)),
            ),
            "2003-10-11T22:14:15Z": datetime(
                2003, 10, 11, 22, 14, 15, tzinfo=timezone.utc
            ),
            "2024-02-29T00:00:00.123456+05:30": datetime(
                2024, 2, 29, 0, 0, 0, 123456,
                tzinfo=timezone(timedelta(hours=5, minutes=30)),
            ),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = parse_timestamp(text)
                self.assertEqual(result, expected)
                self.assertEqual(result.utcoffset(), expected.utcoffset())

    def test_malformed_timestamps(self) -> None:
        cases = [
            "",
            "2003-10-11 22:14:15Z",
            "2003-10-11t22:14:15Z",
            "2003-10-11T22:14:15",
            "2003-10-11T22:14:15z",
            "2003-10-11T22:14:15.1234567Z",
            "2003-10-11T22:14:15.Z",
            "03-10-11T22:14:15Z",
            "2003-10-11T22:14:15+0700",
            "2003-10-11T22:14:15Z ",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyslogParseError, "malformed"):
                    parse_timestamp(text)

    def test_out_of_range_values(self) -> None:
        cases = [
            "2003-13-11T22:14:15Z",
            "2003-02-30T22:14:15Z",
            "2023-02-29T22:14:15Z",
            "2003-10-11T24:14:15Z",
            "2003-10-11T22:60:15Z",
            "2003-10-11T23:59:60Z",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyslogParseError, "invalid"):
                    parse_timestamp(text)

    def test_out_of_range_offset(self) -> None:
        for text in ("2003-10-11T22:14:15+24:00", "2003-10-11T22:14:15-01:60"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyslogParseError, "offset"):
                    parse_timestamp(text)


class TestDecodePriority(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(decode_priority(0), (0, 0))
        self.assertEqual(decode_priority(13), (1, 5))
        self.assertEqual(decode_priority(191), (23, 7))

    def test_out_of_range(self) -> None:
        for value in (-1, 192):
            with self.subTest(value=value):
                with self.assertRaises(SyslogParseError):
                    decode_priority(value)

    def test_wrong_type(self) -> None:
        for value in (True, 1.0, "13"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    decode_priority(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
