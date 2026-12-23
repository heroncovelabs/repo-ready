import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_m23p1 import (
    FACILITY_NAMES,
    SEVERITY_NAMES,
    SyslogMessage,
    decode_priority,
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
RFC_EXAMPLE_2 = (
    "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
    "%% It's time to make the do-nuts."
)
RFC_EXAMPLE_3 = (
    "<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 "
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"] '
    + BOM
    + "An application event log entry..."
)
RFC_EXAMPLE_4 = (
    "<165>1 2003-10-11T22:14:15.003Z mymachine.example.com evntslog - ID47 "
    '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
    '[examplePriority@32473 class="high"]'
)


def header(rest: str = "- - - - - - msg", pri: str = "<13>1") -> str:
    return f"{pri} {rest}"


class TestRfcExamples(unittest.TestCase):
    def test_example_1(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_1)
        self.assertEqual(
            parsed,
            SyslogMessage(
                priority=34,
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
        self.assertEqual(parsed.facility_name, "auth")
        self.assertEqual(parsed.severity_name, "crit")

    def test_example_2_with_negative_offset_and_microseconds(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_2)
        self.assertEqual((parsed.facility, parsed.severity), (20, 5))
        self.assertEqual(parsed.facility_name, "local4")
        self.assertEqual(parsed.severity_name, "notice")
        self.assertEqual(
            parsed.timestamp,
            datetime(
                2003, 8, 24, 5, 14, 15, 3, tzinfo=timezone(timedelta(hours=-7))
            ),
        )
        self.assertEqual(parsed.hostname, "192.0.2.1")
        self.assertEqual(parsed.app_name, "myproc")
        self.assertEqual(parsed.procid, "8710")
        self.assertIsNone(parsed.msgid)
        self.assertIsNone(parsed.structured_data)
        self.assertEqual(parsed.message, "%% It's time to make the do-nuts.")

    def test_example_3_with_structured_data_and_message(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(
            parsed.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]',
        )
        self.assertEqual(parsed.app_name, "evntslog")
        self.assertEqual(parsed.message, "An application event log entry...")

    def test_example_4_multiple_sd_elements_without_message(self) -> None:
        parsed = parse_syslog_message(RFC_EXAMPLE_4)
        self.assertEqual(
            parsed.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]'
            '[examplePriority@32473 class="high"]',
        )
        self.assertEqual(parsed.message, "")

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(first, parse_syslog_message(RFC_EXAMPLE_3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.hostname = "other"  # type: ignore[misc]


class TestHeaderEdgeCases(unittest.TestCase):
    def test_all_nil_fields(self) -> None:
        parsed = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual(parsed.priority, 0)
        self.assertEqual((parsed.facility, parsed.severity), (0, 0))
        self.assertIsNone(parsed.timestamp)
        self.assertIsNone(parsed.hostname)
        self.assertIsNone(parsed.app_name)
        self.assertIsNone(parsed.procid)
        self.assertIsNone(parsed.msgid)
        self.assertIsNone(parsed.structured_data)
        self.assertEqual(parsed.message, "")

    def test_max_priority(self) -> None:
        parsed = parse_syslog_message(header(pri="<191>1"))
        self.assertEqual((parsed.facility, parsed.severity), (23, 7))
        self.assertEqual(parsed.facility_name, "local7")
        self.assertEqual(parsed.severity_name, "debug")

    def test_multi_digit_version(self) -> None:
        self.assertEqual(parse_syslog_message(header(pri="<13>12")).version, 12)

    def test_empty_message_after_space(self) -> None:
        self.assertEqual(parse_syslog_message("<13>1 - - - - - - ").message, "")

    def test_message_preserves_spaces_and_newlines(self) -> None:
        parsed = parse_syslog_message(header("- - - - - -  two  spaces\nline2\n"))
        self.assertEqual(parsed.message, " two  spaces\nline2\n")

    def test_only_leading_bom_is_removed(self) -> None:
        parsed = parse_syslog_message(header(f"- - - - - - {BOM}a{BOM}b"))
        self.assertEqual(parsed.message, f"a{BOM}b")

    def test_message_may_contain_brackets_and_unicode(self) -> None:
        parsed = parse_syslog_message(header("- - - - - - [not sd] café"))
        self.assertIsNone(parsed.structured_data)
        self.assertEqual(parsed.message, "[not sd] café")

    def test_field_length_limits_accepted(self) -> None:
        rest = f"- {'h' * 255} {'a' * 48} {'p' * 128} {'m' * 32} -"
        parsed = parse_syslog_message(header(rest))
        self.assertEqual(len(parsed.hostname or ""), 255)
        self.assertEqual(len(parsed.app_name or ""), 48)
        self.assertEqual(len(parsed.procid or ""), 128)
        self.assertEqual(len(parsed.msgid or ""), 32)


class TestStructuredData(unittest.TestCase):
    def sd(self, structured_data: str) -> str | None:
        return parse_syslog_message(header(f"- - - - - {structured_data} m")).structured_data

    def test_element_without_params(self) -> None:
        self.assertEqual(self.sd("[timeQuality]"), "[timeQuality]")

    def test_escaped_characters_in_param_value(self) -> None:
        value = r'[id@1 a="q\"uote" b="back\\slash" c="br\]acket"]'
        self.assertEqual(self.sd(value), value)

    def test_unescaped_bracket_and_space_inside_quotes(self) -> None:
        value = '[id@1 a="x ] y"]'
        self.assertEqual(self.sd(value), value)

    def test_empty_param_value(self) -> None:
        self.assertEqual(self.sd('[id a=""]'), '[id a=""]')

    def test_message_following_structured_data(self) -> None:
        parsed = parse_syslog_message(header('- - - - - [id a="1"] hello [x]'))
        self.assertEqual(parsed.message, "hello [x]")

    def test_malformed_structured_data(self) -> None:
        cases = [
            "[]",
            "[id",
            '[id a="1"',
            '[id a=1]',
            '[id a="1]',
            '[id  a="1"]',
            '[id a = "1"]',
            "[" + "x" * 33 + "]",
            '[id ' + "n" * 33 + '="1"]',
            "x",
            "",
        ]
        for structured_data in cases:
            with self.subTest(structured_data=structured_data):
                with self.assertRaisesRegex(ValueError, "STRUCTURED-DATA"):
                    parse_syslog_message(header(f"- - - - - {structured_data}"))

    def test_structured_data_must_be_followed_by_space(self) -> None:
        for structured_data in ("[id]msg", "-msg", "[a][b]x"):
            with self.subTest(structured_data=structured_data):
                with self.assertRaisesRegex(ValueError, "followed by a space"):
                    parse_syslog_message(header(f"- - - - - {structured_data}"))


class TestParseTimestamp(unittest.TestCase):
    def test_nil(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_utc_without_fraction(self) -> None:
        self.assertEqual(
            parse_timestamp("1985-04-12T23:20:50Z"),
            datetime(1985, 4, 12, 23, 20, 50, tzinfo=timezone.utc),
        )

    def test_fraction_is_scaled_to_microseconds(self) -> None:
        cases = {"5": 500000, "52": 520000, "000003": 3, "123456": 123456}
        for fraction, micros in cases.items():
            with self.subTest(fraction=fraction):
                parsed = parse_timestamp(f"1985-04-12T23:20:50.{fraction}Z")
                self.assertEqual(parsed and parsed.microsecond, micros)

    def test_positive_and_negative_offsets(self) -> None:
        cases = {
            "+05:30": timedelta(hours=5, minutes=30),
            "-04:15": -timedelta(hours=4, minutes=15),
            "+00:00": timedelta(0),
            "-23:59": -timedelta(hours=23, minutes=59),
        }
        for offset, delta in cases.items():
            with self.subTest(offset=offset):
                parsed = parse_timestamp(f"2003-10-11T22:14:15{offset}")
                self.assertIsNotNone(parsed)
                assert parsed is not None
                self.assertEqual(parsed.utcoffset(), delta)

    def test_leap_day(self) -> None:
        self.assertEqual(
            parse_timestamp("2024-02-29T00:00:00Z"),
            datetime(2024, 2, 29, tzinfo=timezone.utc),
        )

    def test_invalid_timestamps(self) -> None:
        cases = [
            "",
            "2003-10-11 22:14:15Z",
            "2003-10-11t22:14:15Z",
            "2003-10-11T22:14:15z",
            "2003-10-11T22:14:15",
            "2003-10-11T22:14:15.Z",
            "2003-10-11T22:14:15.1234567Z",
            "2003-10-11T22:14Z",
            "03-10-11T22:14:15Z",
            "2003-13-11T22:14:15Z",
            "2023-02-29T22:14:15Z",
            "2003-10-11T24:00:00Z",
            "2003-10-11T22:60:15Z",
            "2003-10-11T22:14:60Z",
            "2003-10-11T22:14:15+24:00",
            "2003-10-11T22:14:15+05:60",
            "2003-10-11T22:14:15+0530",
            "٢003-10-11T22:14:15Z",
        ]
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "invalid TIMESTAMP"):
                    parse_timestamp(value)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_timestamp(None)  # type: ignore[arg-type]

    def test_invalid_timestamp_in_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid TIMESTAMP"):
            parse_syslog_message(header("yesterday - - - - -"))


class TestDecodePriority(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(decode_priority(0), (0, 0))
        self.assertEqual(decode_priority(13), (1, 5))
        self.assertEqual(decode_priority(191), (23, 7))

    def test_out_of_range(self) -> None:
        for value in (-1, 192, 999):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "PRI must be between"):
                    decode_priority(value)

    def test_rejects_non_int(self) -> None:
        for value in ("13", 13.0, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    decode_priority(value)  # type: ignore[arg-type]

    def test_name_tables_cover_all_values(self) -> None:
        self.assertEqual(len(FACILITY_NAMES), 24)
        self.assertEqual(len(SEVERITY_NAMES), 8)


class TestInvalidMessages(unittest.TestCase):
    def test_rejects_non_string(self) -> None:
        for value in (None, b"<13>1 - - - - - -", 13):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_syslog_message(value)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_syslog_message("")

    def test_malformed_pri_or_version(self) -> None:
        cases = [
            "13>1 - - - - - -",
            "<>1 - - - - - -",
            "<1234>1 - - - - - -",
            "<ab>1 - - - - - -",
            "<13> - - - - - -",
            "<13>0 - - - - - -",
            "<13>01 - - - - - -",
            "<13>1234 - - - - - -",
            "<13>1- - - - - -",
            " <13>1 - - - - - -",
            "<13>١ - - - - - -",
            "Oct 11 22:14:15 mymachine su: 'su root' failed",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "<PRI>VERSION"):
                    parse_syslog_message(text)

    def test_priority_out_of_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "PRI must be between"):
            parse_syslog_message(header(pri="<192>1"))

    def test_truncated_header(self) -> None:
        for rest in ("-", "- - - -", "- - - - -"):
            with self.subTest(rest=rest):
                with self.assertRaisesRegex(ValueError, "truncated"):
                    parse_syslog_message(header(rest))

    def test_field_too_long(self) -> None:
        cases = {
            "HOSTNAME": f"- {'h' * 256} - - - -",
            "APP-NAME": f"- - {'a' * 49} - - -",
            "PROCID": f"- - - {'p' * 129} - -",
            "MSGID": f"- - - - {'m' * 33} -",
        }
        for name, rest in cases.items():
            with self.subTest(field=name):
                with self.assertRaisesRegex(ValueError, f"{name} must be 1 to"):
                    parse_syslog_message(header(rest))

    def test_empty_field_from_double_space(self) -> None:
        with self.assertRaisesRegex(ValueError, "HOSTNAME must be 1 to"):
            parse_syslog_message(header("-  app - - -"))

    def test_non_ascii_or_control_characters_in_field(self) -> None:
        cases = {
            "HOSTNAME": "- høst - - - -",
            "APP-NAME": "- - app\tname - - -",
            "PROCID": "- - - p\x7f - -",
            "MSGID": "- - - - id\x00 -",
        }
        for name, rest in cases.items():
            with self.subTest(field=name):
                with self.assertRaisesRegex(ValueError, f"{name} must contain only"):
                    parse_syslog_message(header(rest))


if __name__ == "__main__":
    unittest.main()
