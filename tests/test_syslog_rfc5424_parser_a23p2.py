import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_a23p2 import (
    StructuredDataElement,
    SyslogMessage,
    SyslogParseError,
    parse_syslog_message,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# Examples from RFC 5424 section 6.5.
RFC_EXAMPLE_1 = (
    "<34>1 2003-10-11T22:14:15.003Z mymachine.example.com su - ID47 - "
    + BOM
    + "'su root' failed for lonvick on /dev/pts/8"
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


def header(rest: str = "- hello", **fields: str) -> str:
    values = {
        "pri": "<14>",
        "version": "1",
        "timestamp": "2024-01-02T03:04:05Z",
        "hostname": "host",
        "app_name": "app",
        "procid": "123",
        "msgid": "ID1",
    }
    values.update(fields)
    return (
        "{pri}{version} {timestamp} {hostname} {app_name} {procid} {msgid} ".format(
            **values
        )
        + rest
    )


class TestHappyPaths(unittest.TestCase):
    def test_rfc_example_without_structured_data(self) -> None:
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
                structured_data=(),
                message="'su root' failed for lonvick on /dev/pts/8",
            ),
        )
        self.assertEqual(msg.facility_name, "auth")
        self.assertEqual(msg.severity_name, "crit")

    def test_rfc_example_with_offset_and_no_bom(self) -> None:
        msg = parse_syslog_message(
            "<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - - "
            "%% It's time to make the do-nuts."
        )
        self.assertEqual((msg.facility, msg.severity), (20, 5))
        self.assertEqual((msg.facility_name, msg.severity_name), ("local4", "notice"))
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

    def test_rfc_example_with_structured_data_and_message(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(
            msg.structured_data,
            (
                StructuredDataElement(
                    "exampleSDID@32473",
                    (("iut", "3"), ("eventSource", "Application"), ("eventID", "1011")),
                ),
            ),
        )
        self.assertEqual(msg.message, "An application event log entry...")

    def test_rfc_example_with_multiple_elements_and_no_message(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_4)
        self.assertEqual(
            [element.sd_id for element in msg.structured_data],
            ["exampleSDID@32473", "examplePriority@32473"],
        )
        self.assertEqual(msg.structured_data[1].params, (("class", "high"),))
        self.assertEqual(msg.message, "")

    def test_all_nil_fields(self) -> None:
        msg = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual((msg.facility, msg.severity, msg.version), (0, 0, 1))
        self.assertIsNone(msg.timestamp)
        self.assertIsNone(msg.hostname)
        self.assertIsNone(msg.app_name)
        self.assertIsNone(msg.procid)
        self.assertIsNone(msg.msgid)
        self.assertEqual(msg.structured_data, ())
        self.assertEqual(msg.message, "")

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(first, parse_syslog_message(RFC_EXAMPLE_3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.message = "changed"  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_pri_boundaries(self) -> None:
        msg = parse_syslog_message(header(pri="<191>"))
        self.assertEqual((msg.facility, msg.severity), (23, 7))
        self.assertEqual((msg.facility_name, msg.severity_name), ("local7", "debug"))
        self.assertEqual(parse_syslog_message(header(pri="<8>")).facility, 1)

    def test_multi_digit_version(self) -> None:
        self.assertEqual(parse_syslog_message(header(version="123")).version, 123)

    def test_message_keeps_spaces_and_inner_bom(self) -> None:
        msg = parse_syslog_message(header(rest="-  two  spaces " + BOM + "x"))
        self.assertEqual(msg.message, " two  spaces " + BOM + "x")

    def test_space_without_message_gives_empty_message(self) -> None:
        self.assertEqual(parse_syslog_message(header(rest="- ")).message, "")

    def test_message_may_contain_non_ascii_and_brackets(self) -> None:
        msg = parse_syslog_message(header(rest='- café [x="y"]'))
        self.assertEqual(msg.message, 'café [x="y"]')
        self.assertEqual(msg.structured_data, ())

    def test_trailing_line_endings_are_ignored(self) -> None:
        self.assertEqual(parse_syslog_message(header() + "\n").message, "hello")
        self.assertEqual(parse_syslog_message(header() + "\r\n").message, "hello")

    def test_timestamp_offsets_and_fractions(self) -> None:
        msg = parse_syslog_message(header(timestamp="2024-02-29T23:59:59.5+05:30"))
        self.assertEqual(
            msg.timestamp,
            datetime(
                2024, 2, 29, 23, 59, 59, 500000,
                tzinfo=timezone(timedelta(hours=5, minutes=30)),
            ),
        )
        msg = parse_syslog_message(header(timestamp="2024-01-02T03:04:05-00:00"))
        self.assertEqual(msg.timestamp, datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc))

    def test_param_value_escapes(self) -> None:
        msg = parse_syslog_message(header(rest=r'[id a="q\"b\\c\]d\ne" b=""] m'))
        self.assertEqual(
            msg.structured_data,
            (StructuredDataElement("id", (("a", 'q"b\\c]d\\ne'), ("b", ""))),),
        )
        self.assertEqual(msg.message, "m")

    def test_param_value_may_contain_spaces_and_unicode(self) -> None:
        msg = parse_syslog_message(header(rest='[id k="a ] b ü"]'))
        self.assertEqual(msg.structured_data[0].params, (("k", "a ] b ü"),))

    def test_element_without_params_and_repeated_param_names(self) -> None:
        msg = parse_syslog_message(header(rest='[a][b x="1" x="2"]'))
        self.assertEqual(
            msg.structured_data,
            (
                StructuredDataElement("a", ()),
                StructuredDataElement("b", (("x", "1"), ("x", "2"))),
            ),
        )

    def test_maximum_field_lengths_are_accepted(self) -> None:
        msg = parse_syslog_message(
            header(
                hostname="h" * 255,
                app_name="a" * 48,
                procid="p" * 128,
                msgid="m" * 32,
                rest="[" + "s" * 32 + "]",
            )
        )
        self.assertEqual(len(msg.hostname or ""), 255)
        self.assertEqual(len(msg.app_name or ""), 48)
        self.assertEqual(len(msg.procid or ""), 128)
        self.assertEqual(len(msg.msgid or ""), 32)
        self.assertEqual(msg.structured_data[0].sd_id, "s" * 32)


class TestErrors(unittest.TestCase):
    def assert_invalid(self, line: str, fragment: str) -> None:
        with self.assertRaises(SyslogParseError) as ctx:
            parse_syslog_message(line)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_syslog_message(b"<14>1 - - - - - -")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_syslog_message(None)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))

    def test_malformed_pri(self) -> None:
        for line in ("", "14>1 - - - - - -", "<>1 - - - - - -", "<1234>1 - - - - - -",
                     "<a>1 - - - - - -", " <14>1 - - - - - -"):
            with self.subTest(line=line):
                self.assert_invalid(line, "PRI")

    def test_pri_out_of_range(self) -> None:
        self.assert_invalid(header(pri="<192>"), "exceeds 191")

    def test_truncated_header(self) -> None:
        self.assert_invalid("<14>1 - - - - -", "truncated header")
        self.assert_invalid("<14>1", "truncated header")

    def test_invalid_version(self) -> None:
        for version in ("0", "01", "1000", "v1", ""):
            with self.subTest(version=version):
                self.assert_invalid(header(version=version), "VERSION")

    def test_malformed_timestamp(self) -> None:
        for timestamp in (
            "2024-01-02 03:04:05Z",
            "2024-01-02T03:04:05",
            "2024-01-02T03:04:05.1234567Z",
            "2024-01-02t03:04:05Z",
            "24-01-02T03:04:05Z",
            "Oct 11 22:14:15",
        ):
            with self.subTest(timestamp=timestamp):
                self.assert_invalid(header(timestamp=timestamp), "TIMESTAMP")

    def test_impossible_timestamp_values(self) -> None:
        for timestamp in (
            "2023-02-29T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:00:60Z",
            "2024-01-01T00:00:00+24:00",
            "2024-01-01T00:00:00+01:60",
        ):
            with self.subTest(timestamp=timestamp):
                self.assert_invalid(header(timestamp=timestamp), "TIMESTAMP")

    def test_header_fields_must_be_printable_ascii(self) -> None:
        self.assert_invalid(header(hostname="höst"), "HOSTNAME")
        self.assert_invalid(header(app_name="a\tb"), "APP-NAME")
        self.assert_invalid(header(procid="\x7f"), "PROCID")

    def test_empty_header_field_from_double_space(self) -> None:
        self.assert_invalid("<14>1 - host  app - - -", "APP-NAME")

    def test_header_fields_too_long(self) -> None:
        self.assert_invalid(header(hostname="h" * 256), "HOSTNAME longer")
        self.assert_invalid(header(app_name="a" * 49), "APP-NAME longer")
        self.assert_invalid(header(procid="p" * 129), "PROCID longer")
        self.assert_invalid(header(msgid="m" * 33), "MSGID longer")

    def test_missing_structured_data(self) -> None:
        self.assert_invalid(header(rest="hello"), "missing STRUCTURED-DATA")
        self.assert_invalid(header(rest=""), "missing STRUCTURED-DATA")

    def test_no_space_after_structured_data(self) -> None:
        self.assert_invalid(header(rest="-hello"), "expected space")
        self.assert_invalid(header(rest="[a]hello"), "expected space")

    def test_malformed_sd_elements(self) -> None:
        cases = {
            "[]": "SD-ID",
            "[ a]": "SD-ID",
            '[a b="1"': "unterminated SD-ELEMENT",
            "[a": "unterminated SD-ELEMENT",
            '[a b="1]': "unterminated PARAM-VALUE",
            '[a b=1]': "PARAM-NAME",
            '[a ="1"]': "PARAM-NAME",
            '[a  b="1"]': "PARAM-NAME",
            '[a b="1"x]': "malformed SD-ELEMENT",
            '[a"b]': "malformed SD-ELEMENT",
            "[é]": "SD-ID",
            "[" + "s" * 33 + "]": "SD-ID longer",
            '[a ' + "p" * 33 + '="1"]': "PARAM-NAME longer",
        }
        for rest, fragment in cases.items():
            with self.subTest(rest=rest):
                self.assert_invalid(header(rest=rest), fragment)

    def test_duplicate_sd_id(self) -> None:
        self.assert_invalid(header(rest='[a x="1"][a y="2"]'), "duplicate SD-ID")


if __name__ == "__main__":
    unittest.main()
