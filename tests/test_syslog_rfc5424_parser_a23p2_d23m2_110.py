import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_a23p2_d23m2_110 import (
    SyslogMessage,
    SyslogParseError,
    parse_priority,
    parse_syslog_message,
    parse_timestamp,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# Examples 1 and 3 from RFC 5424 section 6.5.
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


def header(rest: str = "- msg", pri: str = "<14>1") -> str:
    return f"{pri} 2024-01-02T03:04:05Z host app 42 MID {rest}"


class TestParseSyslogMessage(unittest.TestCase):
    def test_rfc_example_with_nil_structured_data(self) -> None:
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
        self.assertEqual(msg.priority, 34)
        self.assertEqual(msg.facility_name, "auth")
        self.assertEqual(msg.severity_name, "crit")

    def test_rfc_example_with_structured_data(self) -> None:
        msg = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual((msg.facility, msg.severity), (20, 5))
        self.assertEqual((msg.facility_name, msg.severity_name), ("local4", "notice"))
        self.assertEqual(msg.app_name, "evntslog")
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application" eventID="1011"]',
        )
        self.assertEqual(msg.message, "An application event log entry...")

    def test_all_nil_values_and_no_message(self) -> None:
        msg = parse_syslog_message("<0>1 - - - - - -")
        self.assertEqual(
            msg,
            SyslogMessage(0, 0, 1, None, None, None, None, None, None, None),
        )
        self.assertEqual((msg.facility_name, msg.severity_name), ("kern", "emerg"))

    def test_empty_message_differs_from_absent_message(self) -> None:
        self.assertEqual(parse_syslog_message(header("- ")).message, "")
        self.assertIsNone(parse_syslog_message(header("-")).message)
        self.assertIsNone(parse_syslog_message(header("[a]")).message)

    def test_message_is_kept_verbatim(self) -> None:
        text = "  spaced  out [x] - \t caf\N{LATIN SMALL LETTER E WITH ACUTE}\n"
        self.assertEqual(parse_syslog_message(header("- " + text)).message, text)

    def test_only_leading_bom_is_removed(self) -> None:
        msg = parse_syslog_message(header(f"- {BOM}a{BOM}"))
        self.assertEqual(msg.message, f"a{BOM}")

    def test_multiple_sd_elements_and_escaped_values(self) -> None:
        sd = r'[a@1 k="q\"uote" b="back\\slash"][b x="close\] ]" y=""]'
        msg = parse_syslog_message(header(f"{sd} hello"))
        self.assertEqual(msg.structured_data, sd)
        self.assertEqual(msg.message, "hello")

    def test_sd_value_may_contain_spaces_and_unicode(self) -> None:
        sd = '[origin ip="10.0.0.1" note="h\N{LATIN SMALL LETTER E WITH ACUTE} llo"]'
        msg = parse_syslog_message(header(sd + " m"))
        self.assertEqual(msg.structured_data, sd)
        self.assertEqual(msg.message, "m")

    def test_maximum_prival_and_version(self) -> None:
        msg = parse_syslog_message(header(pri="<191>999"))
        self.assertEqual((msg.facility, msg.severity, msg.version), (23, 7, 999))
        self.assertEqual((msg.facility_name, msg.severity_name), ("local7", "debug"))
        self.assertEqual(msg.priority, 191)

    def test_header_field_length_limits_are_inclusive(self) -> None:
        line = "<14>1 - {} {} {} {} -".format("h" * 255, "a" * 48, "p" * 128, "m" * 32)
        msg = parse_syslog_message(line)
        self.assertEqual(
            (len(msg.hostname), len(msg.app_name), len(msg.procid), len(msg.msgid)),
            (255, 48, 128, 32),
        )

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = parse_syslog_message(RFC_EXAMPLE_3)
        self.assertEqual(first, parse_syslog_message(RFC_EXAMPLE_3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.hostname = "other"  # type: ignore[misc]

    def test_rejects_non_string_input(self) -> None:
        for value in (RFC_EXAMPLE_1.encode(), None, 34):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_syslog_message(value)  # type: ignore[arg-type]

    def test_rejects_invalid_pri_and_version(self) -> None:
        for pri in (
            "<192>1",
            "<01>1",
            "<-1>1",
            "<>1",
            "<1000>1",
            "34>1",
            "<34",
            "<34>",
            "<34>0",
            "<34>01",
            "<34>1000",
            "<34>x",
            "<\N{ARABIC-INDIC DIGIT ONE}>1",
        ):
            with self.subTest(pri=pri), self.assertRaises(SyslogParseError):
                parse_syslog_message(header(pri=pri))

    def test_rejects_missing_fields(self) -> None:
        for line in ("", "<14>1", "<14>1 - - - - -", "<14>1 - - - -"):
            with self.subTest(line=line), self.assertRaisesRegex(
                SyslogParseError, "missing"
            ):
                parse_syslog_message(line)

    def test_rejects_empty_fields_from_double_spaces(self) -> None:
        with self.assertRaisesRegex(SyslogParseError, "empty hostname"):
            parse_syslog_message("<14>1 -  app - - - x")
        with self.assertRaisesRegex(SyslogParseError, "invalid timestamp"):
            parse_syslog_message("<14>1  host app - - - x")

    def test_rejects_overlong_header_fields(self) -> None:
        cases = {
            "hostname": "<14>1 - {} - - - -".format("h" * 256),
            "app-name": "<14>1 - - {} - - -".format("a" * 49),
            "procid": "<14>1 - - - {} - -".format("p" * 129),
            "msgid": "<14>1 - - - - {} -".format("m" * 33),
        }
        for name, line in cases.items():
            with self.subTest(field=name), self.assertRaisesRegex(
                SyslogParseError, f"{name} exceeds"
            ):
                parse_syslog_message(line)

    def test_rejects_non_printable_or_non_ascii_header_fields(self) -> None:
        for host in ("ho\tst", "h\N{LATIN SMALL LETTER E WITH ACUTE}st", "h\x7fst"):
            with self.subTest(host=host), self.assertRaisesRegex(
                SyslogParseError, "hostname contains"
            ):
                parse_syslog_message(f"<14>1 - {host} - - - -")

    def test_rejects_invalid_structured_data(self) -> None:
        for rest in (
            "x",
            "[]",
            "[a",
            "[a b]",
            '[a b="unterminated]',
            '[a b="v"c="w"]',
            '[a b = "v"]',
            "[n ]",
            "[{}]".format("n" * 33),
            '[a="v"]',
        ):
            with self.subTest(rest=rest), self.assertRaises(SyslogParseError):
                parse_syslog_message(header(rest))

    def test_rejects_text_glued_to_structured_data(self) -> None:
        for rest in ("-msg", "[a]msg", "--"):
            with self.subTest(rest=rest), self.assertRaisesRegex(
                SyslogParseError, "followed by a space"
            ):
                parse_syslog_message(header(rest))

    def test_parse_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_syslog_message("not syslog")


class TestParseTimestamp(unittest.TestCase):
    def test_nil_value(self) -> None:
        self.assertIsNone(parse_timestamp("-"))

    def test_utc_without_fraction(self) -> None:
        self.assertEqual(
            parse_timestamp("1985-04-12T23:20:50Z"),
            datetime(1985, 4, 12, 23, 20, 50, tzinfo=timezone.utc),
        )

    def test_fraction_is_scaled_to_microseconds(self) -> None:
        cases = {"1": 100000, "52": 520000, "003": 3000, "000001": 1}
        for fraction, micro in cases.items():
            with self.subTest(fraction=fraction):
                ts = parse_timestamp(f"1985-04-12T23:20:50.{fraction}Z")
                self.assertEqual(ts.microsecond, micro)

    def test_numeric_offsets(self) -> None:
        ts = parse_timestamp("2003-10-11T22:14:15.003-07:00")
        self.assertEqual(ts.utcoffset(), timedelta(hours=-7))
        self.assertEqual(
            ts.astimezone(timezone.utc),
            datetime(2003, 10, 12, 5, 14, 15, 3000, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_timestamp("2003-08-24T05:14:15+05:30").utcoffset(),
            timedelta(hours=5, minutes=30),
        )
        self.assertEqual(
            parse_timestamp("2003-08-24T05:14:15-00:00").utcoffset(), timedelta(0)
        )

    def test_leap_day(self) -> None:
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_rejects_invalid_timestamps(self) -> None:
        for text in (
            "",
            "2003-10-11 22:14:15Z",
            "2003-10-11t22:14:15Z",
            "2003-10-11T22:14:15z",
            "2003-10-11T22:14:15",
            "2003-10-11T22:14:15.Z",
            "2003-10-11T22:14:15.0000001Z",
            "2003-10-11T22:14Z",
            "03-10-11T22:14:15Z",
            "2003-10-11T22:14:15+0700",
            "2003-10-11T22:14:15+24:00",
            "2003-10-11T22:14:15+07:60",
            "2003-13-11T22:14:15Z",
            "2023-02-29T22:14:15Z",
            "2003-10-11T24:00:00Z",
            "2003-10-11T23:59:60Z",
            "2003-10-11T22:14:15ZZ",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(
                SyslogParseError, "invalid timestamp"
            ):
                parse_timestamp(text)

    def test_invalid_timestamp_in_message(self) -> None:
        with self.assertRaisesRegex(SyslogParseError, "invalid timestamp"):
            parse_syslog_message("<14>1 2003-10-11T22:14:15 host app - - -")


class TestParsePriority(unittest.TestCase):
    def test_splits_facility_and_severity(self) -> None:
        cases = {
            0: (0, 0),
            7: (0, 7),
            8: (1, 0),
            34: (4, 2),
            165: (20, 5),
            191: (23, 7),
        }
        for prival, expected in cases.items():
            with self.subTest(prival=prival):
                self.assertEqual(parse_priority(prival), expected)

    def test_rejects_out_of_range(self) -> None:
        for prival in (-1, 192):
            with self.subTest(prival=prival), self.assertRaises(SyslogParseError):
                parse_priority(prival)

    def test_rejects_non_int(self) -> None:
        for prival in ("34", 3.0, True, None):
            with self.subTest(prival=prival), self.assertRaises(TypeError):
                parse_priority(prival)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
