import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.syslog_rfc5424_parser_c23p1 import (
    Rfc5424Message,
    SyslogParseError,
    parse_rfc5424,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
UTC = timezone.utc


class TestHappyPath(unittest.TestCase):
    def test_rfc_example_with_structured_data_and_message(self) -> None:
        msg = parse_rfc5424(
            '<34>1 2003-10-11T22:14:15.003Z mymachine.example.com '
            'su - ID47 - BOM\'su root\' failed for lonvick on /dev/pts/8'
        )
        self.assertEqual(msg.facility, 4)
        self.assertEqual(msg.severity, 2)
        self.assertEqual(msg.version, 1)
        self.assertEqual(
            msg.timestamp, datetime(2003, 10, 11, 22, 14, 15, 3000, tzinfo=UTC)
        )
        self.assertEqual(msg.hostname, "mymachine.example.com")
        self.assertEqual(msg.app_name, "su")
        self.assertIsNone(msg.procid)
        self.assertEqual(msg.msgid, "ID47")
        self.assertIsNone(msg.structured_data)
        self.assertEqual(msg.message, "BOM'su root' failed for lonvick on /dev/pts/8")

    def test_structured_data_is_kept_raw_and_message_follows(self) -> None:
        msg = parse_rfc5424(
            '<165>1 2003-08-24T05:14:15.000003-07:00 192.0.2.1 myproc 8710 - '
            '[exampleSDID@32473 iut="3" eventSource="Application"] An application event'
        )
        self.assertEqual(msg.facility, 20)
        self.assertEqual(msg.severity, 5)
        self.assertEqual(msg.procid, "8710")
        self.assertIsNone(msg.msgid)
        self.assertEqual(
            msg.structured_data,
            '[exampleSDID@32473 iut="3" eventSource="Application"]',
        )
        self.assertEqual(msg.message, "An application event")
        self.assertEqual(msg.timestamp.utcoffset(), timedelta(hours=-7))

    def test_multiple_structured_data_elements(self) -> None:
        msg = parse_rfc5424(
            "<13>1 - - - - - [a@1 x=\"1\"][b@2 y=\"2\"] hi"
        )
        self.assertEqual(msg.structured_data, '[a@1 x="1"][b@2 y="2"]')
        self.assertEqual(msg.message, "hi")

    def test_escaped_characters_in_param_value_do_not_end_element(self) -> None:
        msg = parse_rfc5424(
            r'<13>1 - - - - - [a@1 x="q\"u\\o\]te" y="z"] body'
        )
        self.assertEqual(msg.structured_data, r'[a@1 x="q\"u\\o\]te" y="z"]')
        self.assertEqual(msg.message, "body")

    def test_backslash_before_ordinary_character_is_literal(self) -> None:
        msg = parse_rfc5424(r'<13>1 - - - - - [a@1 x="a\b"] body')
        self.assertEqual(msg.structured_data, r'[a@1 x="a\b"]')

    def test_bracket_inside_param_value_is_not_an_element_end(self) -> None:
        msg = parse_rfc5424('<13>1 - - - - - [a@1 x="]["] body')
        self.assertEqual(msg.structured_data, '[a@1 x="]["]')
        self.assertEqual(msg.message, "body")

    def test_nilvalue_fields_are_none(self) -> None:
        msg = parse_rfc5424("<0>1 - - - - - -")
        self.assertEqual(msg.facility, 0)
        self.assertEqual(msg.severity, 0)
        self.assertIsNone(msg.timestamp)
        self.assertIsNone(msg.hostname)
        self.assertIsNone(msg.app_name)
        self.assertIsNone(msg.procid)
        self.assertIsNone(msg.msgid)
        self.assertIsNone(msg.structured_data)
        self.assertIsNone(msg.message)

    def test_no_message_part_gives_none(self) -> None:
        msg = parse_rfc5424("<34>1 2003-10-11T22:14:15Z host app 1 ID - ")
        self.assertEqual(msg.message, "")
        msg = parse_rfc5424("<34>1 2003-10-11T22:14:15Z host app 1 ID -")
        self.assertIsNone(msg.message)

    def test_empty_message_after_structured_data_space(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - [a@1 k=\"v\"] ")
        self.assertEqual(msg.message, "")

    def test_bom_is_stripped_from_message(self) -> None:
        msg = parse_rfc5424(f"<34>1 - - - - - - {BOM}héllo wörld")
        self.assertEqual(msg.message, "héllo wörld")

    def test_only_one_leading_bom_is_stripped(self) -> None:
        msg = parse_rfc5424(f"<34>1 - - - - - - {BOM}{BOM}x")
        self.assertEqual(msg.message, f"{BOM}x")

    def test_message_without_bom_is_kept(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - - plain")
        self.assertEqual(msg.message, "plain")

    def test_message_keeps_internal_and_trailing_spaces(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - - a  b \n")
        self.assertEqual(msg.message, "a  b \n")

    def test_message_may_contain_brackets(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - [x@1 a=\"b\"] [not sd] end")
        self.assertEqual(msg.structured_data, '[x@1 a="b"]')
        self.assertEqual(msg.message, "[not sd] end")

    def test_priority_boundaries(self) -> None:
        for prival, facility, severity in [(0, 0, 0), (7, 0, 7), (8, 1, 0), (191, 23, 7)]:
            with self.subTest(prival=prival):
                msg = parse_rfc5424(f"<{prival}>1 - - - - - -")
                self.assertEqual((msg.facility, msg.severity), (facility, severity))

    def test_priority_with_leading_zeros_is_accepted(self) -> None:
        msg = parse_rfc5424("<007>1 - - - - - -")
        self.assertEqual((msg.facility, msg.severity), (0, 7))

    def test_version_up_to_three_digits(self) -> None:
        self.assertEqual(parse_rfc5424("<34>999 - - - - - -").version, 999)

    def test_field_length_limits_are_inclusive(self) -> None:
        msg = parse_rfc5424(
            "<34>1 - " + "h" * 255 + " " + "a" * 48 + " " + "p" * 128 + " " + "m" * 32 + " -"
        )
        self.assertEqual(len(msg.hostname), 255)
        self.assertEqual(len(msg.app_name), 48)
        self.assertEqual(len(msg.procid), 128)
        self.assertEqual(len(msg.msgid), 32)

    def test_timestamp_offsets_and_fraction_precision(self) -> None:
        msg = parse_rfc5424("<34>1 2003-10-11T22:14:15.1+02:00 - - - - -")
        self.assertEqual(msg.timestamp.microsecond, 100000)
        self.assertEqual(msg.timestamp.utcoffset(), timedelta(hours=2))
        msg = parse_rfc5424("<34>1 2003-10-11T22:14:15.123456Z - - - - -")
        self.assertEqual(msg.timestamp.microsecond, 123456)

    def test_result_is_frozen_dataclass(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - -")
        self.assertIsInstance(msg, Rfc5424Message)
        with self.assertRaises(AttributeError):
            msg.facility = 1  # type: ignore[misc]

    def test_parsing_is_deterministic(self) -> None:
        text = '<165>1 2003-08-24T05:14:15Z h a 1 m [x@1 k="v"] hi'
        self.assertEqual(parse_rfc5424(text), parse_rfc5424(text))


class TestInvalidHeader(unittest.TestCase):
    def assertInvalid(self, text: str) -> None:
        with self.assertRaises(SyslogParseError):
            parse_rfc5424(text)

    def test_empty_string(self) -> None:
        self.assertInvalid("")

    def test_missing_pri(self) -> None:
        self.assertInvalid("1 2003-10-11T22:14:15Z - - - - -")

    def test_unterminated_pri(self) -> None:
        self.assertInvalid("<34 1 - - - - - -")

    def test_pri_too_long(self) -> None:
        self.assertInvalid("<0034>1 - - - - - -")

    def test_non_digit_pri(self) -> None:
        self.assertInvalid("<3a>1 - - - - - -")

    def test_pri_out_of_range(self) -> None:
        self.assertInvalid("<192>1 - - - - - -")
        self.assertInvalid("<999>1 - - - - - -")

    def test_empty_pri(self) -> None:
        self.assertInvalid("<>1 - - - - - -")

    def test_negative_pri(self) -> None:
        self.assertInvalid("<-1>1 - - - - - -")

    def test_version_zero_or_leading_zero(self) -> None:
        self.assertInvalid("<34>0 - - - - - -")
        self.assertInvalid("<34>01 - - - - - -")

    def test_version_too_long(self) -> None:
        self.assertInvalid("<34>1000 - - - - - -")

    def test_missing_space_after_version(self) -> None:
        self.assertInvalid("<34>1- - - - - - -")

    def test_truncated_after_version(self) -> None:
        self.assertInvalid("<34>1 ")
        self.assertInvalid("<34>1")

    def test_missing_fields_are_reported(self) -> None:
        self.assertInvalid("<34>1 2003-10-11T22:14:15Z host app 1 ID")
        self.assertInvalid("<34>1 2003-10-11T22:14:15Z host app 1")
        self.assertInvalid("<34>1 2003-10-11T22:14:15Z host app")
        self.assertInvalid("<34>1 2003-10-11T22:14:15Z host")
        self.assertInvalid("<34>1 2003-10-11T22:14:15Z")

    def test_missing_structured_data(self) -> None:
        self.assertInvalid("<34>1 - - - - -")

    def test_invalid_structured_data_start(self) -> None:
        self.assertInvalid("<34>1 - - - - - x")


class TestInvalidTimestamp(unittest.TestCase):
    def assertInvalidTimestamp(self, value: str) -> None:
        with self.assertRaises(SyslogParseError):
            parse_rfc5424(f"<34>1 {value} host app 1 ID - msg")

    def test_missing_timezone(self) -> None:
        self.assertInvalidTimestamp("2003-10-11T22:14:15")

    def test_lowercase_t_or_z_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11t22:14:15Z")
        self.assertInvalidTimestamp("2003-10-11T22:14:15z")

    def test_space_separator_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11 22:14:15Z")

    def test_impossible_date_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-02-30T22:14:15Z")

    def test_impossible_time_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11T24:00:00Z")
        self.assertInvalidTimestamp("2003-10-11T22:60:00Z")

    def test_fraction_longer_than_six_digits_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11T22:14:15.1234567Z")

    def test_empty_fraction_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11T22:14:15.Z")

    def test_offset_without_colon_rejected(self) -> None:
        self.assertInvalidTimestamp("2003-10-11T22:14:15+0200")

    def test_garbage_timestamp_rejected(self) -> None:
        self.assertInvalidTimestamp("yesterday")


class TestInvalidFields(unittest.TestCase):
    def assertInvalid(self, text: str) -> None:
        with self.assertRaises(SyslogParseError):
            parse_rfc5424(text)

    def test_hostname_too_long(self) -> None:
        self.assertInvalid("<34>1 - " + "h" * 256 + " app 1 ID - msg")

    def test_app_name_too_long(self) -> None:
        self.assertInvalid("<34>1 - host " + "a" * 49 + " 1 ID - msg")

    def test_procid_too_long(self) -> None:
        self.assertInvalid("<34>1 - host app " + "p" * 129 + " ID - msg")

    def test_msgid_too_long(self) -> None:
        self.assertInvalid("<34>1 - host app 1 " + "m" * 33 + " - msg")

    def test_empty_field_from_double_space(self) -> None:
        self.assertInvalid("<34>1 - host  1 ID - msg")

    def test_non_printable_hostname_rejected(self) -> None:
        self.assertInvalid("<34>1 - ho\tst app 1 ID - msg")

    def test_non_ascii_app_name_rejected(self) -> None:
        self.assertInvalid("<34>1 - host äpp 1 ID - msg")


class TestInvalidStructuredData(unittest.TestCase):
    def assertInvalid(self, text: str) -> None:
        with self.assertRaises(SyslogParseError):
            parse_rfc5424(text)

    def test_unterminated_element(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 k="v"')

    def test_element_without_name(self) -> None:
        self.assertInvalid("<34>1 - - - - - [] msg")

    def test_element_name_too_long(self) -> None:
        self.assertInvalid("<34>1 - - - - - [" + "n" * 33 + "] msg")

    def test_element_name_at_max_length_accepted(self) -> None:
        msg = parse_rfc5424("<34>1 - - - - - [" + "n" * 32 + "] msg")
        self.assertEqual(msg.message, "msg")

    def test_param_without_equals(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 k"v"] msg')

    def test_param_value_not_quoted(self) -> None:
        self.assertInvalid("<34>1 - - - - - [a@1 k=v] msg")

    def test_param_without_name(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 ="v"] msg')

    def test_param_missing_separator_space(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1k="v"] msg')

    def test_unterminated_param_value(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 k="v] msg')

    def test_trailing_escape_in_value_is_unterminated(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 k="v\\"] msg')

    def test_unexpected_char_after_structured_data(self) -> None:
        self.assertInvalid('<34>1 - - - - - [a@1 k="v"]msg')

    def test_unexpected_char_after_nilvalue_sd(self) -> None:
        self.assertInvalid("<34>1 - - - - -x msg")


class TestInputType(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 42, b"<34>1 - - - - - -", ["<34>1 - - - - - -"]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    parse_rfc5424(bad)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SyslogParseError, ValueError))
        with self.assertRaises(ValueError):
            parse_rfc5424("not syslog")


if __name__ == "__main__":
    unittest.main()
