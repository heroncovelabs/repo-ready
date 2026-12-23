import enum
import json
import math
import unittest

from repo_ready.json_canonical_jcs_writer_a23p1_d23m2_041 import (
    MAX_SAFE_INTEGER,
    canonicalize,
    canonicalize_text,
)


class _Color(enum.IntEnum):
    RED = 1


class LiteralTests(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(False), b"false")

    def test_bool_is_not_treated_as_int(self) -> None:
        self.assertEqual(canonicalize_text([True, 1, False, 0]), "[true,1,false,0]")

    def test_returns_bytes_and_text(self) -> None:
        self.assertIsInstance(canonicalize({}), bytes)
        self.assertIsInstance(canonicalize_text({}), str)


class IntegerTests(unittest.TestCase):
    def test_small_integers(self) -> None:
        self.assertEqual(canonicalize_text(0), "0")
        self.assertEqual(canonicalize_text(-17), "-17")
        self.assertEqual(canonicalize_text(123456789), "123456789")

    def test_safe_range_bounds(self) -> None:
        self.assertEqual(canonicalize_text(MAX_SAFE_INTEGER), "9007199254740991")
        self.assertEqual(canonicalize_text(-MAX_SAFE_INTEGER), "-9007199254740991")

    def test_unsafe_integers_rejected(self) -> None:
        for number in (MAX_SAFE_INTEGER + 1, -MAX_SAFE_INTEGER - 1, 10**30):
            with self.subTest(number=number), self.assertRaises(ValueError):
                canonicalize(number)

    def test_int_subclass_written_as_plain_number(self) -> None:
        self.assertEqual(canonicalize_text(_Color.RED), "1")


class FloatTests(unittest.TestCase):
    def test_ecmascript_number_formatting(self) -> None:
        cases = [
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (-1.5, "-1.5"),
            (4.5, "4.5"),
            (0.002, "0.002"),
            (0.1, "0.1"),
            (100.0, "100"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
            (1.5e-7, "1.5e-7"),
            (1e-27, "1e-27"),
            (123e-20, "1.23e-18"),
            (333333333.3333333, "333333333.3333333"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (1e30, "1e+30"),
            (-1.25e25, "-1.25e+25"),
            (9007199254740992.0, "9007199254740992"),
            (295147905179352830000.0, "295147905179352830000"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
        ]
        for number, expected in cases:
            with self.subTest(number=number):
                self.assertEqual(canonicalize_text(number), expected)

    def test_output_round_trips(self) -> None:
        for number in (0.1, 2 / 3, 1e-7, 1e21, 123.456, 5e-324):
            with self.subTest(number=number):
                self.assertEqual(float(canonicalize_text(number)), number)

    def test_non_finite_rejected(self) -> None:
        for number in (math.nan, math.inf, -math.inf):
            with self.subTest(number=number), self.assertRaises(ValueError):
                canonicalize(number)

    def test_non_finite_rejected_when_nested(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize({"a": [1, {"b": math.nan}]})


class StringTests(unittest.TestCase):
    def test_short_escapes(self) -> None:
        self.assertEqual(
            canonicalize_text('"\\\b\f\n\r\t'),
            '"\\"\\\\\\b\\f\\n\\r\\t"',
        )

    def test_other_control_characters_use_lowercase_unicode_escape(self) -> None:
        self.assertEqual(canonicalize_text("\x00\x1f\x0b"), '"\\u0000\\u001f\\u000b"')

    def test_non_ascii_written_literally_as_utf8(self) -> None:
        self.assertEqual(canonicalize("€ö\U0001f600"), '"€ö😀"'.encode("utf-8"))

    def test_slash_and_del_not_escaped(self) -> None:
        self.assertEqual(canonicalize_text("</script>\x7f"), '"</script>\x7f"')

    def test_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize("\ud800")
        with self.assertRaises(ValueError):
            canonicalize({"\udfff": 1})

    def test_empty_string(self) -> None:
        self.assertEqual(canonicalize_text(""), '""')


class ContainerTests(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize_text({}), "{}")
        self.assertEqual(canonicalize_text([]), "[]")

    def test_no_whitespace_and_order_preserved_in_arrays(self) -> None:
        self.assertEqual(canonicalize_text([3, 1, [2, None]]), "[3,1,[2,null]]")

    def test_tuple_serialized_as_array(self) -> None:
        self.assertEqual(canonicalize_text((1, "a")), '[1,"a"]')

    def test_keys_sorted_recursively(self) -> None:
        value = {"b": {"z": 1, "a": 2}, "a": [{"y": True, "x": False}]}
        self.assertEqual(
            canonicalize_text(value),
            '{"a":[{"x":false,"y":true}],"b":{"a":2,"z":1}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"one": 1, "two": 2, "three": 3}
        second = {"three": 3, "two": 2, "one": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_utf16_code_units(self) -> None:
        # Key ordering example from RFC 8785 section 3.2.3.
        value = {
            "€": "Euro Sign",
            "\r": "Carriage Return",
            "דּ": "Hebrew Letter Dalet With Dagesh",
            "1": "One",
            "\U0001f600": "Emoji: Grinning Face",
            "\u0080": "Control",
            "ö": "Latin Small Letter O With Diaeresis",
        }
        keys = list(json.loads(canonicalize_text(value)))
        self.assertEqual(
            keys,
            ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"],
        )

    def test_rfc8785_sample(self) -> None:
        value = {
            "numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001],
            "string": "€$\u000f\nA'B\"\\\\\"/",
            "literals": [None, True, False],
        }
        expected = (
            '{"literals":[null,true,false],'
            '"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
            '"string":"€$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}'
        )
        self.assertEqual(canonicalize(value), expected.encode("utf-8"))

    def test_output_is_valid_json(self) -> None:
        value = {"k": [1, 2.5, "x\n", None, {"n": -0.0}]}
        self.assertEqual(json.loads(canonicalize(value)), {"k": [1, 2.5, "x\n", None, {"n": 0}]})

    def test_repeated_calls_are_identical(self) -> None:
        value = {"b": [1.1, {"c": "é"}], "a": None}
        self.assertEqual(canonicalize(value), canonicalize(value))

    def test_shared_non_circular_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize_text({"a": shared, "b": shared}), '{"a":[1],"b":[1]}')


class InvalidInputTests(unittest.TestCase):
    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, 1.5, ("a",)):
            with self.subTest(key=key), self.assertRaises(TypeError):
                canonicalize({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", {1, 2}, object(), 1j, frozenset()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                canonicalize(value)

    def test_unsupported_nested_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize({"a": [1, b"x"]})

    def test_circular_list_rejected(self) -> None:
        value: list[object] = []
        value.append(value)
        with self.assertRaises(ValueError):
            canonicalize(value)

    def test_circular_dict_rejected(self) -> None:
        value: dict[str, object] = {}
        value["self"] = {"inner": value}
        with self.assertRaises(ValueError):
            canonicalize(value)


if __name__ == "__main__":
    unittest.main()
