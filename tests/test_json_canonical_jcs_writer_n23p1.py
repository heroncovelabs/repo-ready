import json
import struct
import unittest
from collections import OrderedDict
from types import MappingProxyType

from repo_ready.json_canonical_jcs_writer_n23p1 import (
    CanonicalJSONError,
    canonicalize,
    canonicalize_str,
)


def _from_bits(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


class TestLiterals(unittest.TestCase):
    def test_null_true_false(self) -> None:
        self.assertEqual(canonicalize_str(None), "null")
        self.assertEqual(canonicalize_str(True), "true")
        self.assertEqual(canonicalize_str(False), "false")

    def test_bool_is_not_number(self) -> None:
        self.assertEqual(canonicalize_str([True, 1, False, 0]), "[true,1,false,0]")


class TestNumbers(unittest.TestCase):
    def check(self, value: object, expected: str) -> None:
        self.assertEqual(canonicalize_str(value), expected)

    def test_integers(self) -> None:
        self.check(0, "0")
        self.check(-7, "-7")
        self.check(123456789, "123456789")
        self.check(2**53, "9007199254740992")
        self.check(-(2**53), "-9007199254740992")

    def test_large_exact_integers_use_number_formatting(self) -> None:
        self.check(2**54, "18014398509481984")
        self.check(10**21, "1e+21")

    def test_integral_floats_drop_fraction(self) -> None:
        self.check(1.0, "1")
        self.check(-100.0, "-100")
        self.check(1e20, "100000000000000000000")

    def test_negative_zero(self) -> None:
        self.check(-0.0, "0")
        self.check(0.0, "0")

    def test_fractions(self) -> None:
        self.check(0.1, "0.1")
        self.check(4.5, "4.5")
        self.check(-1.25, "-1.25")
        self.check(123.456, "123.456")
        self.check(0.002, "0.002")
        self.check(333333333.33333329, "333333333.3333333")

    def test_small_magnitude_boundary(self) -> None:
        self.check(1e-6, "0.000001")
        self.check(1.5e-6, "0.0000015")
        self.check(1e-7, "1e-7")
        self.check(1.5e-7, "1.5e-7")
        self.check(1e-27, "1e-27")

    def test_large_magnitude_boundary(self) -> None:
        self.check(1e21, "1e+21")
        self.check(1.5e21, "1.5e+21")
        self.check(1e30, "1e+30")
        self.check(-1.5e300, "-1.5e+300")

    def test_rfc8785_ieee754_vectors(self) -> None:
        vectors = {
            "0000000000000000": "0",
            "8000000000000000": "0",
            "0000000000000001": "5e-324",
            "8000000000000001": "-5e-324",
            "7fefffffffffffff": "1.7976931348623157e+308",
            "ffefffffffffffff": "-1.7976931348623157e+308",
            "4340000000000000": "9007199254740992",
            "4430000000000000": "295147905179352830000",
            "44b52d02c7e14af5": "9.999999999999997e+22",
            "44b52d02c7e14af6": "1e+23",
            "44b52d02c7e14af7": "1.0000000000000001e+23",
            "444b1ae4d6e2ef4e": "999999999999999700000",
            "444b1ae4d6e2ef4f": "999999999999999900000",
            "444b1ae4d6e2ef50": "1e+21",
            "3eb0c6f7a0b5ed8c": "9.999999999999997e-7",
            "3eb0c6f7a0b5ed8d": "0.000001",
            "41b3de4355555553": "333333333.3333332",
            "41b3de4355555554": "333333333.33333325",
            "41b3de4355555555": "333333333.3333333",
            "41b3de4355555556": "333333333.3333334",
            "41b3de4355555557": "333333333.33333343",
            "becbf647612f3696": "-0.0000033333333333333333",
            "43143ff3c1cb0959": "1424953923781206.2",
        }
        for bits, expected in vectors.items():
            with self.subTest(bits=bits):
                self.check(_from_bits(bits), expected)

    def test_output_round_trips(self) -> None:
        for value in [0.1, 1e-7, 5e-324, 1.7976931348623157e308, 2.5e21, -3.75e-9]:
            with self.subTest(value=value):
                self.assertEqual(json.loads(canonicalize_str(value)), value)


class TestStrings(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(canonicalize_str("hello"), '"hello"')
        self.assertEqual(canonicalize_str(""), '""')

    def test_short_escapes(self) -> None:
        self.assertEqual(
            canonicalize_str('"\\\b\t\n\f\r'), '"\\"\\\\\\b\\t\\n\\f\\r"'
        )

    def test_other_control_characters_use_lowercase_hex(self) -> None:
        self.assertEqual(canonicalize_str("\x00\x0f\x1f"), '"\\u0000\\u000f\\u001f"')

    def test_slash_and_del_are_literal(self) -> None:
        self.assertEqual(canonicalize_str("/\x7f"), '"/\x7f"')

    def test_non_ascii_is_literal_utf8(self) -> None:
        text = "€é \U0001f600"
        self.assertEqual(canonicalize_str(text), f'"{text}"')
        self.assertEqual(canonicalize(text), f'"{text}"'.encode("utf-8"))

    def test_lone_surrogate_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, "lone surrogate U\\+D800"):
            canonicalize("a\ud800b")

    def test_lone_surrogate_key_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, "object key"):
            canonicalize({"\udfff": 1})


class TestContainers(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(canonicalize_str([]), "[]")
        self.assertEqual(canonicalize_str({}), "{}")

    def test_tuple_is_array(self) -> None:
        self.assertEqual(canonicalize_str((1, "a", None)), '[1,"a",null]')

    def test_keys_sorted_and_no_whitespace(self) -> None:
        value = {"b": 1, "a": [1, 2, {"z": None, "y": True}], "c": {}}
        self.assertEqual(
            canonicalize_str(value), '{"a":[1,2,{"y":true,"z":null}],"b":1,"c":{}}'
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = OrderedDict([("x", 1), ("y", 2), ("w", 3)])
        second = {"w": 3, "y": 2, "x": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_utf16_code_units(self) -> None:
        # U+1F600 encodes as D83D DE00, which sorts before U+FFFD in UTF-16
        # even though its code point is larger.
        value = {"�": 1, "\U0001f600": 2, "a": 3, "é": 4, "A": 5}
        self.assertEqual(
            canonicalize_str(value),
            '{"A":5,"a":3,"é":4,"\U0001f600":2,"�":1}',
        )

    def test_rfc8785_sorting_example(self) -> None:
        value = {
            "€": "Euro Sign",
            "\r": "Carriage Return",
            "דּ": "Hebrew Letter Dalet With Dagesh",
            "1": "One",
            "\U0001f600": "Emoji: Grinning Face",
            "\u0080": "Control",
            "ö": "Latin Small Letter O With Diaeresis",
        }
        keys = list(json.loads(canonicalize_str(value)))
        self.assertEqual(
            keys,
            ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"],
        )

    def test_other_mapping_types(self) -> None:
        proxy = MappingProxyType({"b": 2, "a": 1})
        self.assertEqual(canonicalize_str(proxy), '{"a":1,"b":2}')

    def test_shared_non_circular_references_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize_str([shared, shared]), "[[1],[1]]")


class TestRfc8785Example(unittest.TestCase):
    def test_sample_document(self) -> None:
        source = (
            '{"numbers": [333333333.33333329, 1E30, 4.50, 2e-3, '
            '0.000000000000000000000000001], '
            '"string": "\\u20ac$\\u000F\\u000aA\'\\u0042\\u0022\\u005c\\\\\\"\\/", '
            '"literals": [null, true, false]}'
        )
        expected = (
            '{"literals":[null,true,false],'
            '"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
            '"string":"€$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}'
        )
        self.assertEqual(canonicalize(json.loads(source)), expected.encode("utf-8"))

    def test_deterministic_across_calls(self) -> None:
        value = {"k": [1.5, "v", {"b": None, "a": False}]}
        self.assertEqual(canonicalize(value), canonicalize(value))
        self.assertIsInstance(canonicalize(value), bytes)
        self.assertIsInstance(canonicalize_str(value), str)


class TestErrors(unittest.TestCase):
    def test_nan_and_infinity_rejected(self) -> None:
        for value in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(CanonicalJSONError, "not allowed"):
                    canonicalize(value)

    def test_nested_nan_reports_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, r"\$\['a'\]\[1\]"):
            canonicalize({"a": [1, float("nan")]})

    def test_inexact_integer_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, "not exactly representable"):
            canonicalize(2**53 + 1)

    def test_huge_integer_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, "not exactly representable"):
            canonicalize(10**400)

    def test_non_string_key_rejected(self) -> None:
        for key in [1, None, True, ("a",)]:
            with self.subTest(key=key):
                with self.assertRaisesRegex(CanonicalJSONError, "is not a string"):
                    canonicalize({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for value in [b"bytes", {1, 2}, object(), 1j, frozenset()]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(CanonicalJSONError, "unsupported type"):
                    canonicalize([value])

    def test_circular_list_rejected(self) -> None:
        value: list[object] = []
        value.append(value)
        with self.assertRaisesRegex(CanonicalJSONError, "circular reference"):
            canonicalize(value)

    def test_circular_dict_rejected(self) -> None:
        value: dict[str, object] = {}
        value["self"] = {"inner": value}
        with self.assertRaisesRegex(CanonicalJSONError, "circular reference"):
            canonicalize(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))


if __name__ == "__main__":
    unittest.main()
