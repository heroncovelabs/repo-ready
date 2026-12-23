import json
import unittest
from collections import OrderedDict
from decimal import Decimal

from repo_ready.json_canonical_jcs_writer_a23p1 import (
    MAX_SAFE_INTEGER,
    CanonicalJSONError,
    canonicalize,
    canonicalize_bytes,
    format_number,
    quote_string,
)


class ScalarTestCase(unittest.TestCase):
    def test_literals(self) -> None:
        self.assertEqual(canonicalize(None), "null")
        self.assertEqual(canonicalize(True), "true")
        self.assertEqual(canonicalize(False), "false")

    def test_integers(self) -> None:
        self.assertEqual(canonicalize(0), "0")
        self.assertEqual(canonicalize(-42), "-42")
        self.assertEqual(canonicalize(MAX_SAFE_INTEGER), "9007199254740992")
        self.assertEqual(canonicalize(-MAX_SAFE_INTEGER), "-9007199254740992")

    def test_bool_inside_containers_is_not_a_number(self) -> None:
        self.assertEqual(canonicalize([True, 1, False, 0]), "[true,1,false,0]")


class NumberFormatTestCase(unittest.TestCase):
    def test_ecmascript_formatting(self) -> None:
        # Expected values follow ECMAScript Number.prototype.toString.
        cases = {
            0.0: "0",
            -0.0: "0",
            1.0: "1",
            -1.5: "-1.5",
            100.0: "100",
            123.456: "123.456",
            0.1: "0.1",
            0.000001: "0.000001",
            0.0000001: "1e-7",
            1.5e-7: "1.5e-7",
            1e20: "100000000000000000000",
            1e21: "1e+21",
            1.25e21: "1.25e+21",
            123456789012345680000.0: "123456789012345680000",
            5e-324: "5e-324",
            1.7976931348623157e308: "1.7976931348623157e+308",
            2.0**53: "9007199254740992",
            333333333.33333329: "333333333.3333333",
            4.50: "4.5",
            -1e-7: "-1e-7",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(format_number(value), expected)

    def test_rfc8785_sample_numbers(self) -> None:
        self.assertEqual(
            canonicalize([333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001]),
            "[333333333.3333333,1e+30,4.5,0.002,1e-27]",
        )

    def test_non_finite_floats_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize(value)
                with self.assertRaises(CanonicalJSONError):
                    canonicalize({"a": [value]})

    def test_unsafe_integers_rejected(self) -> None:
        for value in (MAX_SAFE_INTEGER + 1, -MAX_SAFE_INTEGER - 1, 10**30):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize(value)

    def test_format_number_rejects_non_numbers(self) -> None:
        for value in (True, "1", None, Decimal("1")):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    format_number(value)  # type: ignore[arg-type]


class StringTestCase(unittest.TestCase):
    def test_short_escapes(self) -> None:
        self.assertEqual(quote_string('"\\\b\f\n\r\t'), '"\\"\\\\\\b\\f\\n\\r\\t"')

    def test_other_control_characters_use_lowercase_hex(self) -> None:
        self.assertEqual(quote_string("\x00\x1f\x0b"), '"\\u0000\\u001f\\u000b"')

    def test_non_ascii_emitted_verbatim(self) -> None:
        self.assertEqual(quote_string("é€😀\x7f/"), '"é€😀\x7f/"')
        self.assertEqual(canonicalize_bytes("€"), b'"\xe2\x82\xac"')

    def test_unpaired_surrogate_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize("bad\ud800")
        with self.assertRaises(CanonicalJSONError):
            canonicalize({"\udc00": 1})

    def test_quote_string_rejects_non_str(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            quote_string(b"bytes")  # type: ignore[arg-type]


class ContainerTestCase(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), "{}")
        self.assertEqual(canonicalize([]), "[]")
        self.assertEqual(canonicalize(()), "[]")

    def test_keys_sorted_and_no_whitespace(self) -> None:
        value = {"b": 1, "a": [1, {"z": None, "y": "x"}], "c": {"e": True, "d": False}}
        self.assertEqual(
            canonicalize(value),
            '{"a":[1,{"y":"x","z":null}],"b":1,"c":{"d":false,"e":true}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = OrderedDict([("x", 1), ("y", 2), ("z", 3)])
        second = OrderedDict([("z", 3), ("x", 1), ("y", 2)])
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_utf16_code_units(self) -> None:
        # U+1F600 encodes as surrogates D83D DE00, which sort before U+FB33.
        value = {"דּ": 1, "\U0001f600": 2, "a": 3, "é": 4}
        self.assertEqual(
            canonicalize(value), '{"a":3,"é":4,"\U0001f600":2,"דּ":1}'
        )

    def test_rfc8785_sort_sample(self) -> None:
        value = {
            "€": "Euro Sign",
            "\r": "Carriage Return",
            "דּ": "Hebrew Letter Dalet With Dagesh",
            "1": "One",
            "\U0001f600": "Emoji: Grinning Face",
            "\u0080": "Control",
            "ö": "Latin Small Letter O With Diaeresis",
        }
        keys = list(json.loads(canonicalize(value)))
        self.assertEqual(
            keys, ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]
        )

    def test_list_order_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), "[3,1,2]")

    def test_shared_non_circular_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), '{"a":[1],"b":[1]}')

    def test_circular_references_rejected(self) -> None:
        items: list = []
        items.append(items)
        with self.assertRaises(CanonicalJSONError):
            canonicalize(items)
        mapping: dict = {}
        mapping["self"] = mapping
        with self.assertRaises(CanonicalJSONError):
            canonicalize(mapping)

    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for value in ({1, 2}, b"x", Decimal("1.5"), object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize([value])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))


class OutputTestCase(unittest.TestCase):
    def test_bytes_are_utf8_of_text(self) -> None:
        value = {"name": "Zoë", "n": [1.5, -0.0, None]}
        text = canonicalize(value)
        self.assertEqual(text, '{"n":[1.5,0,null],"name":"Zoë"}')
        self.assertEqual(canonicalize_bytes(value), text.encode("utf-8"))

    def test_output_round_trips_through_json(self) -> None:
        value = {"k": [1, 2.5, "s\n", {"x": None}], "b": False}
        self.assertEqual(json.loads(canonicalize(value)), value)

    def test_repeated_calls_are_deterministic(self) -> None:
        value = {str(i): [i, i / 7, {"v": str(i)}] for i in range(50, 0, -1)}
        self.assertEqual(len({canonicalize(value) for _ in range(5)}), 1)

    def test_input_not_mutated(self) -> None:
        value = {"b": [2, 1], "a": {"d": 1, "c": 2}}
        canonicalize(value)
        self.assertEqual(list(value), ["b", "a"])
        self.assertEqual(value["b"], [2, 1])
        self.assertEqual(list(value["a"]), ["d", "c"])


if __name__ == "__main__":
    unittest.main()
