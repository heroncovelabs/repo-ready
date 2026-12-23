import json
import math
import unittest
from collections import OrderedDict
from enum import IntEnum

from repo_ready.json_canonical_jcs_writer_m23p1 import (
    MAX_SAFE_INTEGER,
    canonical_dumps,
    canonicalize,
)


class Color(IntEnum):
    RED = 1


class LiteralTests(unittest.TestCase):
    def test_scalars(self) -> None:
        self.assertEqual(canonical_dumps(None), "null")
        self.assertEqual(canonical_dumps(True), "true")
        self.assertEqual(canonical_dumps(False), "false")
        self.assertEqual(canonical_dumps(0), "0")
        self.assertEqual(canonical_dumps(-17), "-17")
        self.assertEqual(canonical_dumps("x"), '"x"')

    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_dumps({}), "{}")
        self.assertEqual(canonical_dumps([]), "[]")
        self.assertEqual(canonical_dumps(()), "[]")

    def test_canonicalize_returns_utf8_bytes(self) -> None:
        result = canonicalize({"k": "é€\U0001f600"})
        self.assertIsInstance(result, bytes)
        self.assertEqual(result, '{"k":"é€\U0001f600"}'.encode("utf-8"))

    def test_int_subclass_written_as_number(self) -> None:
        self.assertEqual(canonical_dumps(Color.RED), "1")


class StructureTests(unittest.TestCase):
    def test_no_whitespace_and_nesting(self) -> None:
        value = {"b": [1, {"d": None, "c": True}], "a": "x"}
        self.assertEqual(
            canonical_dumps(value), '{"a":"x","b":[1,{"c":true,"d":null}]}'
        )

    def test_keys_sorted_regardless_of_insertion_order(self) -> None:
        first = {"z": 1, "a": 2, "m": 3}
        second = OrderedDict([("m", 3), ("a", 2), ("z", 1)])
        self.assertEqual(canonical_dumps(first), '{"a":2,"m":3,"z":1}')
        self.assertEqual(canonical_dumps(first), canonical_dumps(second))

    def test_keys_sorted_by_utf16_code_units(self) -> None:
        # RFC 8785 section 3.2.3 example: U+1F600 (surrogate pair D83D DE00)
        # sorts before U+FB33 even though its code point is larger.
        value = {
            "€": "Euro Sign",
            "\r": "Carriage Return",
            "דּ": "Hebrew Letter Dalet With Dagesh",
            "1": "One",
            "\U0001f600": "Emoji: Grinning Face",
            "\u0080": "Control",
            "ö": "Latin Small Letter O With Diaeresis",
        }
        result = json.loads(canonical_dumps(value))
        self.assertEqual(
            list(result.values()),
            [
                "Carriage Return",
                "One",
                "Control",
                "Latin Small Letter O With Diaeresis",
                "Euro Sign",
                "Emoji: Grinning Face",
                "Hebrew Letter Dalet With Dagesh",
            ],
        )

    def test_uppercase_sorts_before_lowercase(self) -> None:
        self.assertEqual(
            canonical_dumps({"b": 1, "B": 2, "a": 3}), '{"B":2,"a":3,"b":1}'
        )

    def test_tuple_and_list_equivalent(self) -> None:
        self.assertEqual(canonical_dumps((1, (2, 3))), canonical_dumps([1, [2, 3]]))

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(
            canonical_dumps({"a": shared, "b": shared}), '{"a":[1],"b":[1]}'
        )

    def test_output_round_trips_through_json(self) -> None:
        value = {"list": [1, 2.5, "s", None, False], "nested": {"y": {}, "x": []}}
        self.assertEqual(json.loads(canonical_dumps(value)), value)

    def test_deterministic_repeated_calls(self) -> None:
        value = {"b": [3.25, "\n"], "a": {"d": 1, "c": 2}}
        self.assertEqual(len({canonical_dumps(value) for _ in range(5)}), 1)

    def test_input_not_mutated(self) -> None:
        value = {"b": 1, "a": [2, 1]}
        canonical_dumps(value)
        self.assertEqual(list(value), ["b", "a"])
        self.assertEqual(value["a"], [2, 1])


class StringTests(unittest.TestCase):
    def test_short_escapes(self) -> None:
        self.assertEqual(
            canonical_dumps('"\\\b\f\n\r\t'), '"\\"\\\\\\b\\f\\n\\r\\t"'
        )

    def test_other_control_characters_use_lowercase_hex(self) -> None:
        self.assertEqual(canonical_dumps("\x00\x1f\x0b"), '"\\u0000\\u001f\\u000b"')

    def test_non_ascii_and_specials_written_verbatim(self) -> None:
        text = "/\x7f é\U0001f600"
        self.assertEqual(canonical_dumps(text), f'"{text}"')

    def test_rfc8785_string_example(self) -> None:
        self.assertEqual(
            canonical_dumps("€$\x0f\nA'B\"\\\\\"/"),
            '"€$\\u000f\\nA\'B\\"\\\\\\\\\\"/"',
        )


class NumberTests(unittest.TestCase):
    def test_ecmascript_float_formatting(self) -> None:
        cases = [
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (-1.5, "-1.5"),
            (100.0, "100"),
            (0.1, "0.1"),
            (123.456, "123.456"),
            (0.000001, "0.000001"),
            (0.0000001, "1e-7"),
            (1.5e-7, "1.5e-7"),
            (123e-20, "1.23e-18"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (1.5e21, "1.5e+21"),
            (333333333.33333329, "333333333.3333333"),
            (9007199254740992.0, "9007199254740992"),
            (295147905179352830000.0, "295147905179352830000"),
            (4.50, "4.5"),
            (2e-3, "0.002"),
            (5e-324, "5e-324"),
            (-5e-324, "-5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (-1.7976931348623157e308, "-1.7976931348623157e+308"),
        ]
        for number, expected in cases:
            with self.subTest(number=number):
                self.assertEqual(canonical_dumps(number), expected)

    def test_float_output_round_trips(self) -> None:
        for number in (0.1 + 0.2, 1 / 3, 2.5e-300, 6.02214076e23, 1e-6, 1e-7):
            with self.subTest(number=number):
                self.assertEqual(float(canonical_dumps(number)), number)

    def test_integer_limits(self) -> None:
        self.assertEqual(canonical_dumps(MAX_SAFE_INTEGER), "9007199254740992")
        self.assertEqual(canonical_dumps(-MAX_SAFE_INTEGER), "-9007199254740992")

    def test_integer_beyond_limit_rejected(self) -> None:
        for number in (MAX_SAFE_INTEGER + 1, -MAX_SAFE_INTEGER - 1, 10**30):
            with self.subTest(number=number):
                with self.assertRaisesRegex(ValueError, "exactly representable"):
                    canonical_dumps(number)


class InvalidInputTests(unittest.TestCase):
    def test_non_finite_floats_rejected(self) -> None:
        for number in (math.nan, math.inf, -math.inf):
            with self.subTest(number=number):
                with self.assertRaisesRegex(ValueError, r"non-finite number .* at \$"):
                    canonical_dumps(number)

    def test_nested_nan_reports_path(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\$\['a'\]\[1\]"):
            canonical_dumps({"a": [0, float("nan")]})

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", {1, 2}, object(), 1 + 2j, frozenset()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "not JSON-compatible"):
                    canonical_dumps(value)

    def test_unsupported_nested_type_reports_path(self) -> None:
        with self.assertRaisesRegex(TypeError, r"\$\[0\]\['k'\] of type bytes"):
            canonical_dumps([{"k": b"x"}])

    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, 1.5, ("t",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(TypeError, "object key at \\$ must be str"):
                    canonical_dumps({key: 1})

    def test_lone_surrogate_in_value_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "lone surrogate U\\+D800"):
            canonical_dumps(["ok", "\ud800"])

    def test_lone_surrogate_in_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "lone surrogate U\\+DC00"):
            canonical_dumps({"\udc00": 1})

    def test_self_referencing_list_rejected(self) -> None:
        value: list = [1]
        value.append(value)
        with self.assertRaisesRegex(ValueError, r"reference cycle detected at \$\[1\]"):
            canonical_dumps(value)

    def test_self_referencing_dict_rejected(self) -> None:
        value: dict = {}
        value["self"] = {"inner": value}
        with self.assertRaisesRegex(ValueError, "reference cycle"):
            canonical_dumps(value)

    def test_canonicalize_propagates_errors(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize({"x": math.inf})


if __name__ == "__main__":
    unittest.main()
