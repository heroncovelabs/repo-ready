import unittest

from repo_ready.json_canonical_jcs_writer import (
    CanonicalJsonError,
    canonical_dumps,
    canonical_dumps_bytes,
    format_number,
)


class TestCanonical(unittest.TestCase):
    def test_sorted_compact(self) -> None:
        self.assertEqual(
            canonical_dumps({"b": 1, "a": [True, None, False], "c": {"z": 1, "y": 2}}),
            '{"a":[true,null,false],"b":1,"c":{"y":2,"z":1}}',
        )

    def test_insertion_order_irrelevant(self) -> None:
        self.assertEqual(canonical_dumps({"a": 1, "b": 2}), canonical_dumps({"b": 2, "a": 1}))

    def test_utf16_key_order(self) -> None:
        # U+10000 (surrogates D800..) sorts before U+FF5E in UTF-16.
        self.assertEqual(
            canonical_dumps({"\uff5e": 1, "\U00010000": 2}),
            '{"\U00010000":2,"\uff5e":1}',
        )

    def test_tuple_and_empty(self) -> None:
        self.assertEqual(canonical_dumps((1, 2)), "[1,2]")
        self.assertEqual(canonical_dumps({}), "{}")
        self.assertEqual(canonical_dumps([]), "[]")

    def test_string_escaping(self) -> None:
        self.assertEqual(
            canonical_dumps('a"b\\c\n\t\x01\x1f/é'),
            '"a\\"b\\\\c\\n\\t\\u0001\\u001f/é"',
        )

    def test_bytes_utf8(self) -> None:
        self.assertEqual(canonical_dumps_bytes("é"), '"é"'.encode("utf-8"))

    def test_numbers(self) -> None:
        cases = {
            1.0: "1",
            -0.0: "0",
            0.5: "0.5",
            1e21: "1e+21",
            1e20: "100000000000000000000",
            1.5e-7: "1.5e-7",
            1e-6: "0.000001",
            123.456: "123.456",
            -2.5: "-2.5",
            5e-324: "5e-324",
            1.7976931348623157e308: "1.7976931348623157e+308",
            0.1: "0.1",
        }
        for value, expected in cases.items():
            self.assertEqual(format_number(value), expected, value)
        self.assertEqual(canonical_dumps([0, -7, 2**53 - 1]), "[0,-7,9007199254740991]")

    def test_bool_not_number_output(self) -> None:
        self.assertEqual(canonical_dumps([True, 1]), "[true,1]")
        with self.assertRaises(CanonicalJsonError):
            format_number(True)

    def test_rejects_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(CanonicalJsonError):
                canonical_dumps({"x": [bad]})

    def test_rejects_big_int(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_dumps(2**53)

    def test_rejects_bad_keys_and_types(self) -> None:
        for bad in ({1: "a"}, {None: 1}, {b"a": 1}, {1, 2}, b"x", object(), [object()]):
            with self.assertRaises(CanonicalJsonError):
                canonical_dumps(bad)

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_dumps("\ud800")
        with self.assertRaises(CanonicalJsonError):
            canonical_dumps({"\ud800": 1})

    def test_rejects_cycles_but_allows_shared(self) -> None:
        a: list = []
        a.append(a)
        with self.assertRaises(CanonicalJsonError):
            canonical_dumps(a)
        d: dict = {}
        d["self"] = d
        with self.assertRaises(CanonicalJsonError):
            canonical_dumps(d)
        shared = [1]
        self.assertEqual(canonical_dumps([shared, shared]), "[[1],[1]]")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


if __name__ == "__main__":
    unittest.main()
