import hashlib
import math
import unittest

from repo_ready.d28c_json_canonical_159 import (
    MAX_DEPTH,
    CanonicalJson,
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
    canonicalize,
)


class TestHappyPath(unittest.TestCase):
    def test_sorted_keys_and_compact_output(self) -> None:
        self.assertEqual(
            canonical_json_bytes({"b": 1, "a": {"d": [1, 2], "c": None}}),
            b'{"a":{"c":null,"d":[1,2]},"b":1}',
        )

    def test_insertion_order_does_not_change_output(self) -> None:
        first = {"x": 1, "y": {"p": 1, "q": 2}}
        second = {"y": {"q": 2, "p": 1}, "x": 1}
        self.assertEqual(canonical_json_bytes(first), canonical_json_bytes(second))

    def test_scalars(self) -> None:
        self.assertEqual(canonical_json_bytes(True), b"true")
        self.assertEqual(canonical_json_bytes(False), b"false")
        self.assertEqual(canonical_json_bytes(None), b"null")
        self.assertEqual(canonical_json_bytes(1.5), b"1.5")
        self.assertEqual(canonical_json_bytes("hi"), b'"hi"')

    def test_tuple_and_list_are_both_arrays(self) -> None:
        self.assertEqual(canonical_json_bytes((1, [2])), b"[1,[2]]")

    def test_non_ascii_is_escaped(self) -> None:
        self.assertEqual(canonical_json_bytes("é"), b'"\\u00e9"')

    def test_digest_matches_payload(self) -> None:
        result = canonicalize({"a": 1})
        self.assertIsInstance(result, CanonicalJson)
        self.assertEqual(result.payload, b'{"a":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"a":1}').hexdigest())
        self.assertEqual(canonical_sha256({"a": 1}), result.sha256)

    def test_result_is_frozen(self) -> None:
        result = canonicalize([])
        with self.assertRaises(AttributeError):
            result.sha256 = "x"  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_json_bytes({}), b"{}")
        self.assertEqual(canonical_json_bytes([]), b"[]")
        self.assertEqual(canonical_json_bytes(()), b"[]")

    def test_empty_string_key_and_value(self) -> None:
        self.assertEqual(canonical_json_bytes({"": ""}), b'{"":""}')

    def test_integer_boundaries(self) -> None:
        big = 2**64
        self.assertEqual(canonical_json_bytes(big), str(big).encode())
        self.assertEqual(canonical_json_bytes(-big), str(-big).encode())
        huge = 10**400
        self.assertEqual(canonical_json_bytes(huge), str(huge).encode())

    def test_float_boundaries(self) -> None:
        self.assertEqual(canonical_json_bytes(-0.0), b"-0.0")
        self.assertEqual(canonical_json_bytes(1e308), b"1e+308")
        self.assertEqual(canonical_json_bytes(5e-324), b"5e-324")

    def test_key_order_is_by_codepoint(self) -> None:
        self.assertEqual(canonical_json_bytes({"b": 0, "B": 0, "a": 0}),
                         b'{"B":0,"a":0,"b":0}')

    def test_depth_at_limit_is_accepted(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH):
            value = [value]
        canonical_json_bytes(value)

    def test_shared_but_acyclic_reference_is_accepted(self) -> None:
        shared = [1]
        self.assertEqual(canonical_json_bytes({"a": shared, "b": shared}),
                         b'{"a":[1],"b":[1]}')


class TestInvalidInput(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(math.nan)

    def test_infinity_rejected_nested(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes({"a": [1, math.inf]})
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(-math.inf)

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes({1: "a"})
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes({None: "a"})

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"raw", {1, 2}, object(), 1 + 2j, {"a": {3}}):
            with self.subTest(value=repr(value)):
                with self.assertRaises(CanonicalJsonError):
                    canonical_json_bytes(value)

    def test_str_subclass_rejected(self) -> None:
        class Name(str):
            pass

        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(Name("x"))

    def test_int_subclass_rejected(self) -> None:
        class Code(int):
            pass

        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes([Code(1)])

    def test_unhashable_or_tuple_keys_rejected(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes({("a",): 1})
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes({frozenset(): 1})

    def test_integer_beyond_digit_limit_rejected(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(10 ** 5000)

    def test_cycle_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(cyclic)
        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict
        with self.assertRaises(CanonicalJsonError):
            canonicalize(cyclic_dict)

    def test_too_deep_rejected(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(CanonicalJsonError):
            canonical_json_bytes(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))
        with self.assertRaises(ValueError):
            canonical_sha256(math.nan)

    def test_error_message_names_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"\$\.a\[1\]"):
            canonical_json_bytes({"a": [1, math.nan]})


if __name__ == "__main__":
    unittest.main()
