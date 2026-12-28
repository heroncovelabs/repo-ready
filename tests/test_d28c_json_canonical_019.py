import hashlib
import json
import sys
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_019 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDigest,
    CanonicalJSONError,
    build_canonical,
    canonical_dumps,
    canonical_sha256,
)


class TestCanonicalDumpsHappyPath(unittest.TestCase):
    def test_sorted_keys_and_compact_separators(self) -> None:
        self.assertEqual(canonical_dumps({"b": 1, "a": {"d": 2, "c": [3, 4]}}),
                         b'{"a":{"c":[3,4],"d":2},"b":1}')

    def test_same_logical_value_same_bytes(self) -> None:
        a = {"x": [1, {"p": True, "q": None}], "y": "z"}
        b = {"y": "z", "x": [1, {"q": None, "p": True}]}
        self.assertEqual(canonical_dumps(a), canonical_dumps(b))

    def test_tuple_encodes_as_array(self) -> None:
        self.assertEqual(canonical_dumps((1, "a")), b'[1,"a"]')

    def test_scalars(self) -> None:
        self.assertEqual(canonical_dumps(None), b"null")
        self.assertEqual(canonical_dumps(True), b"true")
        self.assertEqual(canonical_dumps(False), b"false")
        self.assertEqual(canonical_dumps(0), b"0")
        self.assertEqual(canonical_dumps(-7), b"-7")
        self.assertEqual(canonical_dumps("hi"), b'"hi"')
        self.assertEqual(canonical_dumps(1.5), b"1.5")

    def test_non_ascii_escaped(self) -> None:
        self.assertEqual(canonical_dumps("é"), b'"\\u00e9"')

    def test_output_round_trips_through_json(self) -> None:
        value = {"k": [1, 2.25, "s", None, {"n": False}]}
        self.assertEqual(json.loads(canonical_dumps(value)), value)

    def test_negative_zero_normalised(self) -> None:
        self.assertEqual(canonical_dumps(-0.0), b"0.0")
        self.assertEqual(canonical_dumps({"z": -0.0}), b'{"z":0.0}')

    def test_input_not_mutated(self) -> None:
        value = {"b": [1, 2], "a": {"c": 3}}
        canonical_dumps(value)
        self.assertEqual(value, {"b": [1, 2], "a": {"c": 3}})
        self.assertEqual(list(value), ["b", "a"])


class TestEmptyAndBoundaryValues(unittest.TestCase):
    def test_empty_containers_and_string(self) -> None:
        self.assertEqual(canonical_dumps({}), b"{}")
        self.assertEqual(canonical_dumps([]), b"[]")
        self.assertEqual(canonical_dumps(()), b"[]")
        self.assertEqual(canonical_dumps(""), b'""')

    def test_empty_key_allowed(self) -> None:
        self.assertEqual(canonical_dumps({"": 0}), b'{"":0}')

    def test_large_integer_exact(self) -> None:
        big = 2 ** 200
        self.assertEqual(canonical_dumps(big), str(big).encode("ascii"))

    def test_huge_int_beyond_digit_limit_is_canonical_error(self) -> None:
        if not hasattr(sys, "get_int_max_str_digits"):
            self.skipTest("interpreter has no int digit limit")
        limit = sys.get_int_max_str_digits()
        huge = 10 ** (limit + 10)
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(huge)

    def test_float_extremes_finite(self) -> None:
        self.assertEqual(canonical_dumps(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonical_dumps(5e-324), b"5e-324")

    def test_depth_exactly_at_limit_accepted(self) -> None:
        nested: object = 1
        for _ in range(4):
            nested = [nested]
        self.assertEqual(canonical_dumps(nested, max_depth=4), b"[[[[1]]]]")

    def test_depth_above_limit_rejected(self) -> None:
        nested: object = 1
        for _ in range(5):
            nested = [nested]
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(nested, max_depth=4)

    def test_default_max_depth_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 64)
        at_limit: object = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            at_limit = [at_limit]
        self.assertTrue(canonical_dumps(at_limit).startswith(b"[["))
        over: object = []
        for _ in range(DEFAULT_MAX_DEPTH):
            over = [over]
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(over)

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonical_dumps({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestRejectedValues(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(float("nan"))

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(float("inf"))
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps([1, {"x": float("-inf")}])

    def test_nan_nested_in_dict_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps({"a": {"b": [float("nan")]}})

    def test_cycle_in_list_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(cyc)

    def test_cycle_in_dict_rejected(self) -> None:
        cyc: dict = {}
        cyc["self"] = cyc
        with self.assertRaises(CanonicalJSONError):
            canonical_dumps(cyc)

    def test_unsupported_types_rejected(self) -> None:
        for bad in (set(), {1}, frozenset(), b"bytes", bytearray(b"x"), object(), 1 + 2j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    canonical_dumps(bad)

    def test_set_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps([["x"], {"s"}])

    def test_list_as_key_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps({("a",): 1})

    def test_non_str_keys_rejected(self) -> None:
        for bad_key in (1, None, 1.0, True, b"k"):
            with self.subTest(key=bad_key):
                with self.assertRaises(TypeError):
                    canonical_dumps({bad_key: 1})

    def test_bad_nested_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps({"ok": [1, {"deep": object()}]})

    def test_max_depth_argument_validated(self) -> None:
        for bad in ("3", 3.0, None, True, [3]):
            with self.subTest(max_depth=bad):
                with self.assertRaises(TypeError):
                    canonical_dumps(1, max_depth=bad)
        for bad in (0, -1):
            with self.subTest(max_depth=bad):
                with self.assertRaises(ValueError):
                    canonical_dumps(1, max_depth=bad)

    def test_canonical_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))


class TestDigest(unittest.TestCase):
    def test_sha256_matches_hashlib_over_canonical_bytes(self) -> None:
        value = {"b": [1, 2], "a": "x"}
        expected = hashlib.sha256(b'{"a":"x","b":[1,2]}').hexdigest()
        self.assertEqual(canonical_sha256(value), expected)

    def test_digest_stable_across_key_order(self) -> None:
        self.assertEqual(canonical_sha256({"a": 1, "b": 2}), canonical_sha256({"b": 2, "a": 1}))

    def test_digest_changes_with_value(self) -> None:
        self.assertNotEqual(canonical_sha256({"a": 1}), canonical_sha256({"a": 2}))

    def test_digest_is_lowercase_64_hex(self) -> None:
        digest = canonical_sha256([])
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())
        int(digest, 16)

    def test_build_canonical_returns_frozen_dataclass(self) -> None:
        result = build_canonical({"a": 1})
        self.assertIsInstance(result, CanonicalDigest)
        self.assertEqual(result.canonical_json, b'{"a":1}')
        self.assertEqual(result.sha256_hex, hashlib.sha256(b'{"a":1}').hexdigest())
        with self.assertRaises(FrozenInstanceError):
            result.sha256_hex = "0" * 64  # type: ignore[misc]

    def test_build_canonical_propagates_errors(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            build_canonical(float("nan"))
        with self.assertRaises(TypeError):
            canonical_sha256({1, 2})

    def test_canonical_digest_validates_fields(self) -> None:
        good = "a" * 64
        with self.assertRaises(TypeError):
            CanonicalDigest(canonical_json="text", sha256_hex=good)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CanonicalDigest(canonical_json=b"", sha256_hex=b"a" * 64)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CanonicalDigest(canonical_json=b"", sha256_hex="A" * 64)
        with self.assertRaises(ValueError):
            CanonicalDigest(canonical_json=b"", sha256_hex="a" * 63)
        self.assertEqual(CanonicalDigest(canonical_json=b"", sha256_hex=good).sha256_hex, good)


if __name__ == "__main__":
    unittest.main()
