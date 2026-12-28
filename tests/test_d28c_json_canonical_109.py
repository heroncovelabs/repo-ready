import hashlib
import json
import unittest
from dataclasses import FrozenInstanceError
from enum import IntEnum

from repo_ready.d28c_json_canonical_109 import (
    DEFAULT_MAX_DEPTH,
    CanonicalJSON,
    CanonicalJSONError,
    canonical_bytes,
    canonicalize,
    sha256_hex,
)


class TestHappyPath(unittest.TestCase):
    def test_sorted_keys_and_compact_separators(self) -> None:
        self.assertEqual(canonical_bytes({"b": 1, "a": [1, 2]}), b'{"a":[1,2],"b":1}')

    def test_key_order_does_not_change_output(self) -> None:
        one = canonical_bytes({"x": 1, "y": {"p": 1, "q": 2}})
        two = canonical_bytes({"y": {"q": 2, "p": 1}, "x": 1})
        self.assertEqual(one, two)

    def test_nested_structures(self) -> None:
        value = {"k": [{"z": None, "a": True}, [False, "s"]]}
        self.assertEqual(
            canonical_bytes(value), b'{"k":[{"a":true,"z":null},[false,"s"]]}'
        )

    def test_tuple_serializes_as_array(self) -> None:
        self.assertEqual(canonical_bytes((1, (2, 3))), b"[1,[2,3]]")

    def test_float_values(self) -> None:
        self.assertEqual(canonical_bytes(1.5), b"1.5")
        self.assertEqual(canonical_bytes(-0.0), b"0.0")

    def test_non_ascii_is_escaped_and_ascii_output(self) -> None:
        payload = canonical_bytes({"é": "ü"})
        self.assertEqual(payload, b'{"\\u00e9":"\\u00fc"}')
        payload.decode("ascii")

    def test_canonicalize_returns_payload_and_digest(self) -> None:
        result = canonicalize({"a": 1})
        self.assertIsInstance(result, CanonicalJSON)
        self.assertEqual(result.payload, b'{"a":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"a":1}').hexdigest())

    def test_digest_is_stable_across_equal_inputs(self) -> None:
        self.assertEqual(
            canonicalize({"a": [1], "b": 2}).sha256,
            canonicalize({"b": 2, "a": [1]}).sha256,
        )

    def test_digest_changes_with_value(self) -> None:
        self.assertNotEqual(canonicalize({"a": 1}).sha256, canonicalize({"a": 2}).sha256)

    def test_result_is_frozen(self) -> None:
        result = canonicalize(1)
        with self.assertRaises(FrozenInstanceError):
            result.payload = b"2"  # type: ignore[misc]

    def test_round_trips_through_json(self) -> None:
        value = {"s": "x\ny", "n": [1, 2.5, None], "b": False}
        self.assertEqual(json.loads(canonical_bytes(value)), value)


class TestEmptyAndBoundaryValues(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_bytes({}), b"{}")
        self.assertEqual(canonical_bytes([]), b"[]")
        self.assertEqual(canonical_bytes(()), b"[]")

    def test_empty_string_and_scalars(self) -> None:
        self.assertEqual(canonical_bytes(""), b'""')
        self.assertEqual(canonical_bytes(None), b"null")
        self.assertEqual(canonical_bytes(0), b"0")
        self.assertEqual(canonical_bytes(False), b"false")

    def test_empty_key_is_allowed(self) -> None:
        self.assertEqual(canonical_bytes({"": 1}), b'{"":1}')

    def test_large_integer_is_exact(self) -> None:
        big = 2**200 + 1
        self.assertEqual(canonical_bytes(big), str(big).encode("ascii"))

    def test_integer_with_too_many_digits_is_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes(10**5000)

    def test_huge_float_is_finite_and_allowed(self) -> None:
        self.assertEqual(canonical_bytes(1e308), json.dumps(1e308).encode("ascii"))

    def test_max_depth_boundary(self) -> None:
        nested = [[]]  # depth 2
        canonical_bytes(nested, max_depth=2)
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes(nested, max_depth=1)

    def test_default_depth_is_enforced(self) -> None:
        value: list = []
        for _ in range(DEFAULT_MAX_DEPTH):
            value = [value]
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes(value)

    def test_max_depth_zero_rejects_containers_only(self) -> None:
        self.assertEqual(canonical_bytes(5, max_depth=0), b"5")
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes([], max_depth=0)


class TestInvalidInput(unittest.TestCase):
    def test_nan_is_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes(float("nan"))

    def test_infinity_is_rejected(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes({"x": [value]})

    def test_non_string_keys_are_rejected(self) -> None:
        for key in (1, None, (1, 2), b"k", 1.5):
            with self.subTest(key=key):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes({key: 1})

    def test_unsupported_types_are_rejected(self) -> None:
        for value in (set(), {1}, b"bytes", object(), bytearray(b"x"), 1j):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes(value)

    def test_nested_set_is_rejected_with_domain_error(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes({"a": [{1, 2}]})
        self.assertEqual(canonical_bytes({"a": [[1]]}), b'{"a":[[1]]}')

    def test_subclasses_are_rejected(self) -> None:
        class Code(IntEnum):
            A = 1

        class Text(str):
            pass

        for value in (Code.A, Text("x"), {"a": Code.A}):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes(value)

    def test_lone_surrogate_is_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes("\ud800")
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes({"\udfff": 1})

    def test_cycles_are_rejected(self) -> None:
        cyclic_list: list = []
        cyclic_list.append(cyclic_list)
        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict
        for value in (cyclic_list, cyclic_dict):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes(value)

    def test_shared_non_cyclic_references_are_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonical_bytes({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')

    def test_invalid_max_depth_is_rejected(self) -> None:
        for depth in (-1, 1.0, "3", None, True):
            with self.subTest(depth=depth):
                with self.assertRaises(CanonicalJSONError):
                    canonical_bytes(1, max_depth=depth)
                with self.assertRaises(CanonicalJSONError):
                    canonicalize(1, max_depth=depth)

    def test_canonical_json_rejects_bad_fields(self) -> None:
        good = canonicalize({"a": 1})
        with self.assertRaises(CanonicalJSONError):
            CanonicalJSON(payload="{}", sha256=good.sha256)  # type: ignore[arg-type]
        with self.assertRaises(CanonicalJSONError):
            CanonicalJSON(payload=good.payload, sha256="0" * 63)
        with self.assertRaises(CanonicalJSONError):
            CanonicalJSON(payload=good.payload, sha256="0" * 64)

    def test_sha256_hex_rejects_non_bytes(self) -> None:
        for data in ("text", bytearray(b"x"), None, 1):
            with self.subTest(data=data):
                with self.assertRaises(CanonicalJSONError):
                    sha256_hex(data)  # type: ignore[arg-type]

    def test_sha256_hex_matches_hashlib(self) -> None:
        self.assertEqual(sha256_hex(b"abc"), hashlib.sha256(b"abc").hexdigest())


if __name__ == "__main__":
    unittest.main()
