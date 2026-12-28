import dataclasses
import hashlib
import json
import unittest

from repo_ready.d28c_json_canonical_049 import (
    DEFAULT_MAX_DEPTH,
    MAX_SAFE_INTEGER,
    CanonicalDocument,
    canonical_document,
    canonical_json_bytes,
    canonical_json_sha256,
)


class _IntSub(int):
    pass


class _StrSub(str):
    pass


class TestHappyPath(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_json_bytes({}), b"{}")
        self.assertEqual(canonical_json_bytes([]), b"[]")
        self.assertEqual(canonical_json_bytes(()), b"[]")

    def test_scalars(self) -> None:
        self.assertEqual(canonical_json_bytes(None), b"null")
        self.assertEqual(canonical_json_bytes(True), b"true")
        self.assertEqual(canonical_json_bytes(False), b"false")
        self.assertEqual(canonical_json_bytes(0), b"0")
        self.assertEqual(canonical_json_bytes(-7), b"-7")
        self.assertEqual(canonical_json_bytes(1.5), b"1.5")
        self.assertEqual(canonical_json_bytes("a"), b'"a"')

    def test_keys_sorted_and_no_whitespace(self) -> None:
        self.assertEqual(
            canonical_json_bytes({"b": 1, "a": {"d": [1, 2], "c": None}}),
            b'{"a":{"c":null,"d":[1,2]},"b":1}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"x": 1, "y": [{"p": 1, "q": 2}]}
        second = {"y": [{"q": 2, "p": 1}], "x": 1}
        self.assertEqual(canonical_json_bytes(first), canonical_json_bytes(second))

    def test_tuple_and_list_encode_identically(self) -> None:
        self.assertEqual(canonical_json_bytes((1, (2, 3))), canonical_json_bytes([1, [2, 3]]))

    def test_non_ascii_is_utf8_not_escaped(self) -> None:
        self.assertEqual(canonical_json_bytes({"k": "é"}), '{"k":"é"}'.encode("utf-8"))

    def test_output_is_valid_json_that_round_trips(self) -> None:
        value = {"a": [1, 2.5, "x", None, True], "b": {"c": "d"}}
        self.assertEqual(json.loads(canonical_json_bytes(value).decode("utf-8")), value)

    def test_negative_zero_normalized(self) -> None:
        self.assertEqual(canonical_json_bytes(-0.0), canonical_json_bytes(0.0))
        self.assertEqual(canonical_json_bytes(-0.0), b"0.0")

    def test_safe_integer_boundaries_accepted(self) -> None:
        self.assertEqual(canonical_json_bytes(MAX_SAFE_INTEGER), str(MAX_SAFE_INTEGER).encode())
        self.assertEqual(canonical_json_bytes(-MAX_SAFE_INTEGER), str(-MAX_SAFE_INTEGER).encode())

    def test_max_depth_boundary_accepted(self) -> None:
        value: object = 1
        for _ in range(3):
            value = [value]
        self.assertEqual(canonical_json_bytes(value, max_depth=4), b"[[[1]]]")

    def test_default_max_depth_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 64)


class TestDigest(unittest.TestCase):
    def test_sha256_matches_hashlib_over_canonical_bytes(self) -> None:
        value = {"z": [1, 2], "a": "b"}
        expected = hashlib.sha256(b'{"a":"b","z":[1,2]}').hexdigest()
        self.assertEqual(canonical_json_sha256(value), expected)

    def test_digest_stable_across_key_order(self) -> None:
        self.assertEqual(
            canonical_json_sha256({"a": 1, "b": 2}),
            canonical_json_sha256({"b": 2, "a": 1}),
        )

    def test_digest_changes_with_value(self) -> None:
        self.assertNotEqual(canonical_json_sha256({"a": 1}), canonical_json_sha256({"a": 2}))

    def test_digest_is_64_lowercase_hex(self) -> None:
        digest = canonical_json_sha256([])
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())
        int(digest, 16)

    def test_document_is_frozen_dataclass(self) -> None:
        doc = canonical_document({"a": 1})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.payload, b'{"a":1}')
        self.assertEqual(doc.sha256, hashlib.sha256(b'{"a":1}').hexdigest())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.sha256 = "x"  # type: ignore[misc]


class TestNonFiniteRejection(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes(float("nan"))

    def test_infinity_rejected(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    canonical_json_bytes(value)

    def test_nested_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"a": [1, {"b": float("nan")}]})


class TestIntegerBoundaries(unittest.TestCase):
    def test_beyond_safe_integer_rejected(self) -> None:
        for value in (MAX_SAFE_INTEGER + 1, -MAX_SAFE_INTEGER - 1, 10**400, -(10**400)):
            with self.subTest(value=value if abs(value) < 10**20 else "huge"):
                with self.assertRaises(ValueError):
                    canonical_json_bytes(value)

    def test_huge_integer_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_sha256(10**5000)


class TestStructureErrors(unittest.TestCase):
    def test_cycle_in_list_rejected(self) -> None:
        value: list = []
        value.append(value)
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_cycle_in_dict_rejected(self) -> None:
        value: dict = {}
        value["self"] = value
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_shared_but_acyclic_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonical_json_bytes({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')

    def test_depth_over_limit_rejected(self) -> None:
        value: object = 1
        for _ in range(4):
            value = [value]
        with self.assertRaises(ValueError):
            canonical_json_bytes(value, max_depth=4)

    def test_very_deep_structure_rejected_without_recursion_error(self) -> None:
        value: object = 1
        for _ in range(5000):
            value = [value]
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_non_str_key_rejected(self) -> None:
        for key in (1, None, (1,), b"k"):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    canonical_json_bytes({key: 1})

    def test_lone_surrogate_in_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"\ud800": 1})

    def test_lone_surrogate_in_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes("\udfff")


class TestTypeErrors(unittest.TestCase):
    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", {1, 2}, object(), 1 + 2j, bytearray(b"x")):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(TypeError):
                    canonical_json_bytes(value)

    def test_nested_unsupported_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({"a": [1, {2}]})

    def test_subclasses_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes(_IntSub(1))
        with self.assertRaises(TypeError):
            canonical_json_bytes(_StrSub("x"))

    def test_list_holding_list_as_dict_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({("a",): 1})

    def test_max_depth_wrong_types_rejected(self) -> None:
        for bad in (None, 2.0, "3", True, [4]):
            with self.subTest(max_depth=bad):
                with self.assertRaises(TypeError):
                    canonical_json_bytes(1, max_depth=bad)

    def test_max_depth_out_of_range_rejected(self) -> None:
        for bad in (0, -1, 1001):
            with self.subTest(max_depth=bad):
                with self.assertRaises(ValueError):
                    canonical_json_bytes(1, max_depth=bad)

    def test_digest_helpers_validate_too(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_sha256(float("inf"))
        with self.assertRaises(TypeError):
            canonical_document({1: 2})


class TestEdgeCases(unittest.TestCase):
    def test_empty_string_key_and_value(self) -> None:
        self.assertEqual(canonical_json_bytes({"": ""}), b'{"":""}')

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonical_json_bytes("\n"), b'"\\n"')

    def test_deep_but_valid_nesting(self) -> None:
        value: object = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            value = [value]
        self.assertEqual(canonical_json_bytes(value).count(b"["), DEFAULT_MAX_DEPTH)

    def test_repeated_calls_are_deterministic(self) -> None:
        value = {"k": [1, "two", 3.0, None]}
        self.assertEqual(canonical_json_bytes(value), canonical_json_bytes(value))


if __name__ == "__main__":
    unittest.main()
