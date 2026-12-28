import dataclasses
import unittest

from repo_ready.d28c_json_canonical_039 import (
    MAX_DEPTH,
    CanonicalJson,
    canonical_json_bytes,
    canonicalize,
    sha256_hex,
)


class TestHappyPath(unittest.TestCase):
    def test_sorts_keys_and_compacts_output(self) -> None:
        self.assertEqual(canonical_json_bytes({"b": 1, "a": [1, 2]}), b'{"a":[1,2],"b":1}')

    def test_key_order_does_not_change_bytes(self) -> None:
        one = canonical_json_bytes({"x": 1, "y": {"p": 2, "q": 3}})
        two = canonical_json_bytes({"y": {"q": 3, "p": 2}, "x": 1})
        self.assertEqual(one, two)

    def test_nested_lists_keep_order(self) -> None:
        self.assertEqual(canonical_json_bytes([[2, 1], {"k": []}]), b'[[2,1],{"k":[]}]')

    def test_tuple_serialises_as_array(self) -> None:
        self.assertEqual(canonical_json_bytes((1, "a")), b'[1,"a"]')

    def test_scalars(self) -> None:
        self.assertEqual(canonical_json_bytes(None), b"null")
        self.assertEqual(canonical_json_bytes(True), b"true")
        self.assertEqual(canonical_json_bytes(False), b"false")
        self.assertEqual(canonical_json_bytes(0), b"0")
        self.assertEqual(canonical_json_bytes(1.5), b"1.5")

    def test_non_ascii_is_escaped(self) -> None:
        self.assertEqual(canonical_json_bytes("é"), b'"\\u00e9"')

    def test_output_is_ascii_bytes(self) -> None:
        self.assertIsInstance(canonical_json_bytes({"a": "b"}), bytes)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_json_bytes({}), b"{}")
        self.assertEqual(canonical_json_bytes([]), b"[]")
        self.assertEqual(canonical_json_bytes(()), b"[]")

    def test_empty_string_key_and_value(self) -> None:
        self.assertEqual(canonical_json_bytes({"": ""}), b'{"":""}')

    def test_negative_zero_normalised(self) -> None:
        self.assertEqual(canonical_json_bytes(-0.0), canonical_json_bytes(0.0))
        self.assertEqual(canonical_json_bytes(-0.0), b"0.0")

    def test_large_finite_float(self) -> None:
        self.assertEqual(canonical_json_bytes(1e308), b"1e+308")

    def test_large_int_is_exact(self) -> None:
        big = 2**200
        self.assertEqual(canonical_json_bytes(big), str(big).encode())

    def test_huge_int_beyond_text_limit_is_value_error(self) -> None:
        huge = 10 ** 5000
        with self.assertRaises(ValueError):
            canonical_json_bytes(huge)

    def test_depth_at_limit_is_accepted(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH):
            value = [value]
        self.assertTrue(canonical_json_bytes(value).startswith(b"["))

    def test_depth_beyond_limit_is_rejected(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH + 2):
            value = [value]
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_shared_non_cyclic_references_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonical_json_bytes({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestNonFiniteAndMalformed(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes(float("nan"))

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes(float("inf"))

    def test_negative_infinity_rejected_in_nested(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"a": [1, {"b": float("-inf")}]})

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({1: "a"})

    def test_none_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({None: "a"})

    def test_tuple_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({("a",): 1})

    def test_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({1, 2})

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes(b"x")

    def test_object_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes(object())

    def test_nested_unsupported_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes([{"a": {1j}}])

    def test_cycle_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(ValueError):
            canonical_json_bytes(cyc)

    def test_dict_cycle_rejected(self) -> None:
        cyc: dict = {}
        cyc["self"] = cyc
        with self.assertRaises(ValueError):
            canonical_json_bytes(cyc)

    def test_lone_surrogate_string_is_escaped_not_crashing(self) -> None:
        self.assertEqual(canonical_json_bytes("\ud800"), b'"\\ud800"')


class TestDigest(unittest.TestCase):
    def test_sha256_known_vector(self) -> None:
        self.assertEqual(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_sha256_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(sha256_hex(bytearray(b"abc")), sha256_hex(b"abc"))
        self.assertEqual(sha256_hex(memoryview(b"abc")), sha256_hex(b"abc"))

    def test_sha256_rejects_str(self) -> None:
        with self.assertRaises(TypeError):
            sha256_hex("abc")  # type: ignore[arg-type]

    def test_sha256_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            sha256_hex(None)  # type: ignore[arg-type]

    def test_canonicalize_digest_matches_bytes(self) -> None:
        result = canonicalize({"k": [1, 2]})
        self.assertEqual(result.data, b'{"k":[1,2]}')
        self.assertEqual(result.sha256, sha256_hex(result.data))

    def test_canonicalize_same_value_same_digest(self) -> None:
        self.assertEqual(
            canonicalize({"a": 1, "b": 2}).sha256,
            canonicalize({"b": 2, "a": 1}).sha256,
        )

    def test_canonicalize_different_value_different_digest(self) -> None:
        self.assertNotEqual(canonicalize([1]).sha256, canonicalize([2]).sha256)

    def test_canonicalize_empty_dict(self) -> None:
        result = canonicalize({})
        self.assertEqual(result.data, b"{}")
        self.assertEqual(len(result.sha256), 64)

    def test_canonicalize_propagates_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize(float("nan"))


class TestCanonicalJsonDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        result = canonicalize(1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.data = b"2"  # type: ignore[misc]

    def test_rejects_non_bytes_data(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalJson(data="{}", sha256="0" * 64)  # type: ignore[arg-type]

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalJson(data=b"{}", sha256=None)  # type: ignore[arg-type]

    def test_rejects_malformed_digest_length(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalJson(data=b"{}", sha256="ab")

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalJson(data=b"{}", sha256="A" * 64)

    def test_valid_construction(self) -> None:
        digest = sha256_hex(b"{}")
        self.assertEqual(CanonicalJson(data=b"{}", sha256=digest).sha256, digest)


if __name__ == "__main__":
    unittest.main()
