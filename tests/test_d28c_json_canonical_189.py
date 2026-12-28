import dataclasses
import hashlib
import math
import unittest

from repo_ready.d28c_json_canonical_189 import (
    MAX_DEPTH,
    MAX_SAFE_INTEGER,
    MIN_SAFE_INTEGER,
    VARIANT,
    CanonicalDocument,
    canonical_dumps,
    canonical_sha256,
    canonicalize,
    sha256_hex,
    verify_digest,
)

GOOD_DIGEST = "a" * 64


class TestVariant(unittest.TestCase):
    def test_variant_name(self) -> None:
        self.assertEqual(VARIANT, "d28c-189")


class TestCanonicalDumpsHappyPath(unittest.TestCase):
    def test_empty_dict(self) -> None:
        self.assertEqual(canonical_dumps({}), b"{}")

    def test_empty_list(self) -> None:
        self.assertEqual(canonical_dumps([]), b"[]")

    def test_empty_string(self) -> None:
        self.assertEqual(canonical_dumps(""), b'""')

    def test_scalars(self) -> None:
        self.assertEqual(canonical_dumps(None), b"null")
        self.assertEqual(canonical_dumps(True), b"true")
        self.assertEqual(canonical_dumps(False), b"false")
        self.assertEqual(canonical_dumps(0), b"0")
        self.assertEqual(canonical_dumps(-7), b"-7")
        self.assertEqual(canonical_dumps(1.5), b"1.5")
        self.assertEqual(canonical_dumps("x"), b'"x"')

    def test_keys_sorted_and_no_whitespace(self) -> None:
        value = {"b": 1, "a": {"d": [1, 2], "c": None}}
        self.assertEqual(canonical_dumps(value), b'{"a":{"c":null,"d":[1,2]},"b":1}')

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"x": 1, "y": 2, "z": {"p": 1, "q": 2}}
        second = {"z": {"q": 2, "p": 1}, "y": 2, "x": 1}
        self.assertEqual(canonical_dumps(first), canonical_dumps(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonical_dumps([3, 1, 2]), b"[3,1,2]")

    def test_tuple_serializes_as_list(self) -> None:
        self.assertEqual(canonical_dumps((1, "a")), canonical_dumps([1, "a"]))

    def test_key_sort_is_by_code_point(self) -> None:
        # "B" (0x42) sorts before "a" (0x61); "é" (U+00E9) sorts after both.
        self.assertEqual(canonical_dumps({"é": 1, "a": 2, "B": 3}),
                         b'{"B":3,"a":2,"\\u00e9":1}')

    def test_output_is_ascii_with_escapes(self) -> None:
        self.assertEqual(canonical_dumps("é"), b'"\\u00e9"')

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonical_dumps("a\nb\"c"), b'"a\\nb\\"c"')

    def test_lone_surrogate_is_escaped_not_crashing(self) -> None:
        self.assertEqual(canonical_dumps("\ud800"), b'"\\ud800"')

    def test_float_repr_is_deterministic(self) -> None:
        self.assertEqual(canonical_dumps(0.1), b"0.1")
        self.assertEqual(canonical_dumps(1e300), b"1e+300")

    def test_negative_zero_float(self) -> None:
        self.assertEqual(canonical_dumps(-0.0), b"-0.0")

    def test_nested_structure(self) -> None:
        value = {"a": [{"z": True, "y": [None, "s"]}], "b": {}}
        self.assertEqual(canonical_dumps(value),
                         b'{"a":[{"y":[null,"s"],"z":true}],"b":{}}')

    def test_returns_bytes(self) -> None:
        self.assertIsInstance(canonical_dumps({}), bytes)


class TestBoundaries(unittest.TestCase):
    def test_safe_integer_bounds_accepted(self) -> None:
        self.assertEqual(canonical_dumps(MAX_SAFE_INTEGER), str(MAX_SAFE_INTEGER).encode())
        self.assertEqual(canonical_dumps(MIN_SAFE_INTEGER), str(MIN_SAFE_INTEGER).encode())

    def test_integer_above_safe_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_dumps(MAX_SAFE_INTEGER + 1)

    def test_integer_below_safe_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_dumps(MIN_SAFE_INTEGER - 1)

    def test_huge_integer_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            canonical_dumps(10**5000)

    def test_max_depth_accepted(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertTrue(canonical_dumps(value).startswith(b"["))

    def test_depth_over_limit_rejected(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(ValueError):
            canonical_dumps(value)

    def test_very_deep_input_does_not_recurse_unbounded(self) -> None:
        value: dict = {}
        for _ in range(100000):
            value = {"k": value}
        with self.assertRaises(ValueError):
            canonical_dumps(value)

    def test_shared_non_circular_reference_is_allowed(self) -> None:
        shared = [1, 2]
        self.assertEqual(canonical_dumps({"a": shared, "b": shared}),
                         b'{"a":[1,2],"b":[1,2]}')


class TestRejections(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_dumps(float("nan"))

    def test_infinity_rejected(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    canonical_dumps(value)

    def test_nan_nested_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_dumps({"a": [1, {"b": math.nan}]})

    def test_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps({1, 2})

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps(b"x")

    def test_arbitrary_object_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps(object())

    def test_int_subclass_rejected(self) -> None:
        class Num(int):
            pass

        with self.assertRaises(TypeError):
            canonical_dumps(Num(1))

    def test_non_str_key_rejected(self) -> None:
        for key in (1, None, True, ("a",), 1.5):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    canonical_dumps({key: "v"})

    def test_nested_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps({"a": [{1}]})

    def test_set_inside_deep_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_dumps([[[{"x": frozenset([1])}]]])

    def test_circular_list_rejected(self) -> None:
        value: list = []
        value.append(value)
        with self.assertRaises(ValueError):
            canonical_dumps(value)

    def test_circular_dict_rejected(self) -> None:
        value: dict = {}
        value["self"] = value
        with self.assertRaises(ValueError):
            canonical_dumps(value)

    def test_float_subclass_rejected(self) -> None:
        class F(float):
            pass

        with self.assertRaises(TypeError):
            canonical_dumps(F(1.0))

    def test_error_message_does_not_echo_value(self) -> None:
        secret = "s3cret-" + "value"
        with self.assertRaises(TypeError) as ctx:
            canonical_dumps({secret: {1}})
        self.assertNotIn(secret, str(ctx.exception))


class TestSha256(unittest.TestCase):
    def test_empty_dict_digest(self) -> None:
        self.assertEqual(canonical_sha256({}), hashlib.sha256(b"{}").hexdigest())

    def test_digest_matches_payload(self) -> None:
        value = {"a": [1, 2, {"b": None}]}
        self.assertEqual(canonical_sha256(value),
                         hashlib.sha256(canonical_dumps(value)).hexdigest())

    def test_digest_is_order_independent(self) -> None:
        self.assertEqual(canonical_sha256({"a": 1, "b": 2}),
                         canonical_sha256({"b": 2, "a": 1}))

    def test_digest_changes_with_value(self) -> None:
        self.assertNotEqual(canonical_sha256([1]), canonical_sha256([2]))

    def test_digest_format(self) -> None:
        digest = canonical_sha256(None)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())

    def test_sha256_hex_helper(self) -> None:
        self.assertEqual(sha256_hex(b""), hashlib.sha256(b"").hexdigest())

    def test_sha256_hex_rejects_non_bytes(self) -> None:
        for data in ("text", bytearray(b"x"), None, 3):
            with self.subTest(data=data):
                with self.assertRaises(TypeError):
                    sha256_hex(data)

    def test_sha256_hex_rejects_bytes_subclass(self) -> None:
        class B(bytes):
            pass

        with self.assertRaises(TypeError):
            sha256_hex(B(b"x"))


class TestCanonicalDocument(unittest.TestCase):
    def test_canonicalize_bundles_payload_and_digest(self) -> None:
        doc = canonicalize({"b": 1, "a": 2})
        self.assertEqual(doc.payload, b'{"a":2,"b":1}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.payload).hexdigest())
        self.assertTrue(doc.verify())

    def test_canonicalize_propagates_errors(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize(math.inf)
        with self.assertRaises(TypeError):
            canonicalize({1})

    def test_document_is_frozen(self) -> None:
        doc = canonicalize([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.payload = b"[1]"  # type: ignore[misc]

    def test_direct_construction_valid(self) -> None:
        payload = b"[]"
        doc = CanonicalDocument(payload=payload, sha256=hashlib.sha256(payload).hexdigest())
        self.assertTrue(doc.verify())

    def test_mismatched_digest_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalDocument(payload=b"[]", sha256=GOOD_DIGEST)

    def test_payload_must_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalDocument(payload="[]", sha256=GOOD_DIGEST)  # type: ignore[arg-type]

    def test_payload_bytes_subclass_rejected(self) -> None:
        class B(bytes):
            pass

        with self.assertRaises(TypeError):
            CanonicalDocument(payload=B(b"[]"), sha256=GOOD_DIGEST)

    def test_digest_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalDocument(payload=b"[]", sha256=b"x" * 64)  # type: ignore[arg-type]

    def test_digest_must_be_lowercase_hex_64(self) -> None:
        payload = b"[]"
        good = hashlib.sha256(payload).hexdigest()
        for bad in (good.upper(), good[:-1], good + "0", "g" * 64, "", good[:32]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    CanonicalDocument(payload=payload, sha256=bad)


class TestVerifyDigest(unittest.TestCase):
    def test_matching_digest(self) -> None:
        value = {"k": [1, "v"]}
        self.assertTrue(verify_digest(value, canonical_sha256(value)))

    def test_non_matching_digest(self) -> None:
        self.assertFalse(verify_digest({"k": 1}, canonical_sha256({"k": 2})))

    def test_expected_must_be_str(self) -> None:
        for expected in (None, 123, b"x" * 64):
            with self.subTest(expected=expected):
                with self.assertRaises(TypeError):
                    verify_digest({}, expected)  # type: ignore[arg-type]

    def test_expected_format_checked(self) -> None:
        digest = canonical_sha256({})
        for bad in (digest.upper(), digest[:-1], "", "z" * 64):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    verify_digest({}, bad)

    def test_invalid_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            verify_digest(float("nan"), GOOD_DIGEST)


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_identical(self) -> None:
        value = {"z": [1.25, None, True], "a": {"m": "é", "b": -3}}
        results = {canonical_dumps(value) for _ in range(20)}
        self.assertEqual(len(results), 1)

    def test_known_vector(self) -> None:
        self.assertEqual(
            canonical_sha256({"b": [1, 2], "a": "x"}),
            hashlib.sha256(b'{"a":"x","b":[1,2]}').hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
