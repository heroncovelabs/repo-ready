import hashlib
import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_139 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDigest,
    CanonicalJSONError,
    canonical_digest,
    canonicalize,
    sha256_hexdigest,
)


def nested_lists(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": 1, "a": [True, None, "x"], "c": {"z": 0, "y": -1}}
        self.assertEqual(
            canonicalize(value),
            b'{"a":[true,null,"x"],"b":1,"c":{"y":-1,"z":0}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"one": 1, "two": {"x": 1, "y": 2}}
        second = OrderedDict([("two", OrderedDict([("y", 2), ("x", 1)])), ("one", 1)])
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_code_point(self) -> None:
        self.assertEqual(canonicalize({"b": 0, "B": 0, "a": 0, "é": 0}), '{"B":0,"a":0,"b":0,"é":0}'.encode())

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(()), b"[]")
        self.assertEqual(canonicalize({"": ""}), b'{"":""}')

    def test_scalars(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(False), b"false")
        self.assertEqual(canonicalize(0), b"0")
        self.assertEqual(canonicalize("hi"), b'"hi"')

    def test_tuples_become_arrays(self) -> None:
        self.assertEqual(canonicalize({"t": (1, (2, 3))}), b'{"t":[1,[2,3]]}')

    def test_boundary_numbers(self) -> None:
        self.assertEqual(canonicalize(2**64), b"18446744073709551616")
        self.assertEqual(canonicalize(-(2**63)), b"-9223372036854775808")
        self.assertEqual(canonicalize(1.5), b"1.5")
        self.assertEqual(canonicalize(-0.0), b"-0.0")
        self.assertEqual(canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_unicode_is_utf8_not_escaped(self) -> None:
        self.assertEqual(canonicalize("café ☃"), '"café ☃"'.encode("utf-8"))

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonicalize('a"\\\n\x00'), b'"a\\"\\\\\\n\\u0000"')

    def test_shared_reference_is_not_a_cycle(self) -> None:
        shared = [1, 2]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1,2],"b":[1,2]}')

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(canonicalize(nested_lists(3), max_depth=3), b"[[[]]]")
        self.assertEqual(canonicalize(7, max_depth=0), b"7")
        self.assertEqual(canonicalize(nested_lists(DEFAULT_MAX_DEPTH))[:2], b"[[")

    def test_output_is_repeatable(self) -> None:
        value = {"k": [{"b": 2, "a": 1}, 3.25, "s"]}
        self.assertEqual({canonicalize(value) for _ in range(5)}, {canonicalize(value)})


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, value: object, message: str, **kwargs: int) -> None:
        with self.assertRaises(CanonicalJSONError) as ctx:
            canonicalize(value, **kwargs)
        self.assertIn(message, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))

    def test_rejects_nan_and_infinity(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                self.assert_rejected({"x": [bad]}, "$.x[0]: non-finite float")

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, None, True, ("a",), 1.0):
            with self.subTest(key=key):
                self.assert_rejected({key: 1}, "must be str")

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", bytearray(b"x"), object(), 1j, frozenset()):
            with self.subTest(bad=bad):
                self.assert_rejected([bad], "$[0]: unsupported type")

    def test_rejects_lone_surrogates(self) -> None:
        self.assert_rejected({"k": "\ud800"}, "$.k: string is not valid Unicode")
        self.assert_rejected({"\udfff": 1}, "$: string is not valid Unicode")

    def test_rejects_cycles(self) -> None:
        loop: list = []
        loop.append(loop)
        self.assert_rejected(loop, "$[0]: circular reference")
        record: dict = {}
        record["self"] = record
        self.assert_rejected(record, "$.self: circular reference")

    def test_rejects_excessive_depth(self) -> None:
        self.assert_rejected(nested_lists(4), "nesting exceeds max_depth 3", max_depth=3)
        self.assert_rejected([], "nesting exceeds max_depth 0", max_depth=0)
        self.assert_rejected(nested_lists(DEFAULT_MAX_DEPTH + 1), "nesting exceeds max_depth")

    def test_rejects_invalid_max_depth(self) -> None:
        for bad in (-1, True, 1.0, "3", None):
            with self.subTest(bad=bad):
                self.assert_rejected({}, "max_depth must be a non-negative int", max_depth=bad)


class TestDigests(unittest.TestCase):
    def test_known_digest_of_empty_object(self) -> None:
        self.assertEqual(
            sha256_hexdigest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_matches_canonical_bytes(self) -> None:
        value = {"b": [1, 2.5], "a": "x"}
        expected = hashlib.sha256(b'{"a":"x","b":[1,2.5]}').hexdigest()
        self.assertEqual(sha256_hexdigest(value), expected)
        self.assertEqual(
            canonical_digest(value),
            CanonicalDigest(canonical=b'{"a":"x","b":[1,2.5]}', sha256=expected),
        )

    def test_digest_independent_of_key_order(self) -> None:
        self.assertEqual(sha256_hexdigest({"a": 1, "b": 2}), sha256_hexdigest({"b": 2, "a": 1}))

    def test_digest_distinguishes_types(self) -> None:
        digests = {sha256_hexdigest(v) for v in (1, 1.0, "1", True, [1])}
        self.assertEqual(len(digests), 5)

    def test_digest_propagates_validation_errors(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            sha256_hexdigest(float("nan"))
        with self.assertRaises(CanonicalJSONError):
            canonical_digest([[]], max_depth=1)

    def test_canonical_digest_is_frozen(self) -> None:
        result = canonical_digest([])
        with self.assertRaises(FrozenInstanceError):
            result.sha256 = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
