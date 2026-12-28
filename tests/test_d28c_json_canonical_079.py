import hashlib
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_079 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonicalize,
    canonicalize_document,
)


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": [1, 2.5, None], "a": {"z": True, "y": False}, "c": "x"}
        self.assertEqual(
            canonicalize(value),
            b'{"a":{"y":false,"z":true},"b":[1,2.5,null],"c":"x"}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"one": 1, "two": {"x": 1, "y": 2}}
        second = {"two": {"y": 2, "x": 1}, "one": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")

    def test_tuples_encode_as_arrays(self) -> None:
        self.assertEqual(canonicalize((1, ("a",))), b'[1,["a"]]')

    def test_keys_sort_by_code_point(self) -> None:
        value = {"b": 1, "B": 2, "a": 3, "é": 4, "_": 5}
        self.assertEqual(
            canonicalize(value), '{"B":2,"_":5,"a":3,"b":1,"é":4}'.encode()
        )

    def test_non_ascii_emitted_as_utf8(self) -> None:
        self.assertEqual(canonicalize("café ☃"), '"café ☃"'.encode())

    def test_control_characters_are_escaped(self) -> None:
        self.assertEqual(canonicalize('a"\\\n\t'), b'"a\\"\\\\\\n\\t"')

    def test_empty_inputs(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(""), b'""')
        self.assertEqual(canonicalize({"": []}), b'{"":[]}')

    def test_scalars(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(False), b"false")
        self.assertEqual(canonicalize(0), b"0")
        self.assertEqual(canonicalize(-7), b"-7")

    def test_numeric_boundaries(self) -> None:
        self.assertEqual(canonicalize(2**63), b"9223372036854775808")
        self.assertEqual(canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")
        self.assertEqual(canonicalize(0.1), b"0.1")

    def test_repeated_calls_are_identical(self) -> None:
        value = {"k": [{"n": i} for i in range(5)]}
        self.assertEqual(canonicalize(value), canonicalize(value))

    def test_shared_non_circular_references_are_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestValidation(unittest.TestCase):
    def assert_rejected(self, value: object, fragment: str) -> None:
        with self.assertRaises(CanonicalJSONError) as ctx:
            canonicalize(value)
        self.assertIn(fragment, str(ctx.exception))

    def test_rejects_nan_and_infinity(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                self.assert_rejected(bad, "non-finite float")

    def test_rejects_nested_nan_with_path(self) -> None:
        self.assert_rejected({"a": [1, float("nan")]}, "$['a'][1]")

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, None, True, ("t",)):
            with self.subTest(key=key):
                self.assert_rejected({key: 1}, "is not a string")

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j):
            with self.subTest(bad=bad):
                self.assert_rejected({"x": bad}, "unsupported type")

    def test_rejects_lone_surrogates(self) -> None:
        self.assert_rejected("\ud800", "not valid Unicode")
        self.assert_rejected({"\udfff": 1}, "not valid Unicode")

    def test_rejects_circular_references(self) -> None:
        loop: list[object] = []
        loop.append(loop)
        self.assert_rejected(loop, "circular reference")
        mapping: dict[str, object] = {}
        mapping["self"] = mapping
        self.assert_rejected(mapping, "circular reference")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))


class TestMaxDepth(unittest.TestCase):
    @staticmethod
    def nested(levels: int) -> object:
        value: object = 0
        for _ in range(levels):
            value = [value]
        return value

    def test_depth_at_limit_is_accepted(self) -> None:
        self.assertEqual(canonicalize(self.nested(3), max_depth=3), b"[[[0]]]")

    def test_depth_over_limit_is_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, "max_depth 2"):
            canonicalize(self.nested(3), max_depth=2)

    def test_zero_depth_allows_scalars_only(self) -> None:
        self.assertEqual(canonicalize("s", max_depth=0), b'"s"')
        with self.assertRaises(CanonicalJSONError):
            canonicalize({}, max_depth=0)

    def test_default_depth(self) -> None:
        canonicalize(self.nested(DEFAULT_MAX_DEPTH))
        with self.assertRaises(CanonicalJSONError):
            canonicalize(self.nested(DEFAULT_MAX_DEPTH + 1))

    def test_invalid_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize([], max_depth=-1)
        for bad in (True, 1.0, "3"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                canonicalize([], max_depth=bad)  # type: ignore[arg-type]


class TestDigest(unittest.TestCase):
    def test_digest_matches_sha256_of_bytes(self) -> None:
        value = {"b": 2, "a": 1}
        expected = hashlib.sha256(b'{"a":1,"b":2}').hexdigest()
        self.assertEqual(canonical_digest(value), expected)

    def test_known_digest_of_empty_object(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_is_order_independent(self) -> None:
        self.assertEqual(
            canonical_digest({"x": 1, "y": 2}), canonical_digest({"y": 2, "x": 1})
        )

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_digest([float("inf")])

    def test_document_bundles_bytes_and_digest(self) -> None:
        doc = canonicalize_document({"k": "v"})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.data, b'{"k":"v"}')
        self.assertEqual(doc.text, '{"k":"v"}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.data).hexdigest())

    def test_document_is_frozen(self) -> None:
        doc = canonicalize_document([])
        with self.assertRaises(FrozenInstanceError):
            doc.sha256 = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
