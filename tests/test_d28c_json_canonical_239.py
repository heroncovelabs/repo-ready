import hashlib
import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_239 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonical_document,
    canonicalize,
)


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": [1, 2, {"z": None, "a": True}], "a": "x"}
        self.assertEqual(
            canonicalize(value), b'{"a":"x","b":[1,2,{"a":true,"z":null}]}'
        )

    def test_key_order_does_not_change_output(self) -> None:
        first = {"one": 1, "two": {"x": 1, "y": 2}, "three": 3}
        second = {"three": 3, "two": {"y": 2, "x": 1}, "one": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_code_point(self) -> None:
        value = {"b": 1, "B": 2, "é": 3, "a": 4, "10": 5, "9": 6}
        self.assertEqual(
            canonicalize(value), '{"10":5,"9":6,"B":2,"a":4,"b":1,"é":3}'.encode()
        )

    def test_array_order_is_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")

    def test_tuple_serializes_as_array(self) -> None:
        self.assertEqual(canonicalize((1, ("a",))), b'[1,["a"]]')

    def test_empty_containers_and_string(self) -> None:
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
        self.assertEqual(canonicalize(1.5), b"1.5")
        self.assertEqual(canonicalize(-0.0), b"-0.0")

    def test_boundary_numbers(self) -> None:
        self.assertEqual(canonicalize(2**64), b"18446744073709551616")
        self.assertEqual(
            canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308"
        )
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_unicode_is_utf8_not_escaped(self) -> None:
        self.assertEqual(canonicalize("café ☃"), '"café ☃"'.encode())
        self.assertEqual(canonicalize("\U0001f600"), '"\U0001f600"'.encode())

    def test_control_characters_and_quotes_are_escaped(self) -> None:
        self.assertEqual(canonicalize('a"b\\c\n\x01'), b'"a\\"b\\\\c\\n\\u0001"')

    def test_output_round_trips(self) -> None:
        value = {"list": [1, 2.25, "s", None, False], "nested": {"k": {"v": []}}}
        self.assertEqual(json.loads(canonicalize(value)), value)

    def test_shared_non_circular_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')

    def test_depth_limit_boundary(self) -> None:
        self.assertEqual(canonicalize([[[]]], max_depth=3), b"[[[]]]")
        self.assertEqual(canonicalize(5, max_depth=1), b"5")
        with self.assertRaises(CanonicalJSONError) as ctx:
            canonicalize([[[]]], max_depth=2)
        self.assertEqual(ctx.exception.path, "$[0][0]")

    def test_default_depth_limit(self) -> None:
        value: list = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            value = [value]
        canonicalize(value)
        with self.assertRaises(CanonicalJSONError):
            canonicalize([value])


class TestCanonicalizeRejects(unittest.TestCase):
    def assert_rejected(self, value: object, path: str, reason: str) -> None:
        with self.assertRaises(CanonicalJSONError) as ctx:
            canonicalize(value)
        self.assertEqual(ctx.exception.path, path)
        self.assertIn(reason, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_nan(self) -> None:
        self.assert_rejected({"x": float("nan")}, "$.x", "non-finite")

    def test_infinity(self) -> None:
        self.assert_rejected([1, float("inf")], "$[1]", "non-finite")
        self.assert_rejected([float("-inf")], "$[0]", "non-finite")

    def test_non_string_key(self) -> None:
        self.assert_rejected({"ok": {1: "a"}}, "$.ok", "not str")
        self.assert_rejected({None: 1}, "$", "not str")

    def test_unsupported_types(self) -> None:
        self.assert_rejected({"s": {1, 2}}, "$.s", "set")
        self.assert_rejected([b"raw"], "$[0]", "bytes")
        self.assert_rejected(object(), "$", "object")

    def test_lone_surrogate(self) -> None:
        self.assert_rejected(["\ud800"], "$[0]", "Unicode")
        self.assert_rejected({"\udfff": 1}, "$", "Unicode")

    def test_circular_reference(self) -> None:
        loop: list = []
        loop.append(loop)
        self.assert_rejected(loop, "$[0]", "circular")
        obj: dict = {}
        obj["self"] = obj
        self.assert_rejected(obj, "$.self", "circular")

    def test_invalid_max_depth(self) -> None:
        for bad in (0, -1, 1.5, True, "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                canonicalize([], max_depth=bad)  # type: ignore[arg-type]

    def test_error_message_includes_path(self) -> None:
        with self.assertRaises(CanonicalJSONError) as ctx:
            canonicalize({"a": [float("nan")]})
        self.assertTrue(str(ctx.exception).startswith("$.a[0]: "))


class TestDigest(unittest.TestCase):
    def test_digest_matches_sha256_of_bytes(self) -> None:
        value = {"b": 2, "a": [1, "x"]}
        expected = hashlib.sha256(b'{"a":[1,"x"],"b":2}').hexdigest()
        self.assertEqual(canonical_digest(value), expected)

    def test_known_empty_object_digest(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_is_order_independent(self) -> None:
        self.assertEqual(
            canonical_digest({"a": 1, "b": 2}), canonical_digest({"b": 2, "a": 1})
        )
        self.assertNotEqual(canonical_digest([1, 2]), canonical_digest([2, 1]))

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_digest({"x": float("inf")})


class TestCanonicalDocument(unittest.TestCase):
    def test_bundles_bytes_and_digest(self) -> None:
        doc = canonical_document({"z": 1, "a": "é"})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.data, '{"a":"é","z":1}'.encode())
        self.assertEqual(doc.text, '{"a":"é","z":1}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.data).hexdigest())

    def test_is_frozen(self) -> None:
        doc = canonical_document([])
        with self.assertRaises(FrozenInstanceError):
            doc.data = b"{}"  # type: ignore[misc]

    def test_respects_max_depth(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_document([[1]], max_depth=1)


if __name__ == "__main__":
    unittest.main()
