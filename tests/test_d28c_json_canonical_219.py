import hashlib
import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_219 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDocument,
    CanonicalJsonError,
    canonical_digest,
    canonical_document,
    canonicalize,
)


def nested_lists(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


class TestCanonicalizeHappyPath(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": 1, "a": [1, 2, {"d": None, "c": True}]}
        self.assertEqual(canonicalize(value), b'{"a":[1,2,{"c":true,"d":null}],"b":1}')

    def test_key_order_does_not_affect_output(self) -> None:
        first = {"x": 1, "y": {"m": 2, "n": 3}}
        second = OrderedDict([("y", OrderedDict([("n", 3), ("m", 2)])), ("x", 1)])
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")

    def test_tuples_serialize_as_arrays(self) -> None:
        self.assertEqual(canonicalize({"t": (1, "a")}), b'{"t":[1,"a"]}')

    def test_scalars(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(False), b"false")
        self.assertEqual(canonicalize(42), b"42")
        self.assertEqual(canonicalize(1.5), b"1.5")
        self.assertEqual(canonicalize("hi"), b'"hi"')

    def test_non_ascii_is_utf8_encoded(self) -> None:
        self.assertEqual(canonicalize({"k": "é☃"}), '{"k":"é☃"}'.encode("utf-8"))

    def test_keys_sorted_by_code_point(self) -> None:
        self.assertEqual(canonicalize({"b": 0, "B": 0, "a": 0, "é": 0}), '{"B":0,"a":0,"b":0,"é":0}'.encode())

    def test_control_characters_are_escaped(self) -> None:
        self.assertEqual(canonicalize("a\nb\"c"), b'"a\\nb\\"c"')

    def test_shared_non_cyclic_references_are_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestCanonicalizeEdgeCases(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(""), b'""')
        self.assertEqual(canonicalize({"": []}), b'{"":[]}')

    def test_large_integers_are_exact(self) -> None:
        self.assertEqual(canonicalize(2**64), b"18446744073709551616")
        self.assertEqual(canonicalize(-(2**63)), b"-9223372036854775808")

    def test_float_boundaries(self) -> None:
        self.assertEqual(canonicalize(0.0), b"0.0")
        self.assertEqual(canonicalize(-0.0), b"-0.0")
        self.assertEqual(canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_depth_at_limit_is_accepted(self) -> None:
        self.assertEqual(canonicalize(nested_lists(3), max_depth=3), b"[[[]]]")
        self.assertEqual(canonicalize(nested_lists(DEFAULT_MAX_DEPTH)).count(b"["), DEFAULT_MAX_DEPTH)

    def test_scalar_ignores_depth(self) -> None:
        self.assertEqual(canonicalize(7, max_depth=1), b"7")

    def test_repeated_calls_are_identical(self) -> None:
        value = {"z": [1.25, {"y": "x"}], "a": None}
        self.assertEqual({canonicalize(value) for _ in range(5)}, {canonicalize(value)})


class TestCanonicalizeInvalidInput(unittest.TestCase):
    def assert_rejected(self, value: object, path: str, fragment: str) -> None:
        with self.assertRaises(CanonicalJsonError) as ctx:
            canonicalize(value)
        self.assertEqual(ctx.exception.path, path)
        self.assertIn(fragment, ctx.exception.reason)

    def test_rejects_nan_and_infinity(self) -> None:
        self.assert_rejected(float("nan"), "$", "non-finite")
        self.assert_rejected({"a": [float("inf")]}, '$["a"][0]', "non-finite")
        self.assert_rejected([float("-inf")], "$[0]", "non-finite")

    def test_rejects_non_string_keys(self) -> None:
        self.assert_rejected({1: "a"}, "$", "must be a str")
        self.assert_rejected({"ok": {None: 1}}, '$["ok"]', "must be a str")
        self.assert_rejected({("a",): 1}, "$", "must be a str")

    def test_rejects_unsupported_types(self) -> None:
        self.assert_rejected({1, 2}, "$", "unsupported type set")
        self.assert_rejected({"b": b"raw"}, '$["b"]', "unsupported type bytes")
        self.assert_rejected([bytearray(b"x")], "$[0]", "unsupported type bytearray")
        self.assert_rejected([object()], "$[0]", "unsupported type object")

    def test_rejects_circular_references(self) -> None:
        loop: list = []
        loop.append(loop)
        self.assert_rejected(loop, "$[0]", "circular")
        cyclic: dict = {"a": {}}
        cyclic["a"]["back"] = cyclic
        self.assert_rejected(cyclic, '$["a"]["back"]', "circular")

    def test_rejects_excess_depth(self) -> None:
        with self.assertRaises(CanonicalJsonError) as ctx:
            canonicalize(nested_lists(4), max_depth=3)
        self.assertEqual(ctx.exception.path, "$[0][0][0]")
        self.assertIn("max_depth=3", str(ctx.exception))

    def test_rejects_invalid_max_depth(self) -> None:
        for bad in (0, -1, True, 2.0, "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                canonicalize({}, max_depth=bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))

    def test_path_quotes_special_keys(self) -> None:
        self.assert_rejected({'we"ird': float("nan")}, '$["we\\"ird"]', "non-finite")


class TestDigests(unittest.TestCase):
    def test_digest_matches_sha256_of_bytes(self) -> None:
        value = {"b": [1, 2], "a": "x"}
        expected = hashlib.sha256(b'{"a":"x","b":[1,2]}').hexdigest()
        self.assertEqual(canonical_digest(value), expected)

    def test_known_digest_of_empty_object(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_is_order_independent(self) -> None:
        self.assertEqual(canonical_digest({"a": 1, "b": 2}), canonical_digest({"b": 2, "a": 1}))
        self.assertNotEqual(canonical_digest([1, 2]), canonical_digest([2, 1]))

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest({"x": float("nan")})

    def test_document_bundles_bytes_and_digest(self) -> None:
        doc = canonical_document({"k": "é"})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.data, '{"k":"é"}'.encode())
        self.assertEqual(doc.text, '{"k":"é"}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.data).hexdigest())
        self.assertEqual(doc, canonical_document({"k": "é"}))

    def test_document_is_frozen(self) -> None:
        doc = canonical_document([])
        with self.assertRaises(FrozenInstanceError):
            doc.sha256 = "0" * 64  # type: ignore[misc]

    def test_document_respects_max_depth(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_document(nested_lists(2), max_depth=1)


if __name__ == "__main__":
    unittest.main()
