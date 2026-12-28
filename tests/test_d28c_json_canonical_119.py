import hashlib
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_119 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonical_document,
    canonicalize,
)


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": 1, "a": [True, False, None], "c": {"z": "x", "y": 2.5}}
        self.assertEqual(
            canonicalize(value),
            b'{"a":[true,false,null],"b":1,"c":{"y":2.5,"z":"x"}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        forward = {"one": 1, "two": {"x": 1, "y": 2}, "three": 3}
        backward = {"three": 3, "two": {"y": 2, "x": 1}, "one": 1}
        self.assertEqual(canonicalize(forward), canonicalize(backward))

    def test_list_order_is_preserved_and_tuples_are_arrays(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")
        self.assertEqual(canonicalize((3, 1, 2)), b"[3,1,2]")

    def test_empty_containers_and_scalars(self) -> None:
        cases = {
            b"{}": {},
            b"[]": [],
            b'""': "",
            b"null": None,
            b"true": True,
            b"0": 0,
            b"0.0": 0.0,
        }
        for expected, value in cases.items():
            with self.subTest(value=value):
                self.assertEqual(canonicalize(value), expected)

    def test_unicode_is_emitted_as_utf8(self) -> None:
        self.assertEqual(canonicalize({"k": "café ☃"}), '{"k":"café ☃"}'.encode("utf-8"))
        self.assertEqual(canonicalize('quote " and \\ and \n'), b'"quote \\" and \\\\ and \\n"')

    def test_keys_sorted_by_code_point(self) -> None:
        self.assertEqual(canonicalize({"b": 0, "B": 0, "a": 0, "é": 0}), '{"B":0,"a":0,"b":0,"é":0}'.encode())

    def test_number_boundaries(self) -> None:
        self.assertEqual(canonicalize(2**63), b"9223372036854775808")
        self.assertEqual(canonicalize(-(2**63)), b"-9223372036854775808")
        self.assertEqual(canonicalize(1e300), b"1e+300")
        self.assertEqual(canonicalize(5e-324), b"5e-324")
        self.assertEqual(canonicalize(0.1), b"0.1")

    def test_negative_zero_is_normalized(self) -> None:
        self.assertEqual(canonicalize(-0.0), b"0.0")
        self.assertEqual(canonicalize({"z": -0.0}), canonicalize({"z": 0.0}))

    def test_shared_non_cyclic_references_are_allowed(self) -> None:
        shared = {"k": 1}
        self.assertEqual(canonicalize([shared, shared]), b'[{"k":1},{"k":1}]')

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(canonicalize(5, max_depth=0), b"5")
        self.assertEqual(canonicalize([1], max_depth=1), b"[1]")
        self.assertEqual(canonicalize([[1]], max_depth=2), b"[[1]]")
        with self.assertRaises(CanonicalJSONError):
            canonicalize([[1]], max_depth=1)
        with self.assertRaises(CanonicalJSONError):
            canonicalize({}, max_depth=0)

    def test_default_max_depth(self) -> None:
        nested: list = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            nested = [nested]
        canonicalize(nested)
        with self.assertRaises(CanonicalJSONError):
            canonicalize([nested])

    def test_is_deterministic_across_calls(self) -> None:
        value = {"list": [{"b": 2, "a": 1}], "n": 1.5}
        self.assertEqual(len({canonicalize(value) for _ in range(5)}), 1)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(CanonicalJSONError):
                canonicalize({"x": [bad]})

    def test_error_names_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJSONError, r"\$\.a\[1\]\.b"):
            canonicalize({"a": [0, {"b": float("nan")}]})

    def test_rejects_non_string_keys(self) -> None:
        for bad in ({1: "x"}, {None: "x"}, {("a",): "x"}, {True: "x"}):
            with self.subTest(bad=bad), self.assertRaises(CanonicalJSONError):
                canonicalize(bad)

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j, {"k": frozenset()}):
            with self.subTest(bad=bad), self.assertRaises(CanonicalJSONError):
                canonicalize(bad)

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize("\ud800")
        with self.assertRaises(CanonicalJSONError):
            canonicalize({"\udfff": 1})

    def test_rejects_cycles(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(CanonicalJSONError, "circular"):
            canonicalize(cyclic)
        mapping: dict = {}
        mapping["self"] = mapping
        with self.assertRaises(CanonicalJSONError):
            canonicalize(mapping)

    def test_rejects_invalid_max_depth(self) -> None:
        for bad in (-1, 1.5, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(CanonicalJSONError):
                canonicalize([], max_depth=bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJSONError, ValueError))

    def test_max_depth_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize([], 3)  # type: ignore[misc]


class TestDigest(unittest.TestCase):
    def test_digest_matches_sha256_of_bytes(self) -> None:
        value = {"b": [1, 2], "a": "x"}
        self.assertEqual(canonical_digest(value), hashlib.sha256(b'{"a":"x","b":[1,2]}').hexdigest())

    def test_known_empty_digests(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )
        self.assertEqual(canonical_digest([]), hashlib.sha256(b"[]").hexdigest())

    def test_digest_is_order_independent(self) -> None:
        self.assertEqual(canonical_digest({"a": 1, "b": 2}), canonical_digest({"b": 2, "a": 1}))
        self.assertNotEqual(canonical_digest([1, 2]), canonical_digest([2, 1]))

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_digest(float("inf"))


class TestCanonicalDocument(unittest.TestCase):
    def test_document_fields(self) -> None:
        document = canonical_document({"é": [1.0]})
        self.assertEqual(document.data, '{"é":[1.0]}'.encode())
        self.assertEqual(document.text, '{"é":[1.0]}')
        self.assertEqual(document.sha256, hashlib.sha256(document.data).hexdigest())
        self.assertEqual(document, CanonicalDocument(data=document.data, sha256=document.sha256))

    def test_document_is_frozen(self) -> None:
        document = canonical_document([])
        with self.assertRaises(FrozenInstanceError):
            document.sha256 = "0"  # type: ignore[misc]

    def test_document_respects_max_depth(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_document([[]], max_depth=1)


if __name__ == "__main__":
    unittest.main()
