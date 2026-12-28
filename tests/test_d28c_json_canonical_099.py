import hashlib
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_099 import (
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


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": 1, "a": [True, False, None], "c": {"z": "x", "y": 2.5}}
        self.assertEqual(
            canonicalize(value),
            b'{"a":[true,false,null],"b":1,"c":{"y":2.5,"z":"x"}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"x": 1, "y": {"b": 2, "a": 3}}
        second = {"y": {"a": 3, "b": 2}, "x": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_keys_sorted_by_code_point(self) -> None:
        value = {"b": 0, "B": 0, "a": 0, "é": 0, "10": 0, "9": 0}
        self.assertEqual(
            canonicalize(value).decode("utf-8"),
            '{"10":0,"9":0,"B":0,"a":0,"b":0,"é":0}',
        )

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(()), b"[]")
        self.assertEqual(canonicalize({"": ""}), b'{"":""}')

    def test_scalars(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(0), b"0")
        self.assertEqual(canonicalize(-7), b"-7")
        self.assertEqual(canonicalize("hi"), b'"hi"')

    def test_tuple_is_array(self) -> None:
        self.assertEqual(canonicalize({"t": (1, (2, 3))}), b'{"t":[1,[2,3]]}')

    def test_boundary_numbers(self) -> None:
        big = 2**64 + 1
        self.assertEqual(canonicalize(big), str(big).encode("ascii"))
        self.assertEqual(canonicalize(-0.0), b"-0.0")
        self.assertEqual(canonicalize(1e308), b"1e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_unicode_emitted_as_utf8(self) -> None:
        self.assertEqual(canonicalize("é☃"), '"é☃"'.encode("utf-8"))

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonicalize('a"\\\n\x00'), b'"a\\"\\\\\\n\\u0000"')

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize([shared, shared]), b"[[1],[1]]")

    def test_depth_limit_boundary(self) -> None:
        self.assertEqual(canonicalize(nested_lists(DEFAULT_MAX_DEPTH))[:2], b"[[")
        with self.assertRaises(CanonicalJsonError):
            canonicalize(nested_lists(DEFAULT_MAX_DEPTH + 1))

    def test_custom_max_depth(self) -> None:
        self.assertEqual(canonicalize(1, max_depth=0), b"1")
        with self.assertRaises(CanonicalJsonError):
            canonicalize([], max_depth=0)
        self.assertEqual(canonicalize([[]], max_depth=2), b"[[]]")
        with self.assertRaisesRegex(CanonicalJsonError, r"\$\[0\]\[0\]"):
            canonicalize([[[]]], max_depth=2)

    def test_output_is_repeatable(self) -> None:
        value = {"k": [{"b": 1, "a": 2}] * 3, "n": None}
        self.assertEqual(len({canonicalize(value) for _ in range(5)}), 1)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "non-finite"):
                    canonicalize({"a": [bad]})

    def test_error_reports_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\.a\[1\]\.b:"):
            canonicalize({"a": [0, {"b": float("nan")}]})

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, None, True, ("a",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(CanonicalJsonError, "not a str"):
                    canonicalize({key: 1})

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                    canonicalize([bad])

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            canonicalize("\ud800")
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            canonicalize({"\udfff": 1})

    def test_rejects_cycles(self) -> None:
        loop: list = []
        loop.append(loop)
        with self.assertRaisesRegex(CanonicalJsonError, "circular"):
            canonicalize(loop)
        node: dict = {}
        node["self"] = node
        with self.assertRaisesRegex(CanonicalJsonError, r"\$\.self: circular"):
            canonicalize(node)

    def test_rejects_bad_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize([], max_depth=-1)
        with self.assertRaises(TypeError):
            canonicalize([], max_depth=True)
        with self.assertRaises(TypeError):
            canonicalize([], max_depth="3")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


class TestDigest(unittest.TestCase):
    def test_known_digests(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )
        self.assertEqual(
            canonical_digest([]),
            "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        )

    def test_digest_matches_bytes(self) -> None:
        value = {"b": [1, 2.0], "a": "x"}
        self.assertEqual(
            canonical_digest(value),
            hashlib.sha256(canonicalize(value)).hexdigest(),
        )

    def test_digest_independent_of_key_order(self) -> None:
        self.assertEqual(
            canonical_digest({"a": 1, "b": 2}), canonical_digest({"b": 2, "a": 1})
        )
        self.assertNotEqual(canonical_digest({"a": 1}), canonical_digest({"a": 2}))

    def test_digest_rejects_invalid(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest(float("inf"))


class TestCanonicalDocument(unittest.TestCase):
    def test_document_fields(self) -> None:
        doc = canonical_document({"z": 1, "a": "é"})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.data, '{"a":"é","z":1}'.encode("utf-8"))
        self.assertEqual(doc.text, '{"a":"é","z":1}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.data).hexdigest())

    def test_document_is_frozen(self) -> None:
        doc = canonical_document([])
        with self.assertRaises(FrozenInstanceError):
            doc.sha256 = "0" * 64  # type: ignore[misc]

    def test_document_respects_max_depth(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_document([[]], max_depth=1)


if __name__ == "__main__":
    unittest.main()
