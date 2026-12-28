import hashlib
import unittest

from repo_ready.d28c_json_canonical_169 import (
    MAX_DEPTH,
    CanonicalDocument,
    CanonicalJsonError,
    canonical_digest,
    canonicalize,
    make_document,
    verify_digest,
)

INF = float("inf")
NAN = float("nan")
GOOD_DIGEST = "0" * 64


class TestCanonicalizeHappyPath(unittest.TestCase):
    def test_scalars(self) -> None:
        cases = [
            (None, b"null"),
            (True, b"true"),
            (False, b"false"),
            (0, b"0"),
            (-17, b"-17"),
            (1.5, b"1.5"),
            ("a", b'"a"'),
            ("", b'""'),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(canonicalize(value), expected)

    def test_keys_sorted_and_compact(self) -> None:
        self.assertEqual(canonicalize({"b": 1, "a": [1, 2]}), b'{"a":[1,2],"b":1}')

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"x": {"p": 1, "q": 2}, "y": [3]}
        second = {"y": [3], "x": {"q": 2, "p": 1}}
        self.assertEqual(canonicalize(first), canonicalize(second))
        self.assertEqual(canonical_digest(first), canonical_digest(second))

    def test_tuple_serializes_as_array(self) -> None:
        self.assertEqual(canonicalize((1, "a")), canonicalize([1, "a"]))

    def test_key_order_is_by_code_point(self) -> None:
        self.assertEqual(canonicalize({"B": 1, "a": 2, "_": 3}), b'{"B":1,"_":3,"a":2}')

    def test_non_ascii_is_escaped(self) -> None:
        out = canonicalize({"é": "☃"})
        self.assertTrue(out.isascii())
        self.assertEqual(out, b'{"\\u00e9":"\\u2603"}')

    def test_negative_zero_normalized(self) -> None:
        self.assertEqual(canonicalize(-0.0), canonicalize(0.0))
        self.assertEqual(canonicalize([-0.0]), b"[0.0]")

    def test_large_and_small_numbers(self) -> None:
        self.assertEqual(canonicalize(10**30), b"1" + b"0" * 30)
        self.assertEqual(canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize({"a": {}, "b": []}), b'{"a":{},"b":[]}')

    def test_nested_structure(self) -> None:
        value = {"z": [{"k": None, "a": True}], "a": {"n": [1.25, "s"]}}
        self.assertEqual(
            canonicalize(value),
            b'{"a":{"n":[1.25,"s"]},"z":[{"a":true,"k":null}]}',
        )

    def test_depth_limit_boundary_accepted(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH):
            value = [value]
        self.assertEqual(canonicalize(value)[:1], b"[")

    def test_shared_but_acyclic_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestDigestAndDocument(unittest.TestCase):
    def test_digest_matches_hashlib(self) -> None:
        value = {"a": [1, 2, 3]}
        expected = hashlib.sha256(canonicalize(value)).hexdigest()
        self.assertEqual(canonical_digest(value), expected)
        self.assertEqual(len(expected), 64)

    def test_known_digest_of_empty_object(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            hashlib.sha256(b"{}").hexdigest(),
        )

    def test_make_document(self) -> None:
        doc = make_document({"b": 2, "a": 1})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.payload, b'{"a":1,"b":2}')
        self.assertEqual(doc.sha256, hashlib.sha256(doc.payload).hexdigest())

    def test_document_is_frozen(self) -> None:
        doc = make_document([])
        with self.assertRaises(AttributeError):
            doc.payload = b"x"  # type: ignore[misc]

    def test_document_rejects_bad_fields(self) -> None:
        good = make_document(1)
        with self.assertRaises(CanonicalJsonError):
            CanonicalDocument(payload="1", sha256=good.sha256)  # type: ignore[arg-type]
        with self.assertRaises(CanonicalJsonError):
            CanonicalDocument(payload=good.payload, sha256=good.sha256.upper())
        with self.assertRaises(CanonicalJsonError):
            CanonicalDocument(payload=good.payload, sha256=GOOD_DIGEST)
        with self.assertRaises(CanonicalJsonError):
            CanonicalDocument(payload=good.payload, sha256=None)  # type: ignore[arg-type]

    def test_verify_digest_true_and_false(self) -> None:
        value = {"a": 1}
        digest = canonical_digest(value)
        self.assertTrue(verify_digest(value, digest))
        self.assertFalse(verify_digest({"a": 2}, digest))
        self.assertFalse(verify_digest(value, GOOD_DIGEST))

    def test_verify_digest_rejects_malformed_expected(self) -> None:
        for bad in ("", "abc", "0" * 63, "0" * 65, "G" * 64, "A" * 64, None, 5, b"0" * 64):
            with self.subTest(expected=bad):
                with self.assertRaises(CanonicalJsonError):
                    verify_digest({}, bad)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))

    def test_non_finite_floats_rejected(self) -> None:
        for value in (NAN, INF, -INF):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJsonError):
                    canonicalize(value)
                with self.assertRaises(CanonicalJsonError):
                    canonicalize({"x": [value]})

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", {1, 2}, frozenset(), object(), 1j, range(3)):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJsonError):
                    canonicalize(value)

    def test_list_inside_set_like_values_rejected_without_hash_error(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonicalize({"a": {"nested"}})
        with self.assertRaises(CanonicalJsonError):
            canonicalize([[1], {2}])

    def test_subclasses_rejected(self) -> None:
        class MyStr(str):
            pass

        class MyInt(int):
            pass

        class MyDict(dict):
            pass

        for value in (MyStr("a"), MyInt(1), MyDict()):
            with self.subTest(type=type(value).__name__):
                with self.assertRaises(CanonicalJsonError):
                    canonicalize(value)

    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, (1,), 1.0):
            with self.subTest(key=key):
                with self.assertRaises(CanonicalJsonError):
                    canonicalize({key: 1})

    def test_lone_surrogates_rejected(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonicalize("\ud800")
        with self.assertRaises(CanonicalJsonError):
            canonicalize({"\udfff": 1})

    def test_cycles_rejected(self) -> None:
        cyclic_list: list = []
        cyclic_list.append(cyclic_list)
        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict
        for value in (cyclic_list, cyclic_dict):
            with self.subTest(kind=type(value).__name__):
                with self.assertRaises(CanonicalJsonError):
                    canonicalize(value)

    def test_depth_limit_exceeded(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(CanonicalJsonError):
            canonicalize(value)

    def test_invalid_input_does_not_affect_later_calls(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonicalize({"a": NAN})
        self.assertEqual(canonicalize({"a": 1}), b'{"a":1}')

    def test_digest_helpers_propagate_errors(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest({1: 2})
        with self.assertRaises(CanonicalJsonError):
            make_document({"x": object()})
        with self.assertRaises(CanonicalJsonError):
            verify_digest({"x": INF}, GOOD_DIGEST)

    def test_huge_integer_is_not_converted_to_float(self) -> None:
        # Integers are never routed through float(); a large one is serialized exactly.
        big = 10**400
        self.assertEqual(canonicalize(big), str(big).encode("ascii"))


if __name__ == "__main__":
    unittest.main()
