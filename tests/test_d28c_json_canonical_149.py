import dataclasses
import hashlib
import unittest

from repo_ready.d28c_json_canonical_149 import (
    DEFAULT_MAX_DEPTH,
    MAX_INT_BITS,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonicalize,
)


def _bytes(value, **kw) -> bytes:
    return canonicalize(value, **kw).payload


class TestHappyPath(unittest.TestCase):
    def test_sorted_compact_output(self) -> None:
        self.assertEqual(_bytes({"b": 1, "a": [1, 2]}), b'{"a":[1,2],"b":1}')

    def test_key_order_independent(self) -> None:
        a = {"x": 1, "y": {"p": 1, "q": 2}}
        b = {"y": {"q": 2, "p": 1}, "x": 1}
        self.assertEqual(_bytes(a), _bytes(b))
        self.assertEqual(canonical_digest(a), canonical_digest(b))

    def test_nested_structures(self) -> None:
        value = {"k": [{"z": None, "a": True}, [False, "s"]]}
        self.assertEqual(
            _bytes(value), b'{"k":[{"a":true,"z":null},[false,"s"]]}'
        )

    def test_tuple_serialized_as_list(self) -> None:
        self.assertEqual(_bytes((1, (2, 3))), b"[1,[2,3]]")

    def test_list_order_preserved(self) -> None:
        self.assertEqual(_bytes([3, 1, 2]), b"[3,1,2]")

    def test_string_escaping_is_ascii(self) -> None:
        self.assertEqual(_bytes({"é": "\u2603"}), b'{"\\u00e9":"\\u2603"}')

    def test_float_repr_and_negative_zero(self) -> None:
        self.assertEqual(_bytes(1.5), b"1.5")
        self.assertEqual(_bytes(-0.0), b"0.0")
        self.assertEqual(_bytes(0.0), b"0.0")

    def test_returns_document_with_matching_sha256(self) -> None:
        doc = canonicalize({"a": 1})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.sha256, hashlib.sha256(doc.payload).hexdigest())
        self.assertEqual(len(doc.sha256), 64)

    def test_digest_matches_document(self) -> None:
        value = {"a": [1, 2, {"b": "c"}]}
        self.assertEqual(canonical_digest(value), canonicalize(value).sha256)

    def test_digest_is_known_value(self) -> None:
        self.assertEqual(
            canonical_digest({"a": 1}),
            hashlib.sha256(b'{"a":1}').hexdigest(),
        )

    def test_document_is_frozen(self) -> None:
        doc = canonicalize(1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.payload = b"x"  # type: ignore[misc]

    def test_deterministic_repeated_calls(self) -> None:
        value = {"n": [1.25, None, "x"]}
        self.assertEqual(canonicalize(value), canonicalize(value))


class TestEmptyAndBoundaryValues(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(_bytes({}), b"{}")
        self.assertEqual(_bytes([]), b"[]")
        self.assertEqual(_bytes(()), b"[]")

    def test_empty_string_key_and_value(self) -> None:
        self.assertEqual(_bytes({"": ""}), b'{"":""}')

    def test_scalars_at_top_level(self) -> None:
        self.assertEqual(_bytes(None), b"null")
        self.assertEqual(_bytes(True), b"true")
        self.assertEqual(_bytes(False), b"false")
        self.assertEqual(_bytes(0), b"0")
        self.assertEqual(_bytes(""), b'""')

    def test_integer_boundaries(self) -> None:
        big = 2 ** (MAX_INT_BITS - 1) - 1
        self.assertEqual(_bytes(big), str(big).encode("ascii"))
        self.assertEqual(_bytes(-big), str(-big).encode("ascii"))

    def test_integer_over_limit_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize(2**MAX_INT_BITS)
        with self.assertRaises(CanonicalJSONError):
            canonicalize(-(2**MAX_INT_BITS))

    def test_float_extremes_accepted(self) -> None:
        self.assertEqual(_bytes(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(_bytes(5e-324), b"5e-324")

    def test_depth_limit_boundary(self) -> None:
        nested = [[[]]]  # depth 3
        self.assertEqual(_bytes(nested, max_depth=3), b"[[[]]]")
        with self.assertRaises(CanonicalJSONError):
            canonicalize(nested, max_depth=2)

    def test_default_depth_limit(self) -> None:
        value: list = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            value = [value]
        self.assertEqual(len(canonicalize(value).payload), 2 * DEFAULT_MAX_DEPTH)
        with self.assertRaises(CanonicalJSONError):
            canonicalize([value])

    def test_scalar_depth_one_allowed(self) -> None:
        self.assertEqual(_bytes(5, max_depth=1), b"5")


class TestRejectNonFinite(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize(float("nan"))

    def test_infinity_rejected(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize(value)

    def test_nested_non_finite_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize({"a": [1, {"b": float("nan")}]})


class TestInvalidInput(unittest.TestCase):
    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, (1, 2), b"k", 1.0):
            with self.subTest(key=key):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for value in (set(), frozenset(), b"bytes", object(), 1 + 2j, bytearray(b"x")):
            with self.subTest(value=value):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize(value)

    def test_unsupported_nested_type_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize({"a": [set()]})
        with self.assertRaises(CanonicalJSONError):
            canonicalize([[{1, 2}]])

    def test_nested_lists_serialized(self) -> None:
        self.assertEqual(_bytes({"a": [[1], [2]], "b": ([3],)}), b'{"a":[[1],[2]],"b":[[3]]}')

    def test_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonicalize("\ud800")
        with self.assertRaises(CanonicalJSONError):
            canonicalize({"\udfff": 1})

    def test_cycle_rejected(self) -> None:
        cyclic_list: list = []
        cyclic_list.append(cyclic_list)
        with self.assertRaises(CanonicalJSONError):
            canonicalize(cyclic_list)
        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict
        with self.assertRaises(CanonicalJSONError):
            canonicalize(cyclic_dict)

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(_bytes({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')

    def test_invalid_max_depth_rejected(self) -> None:
        for depth in (0, -1, 1.0, "3", None, True):
            with self.subTest(depth=depth):
                with self.assertRaises(CanonicalJSONError):
                    canonicalize({}, max_depth=depth)

    def test_max_depth_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize({}, 3)  # type: ignore[misc]

    def test_digest_propagates_errors(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_digest(float("inf"))
        with self.assertRaises(CanonicalJSONError):
            canonical_digest({1: 2})


if __name__ == "__main__":
    unittest.main()
