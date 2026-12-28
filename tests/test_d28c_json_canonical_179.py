import dataclasses
import hashlib
import json
import unittest

from repo_ready.d28c_json_canonical_179 import (
    DEFAULT_MAX_DEPTH,
    MAX_DEPTH_LIMIT,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_bytes,
    canonical_document,
    canonical_sha256,
    canonical_text,
)


class TestHappyPath(unittest.TestCase):
    def test_sorts_keys_and_uses_compact_separators(self) -> None:
        self.assertEqual(canonical_text({"b": 1, "a": [1, 2]}), '{"a":[1,2],"b":1}')

    def test_key_order_does_not_change_bytes(self) -> None:
        first = {"x": 1, "y": {"p": True, "q": None}}
        second = {"y": {"q": None, "p": True}, "x": 1}
        self.assertEqual(canonical_bytes(first), canonical_bytes(second))

    def test_nested_structures(self) -> None:
        value = {"a": [{"z": 1, "y": [None, False]}], "b": {"c": {"d": "e"}}}
        self.assertEqual(
            canonical_text(value),
            '{"a":[{"y":[null,false],"z":1}],"b":{"c":{"d":"e"}}}',
        )

    def test_tuple_is_encoded_as_array(self) -> None:
        self.assertEqual(canonical_text((1, "a")), '[1,"a"]')

    def test_bytes_are_utf8(self) -> None:
        self.assertEqual(canonical_bytes({"k": "é"}), '{"k":"\\u00e9"}'.encode("ascii"))

    def test_sha256_matches_hashlib_of_bytes(self) -> None:
        value = {"a": 1}
        self.assertEqual(
            canonical_sha256(value),
            hashlib.sha256(canonical_bytes(value)).hexdigest(),
        )

    def test_canonical_document_fields(self) -> None:
        doc = canonical_document({"a": 1})
        self.assertIsInstance(doc, CanonicalDocument)
        self.assertEqual(doc.data, b'{"a":1}')
        self.assertEqual(doc.sha256, hashlib.sha256(b'{"a":1}').hexdigest())

    def test_output_round_trips_through_json(self) -> None:
        value = {"s": "line\nquote\"", "f": 1.5, "n": -3, "l": [True, None]}
        self.assertEqual(json.loads(canonical_text(value)), value)


class TestEmptyAndBoundaryValues(unittest.TestCase):
    def test_empty_dict(self) -> None:
        self.assertEqual(canonical_text({}), "{}")

    def test_empty_list_and_tuple(self) -> None:
        self.assertEqual(canonical_text([]), "[]")
        self.assertEqual(canonical_text(()), "[]")

    def test_empty_string_key_and_value(self) -> None:
        self.assertEqual(canonical_text({"": ""}), '{"":""}')

    def test_scalar_top_level_values(self) -> None:
        self.assertEqual(canonical_text(None), "null")
        self.assertEqual(canonical_text(True), "true")
        self.assertEqual(canonical_text(False), "false")
        self.assertEqual(canonical_text(0), "0")
        self.assertEqual(canonical_text(""), '""')

    def test_negative_zero_equals_zero(self) -> None:
        self.assertEqual(canonical_text(-0.0), "0.0")
        self.assertEqual(canonical_bytes([-0.0]), canonical_bytes([0.0]))

    def test_float_repr_is_shortest_round_trip(self) -> None:
        self.assertEqual(canonical_text(0.1), "0.1")
        self.assertEqual(canonical_text(1e300), "1e+300")

    def test_large_finite_float_is_accepted(self) -> None:
        self.assertEqual(canonical_text(1.7976931348623157e308), "1.7976931348623157e+308")

    def test_smallest_subnormal_is_accepted(self) -> None:
        self.assertEqual(canonical_text(5e-324), "5e-324")

    def test_large_integer_is_exact(self) -> None:
        big = 2**200
        self.assertEqual(canonical_text(big), str(big))

    def test_negative_integer(self) -> None:
        self.assertEqual(canonical_text(-(2**70)), str(-(2**70)))

    def test_max_depth_boundary_accepted(self) -> None:
        nested: object = "leaf"
        for _ in range(3):
            nested = [nested]
        self.assertEqual(canonical_text(nested, max_depth=3), '[[["leaf"]]]')

    def test_max_depth_one_more_than_allowed_is_rejected(self) -> None:
        nested: object = "leaf"
        for _ in range(4):
            nested = [nested]
        with self.assertRaises(CanonicalJSONError):
            canonical_text(nested, max_depth=3)

    def test_default_max_depth_constant(self) -> None:
        nested: object = 0
        for _ in range(DEFAULT_MAX_DEPTH):
            nested = [nested]
        canonical_text(nested)
        with self.assertRaises(CanonicalJSONError):
            canonical_text([nested])

    def test_max_depth_limit_accepted_and_exceeded(self) -> None:
        nested: object = 0
        for _ in range(MAX_DEPTH_LIMIT):
            nested = [nested]
        canonical_text(nested, max_depth=MAX_DEPTH_LIMIT)
        with self.assertRaises(ValueError):
            canonical_text(nested, max_depth=MAX_DEPTH_LIMIT + 1)


class TestNonFiniteFloats(unittest.TestCase):
    def test_nan_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_text(float("nan"))

    def test_positive_infinity_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_text(float("inf"))

    def test_negative_infinity_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_bytes({"a": [1, float("-inf")]})

    def test_nan_nested_in_tuple_rejected(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_sha256(({"k": float("nan")},))


class TestMalformedRecords(unittest.TestCase):
    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text({1: "a"})

    def test_mixed_key_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text({"1": "a", 1: "b"})

    def test_tuple_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text({("a", "b"): 1})

    def test_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text({1, 2})

    def test_set_nested_in_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text([[1], {2}])

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text(b"raw")

    def test_arbitrary_object_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text({"a": object()})

    def test_complex_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text(1j)

    def test_cycle_in_dict_rejected(self) -> None:
        value: dict = {}
        value["self"] = value
        with self.assertRaises(CanonicalJSONError):
            canonical_text(value)

    def test_cycle_in_list_rejected(self) -> None:
        value: list = []
        value.append(value)
        with self.assertRaises(CanonicalJSONError):
            canonical_text(value)

    def test_shared_but_acyclic_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonical_text({"a": shared, "b": shared}), '{"a":[1],"b":[1]}')

    def test_list_containing_list_is_not_a_set_error(self) -> None:
        self.assertEqual(canonical_text([[1, [2]], [3]]), "[[1,[2]],[3]]")


class TestArgumentValidation(unittest.TestCase):
    def test_max_depth_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text([], max_depth=2.0)

    def test_max_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text([], max_depth=True)

    def test_max_depth_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_bytes([], max_depth=None)

    def test_max_depth_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_text([], max_depth=0)

    def test_max_depth_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_sha256([], max_depth=-1)

    def test_max_depth_too_large_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_document([], max_depth=MAX_DEPTH_LIMIT + 1)


class TestCanonicalDocumentValidation(unittest.TestCase):
    def test_document_is_frozen(self) -> None:
        doc = canonical_document([1])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.sha256 = "0" * 64  # type: ignore[misc]

    def test_data_must_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalDocument(data="{}", sha256=hashlib.sha256(b"{}").hexdigest())

    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            CanonicalDocument(data=b"{}", sha256=b"x" * 64)

    def test_sha256_must_be_64_lowercase_hex(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalDocument(data=b"{}", sha256="A" * 64)
        with self.assertRaises(ValueError):
            CanonicalDocument(data=b"{}", sha256="ab")

    def test_sha256_must_match_data(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalDocument(data=b"{}", sha256="0" * 64)


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        value = {"k": [1, 2.5, "é", None, {"z": False}]}
        self.assertEqual(canonical_bytes(value), canonical_bytes(value))

    def test_unicode_keys_sorted_by_code_point(self) -> None:
        self.assertEqual(canonical_text({"é": 1, "z": 2, "A": 3}), '{"A":3,"z":2,"\\u00e9":1}')

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonical_text("\x01\n"), '"\\u0001\\n"')


if __name__ == "__main__":
    unittest.main()
