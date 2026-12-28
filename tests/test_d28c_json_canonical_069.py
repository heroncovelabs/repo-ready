import hashlib
import unittest

from repo_ready.d28c_json_canonical_069 import (
    MAX_DEPTH,
    CanonicalJSON,
    canonical_json_bytes,
    canonical_sha256,
    canonicalize,
)


class TestHappyPath(unittest.TestCase):
    def test_empty_containers(self) -> None:
        self.assertEqual(canonical_json_bytes({}), b"{}")
        self.assertEqual(canonical_json_bytes([]), b"[]")

    def test_empty_string(self) -> None:
        self.assertEqual(canonical_json_bytes(""), b'""')

    def test_scalars(self) -> None:
        self.assertEqual(canonical_json_bytes(None), b"null")
        self.assertEqual(canonical_json_bytes(True), b"true")
        self.assertEqual(canonical_json_bytes(False), b"false")
        self.assertEqual(canonical_json_bytes(0), b"0")
        self.assertEqual(canonical_json_bytes(-7), b"-7")
        self.assertEqual(canonical_json_bytes(1.5), b"1.5")

    def test_keys_are_sorted_and_no_whitespace(self) -> None:
        value = {"b": 1, "a": {"d": [1, 2], "c": None}}
        self.assertEqual(canonical_json_bytes(value), b'{"a":{"c":null,"d":[1,2]},"b":1}')

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"x": 1, "y": 2, "z": 3}
        second = {"z": 3, "y": 2, "x": 1}
        self.assertEqual(canonical_json_bytes(first), canonical_json_bytes(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonical_json_bytes([3, 1, 2]), b"[3,1,2]")

    def test_key_order_is_code_point_order(self) -> None:
        self.assertEqual(canonical_json_bytes({"B": 1, "a": 2, "_": 3}), b'{"B":1,"_":3,"a":2}')

    def test_non_ascii_is_escaped(self) -> None:
        self.assertEqual(canonical_json_bytes("é"), b'"\\u00e9"')
        self.assertTrue(canonical_json_bytes({"ключ": "значение"}).isascii())

    def test_negative_zero_is_normalized(self) -> None:
        self.assertEqual(canonical_json_bytes(-0.0), canonical_json_bytes(0.0))
        self.assertEqual(canonical_json_bytes(-0.0), b"0.0")

    def test_str_and_int_subclasses_are_plain(self) -> None:
        class Name(str):
            pass

        class Count(int):
            pass

        self.assertEqual(canonical_json_bytes({Name("k"): Count(3)}), b'{"k":3}')

    def test_big_integer_is_exact(self) -> None:
        big = 10**30 + 1
        self.assertEqual(canonical_json_bytes(big), str(big).encode("ascii"))

    def test_same_value_gives_identical_bytes(self) -> None:
        value = {"list": [1, {"k": "v"}], "n": 2.25}
        self.assertEqual(canonical_json_bytes(value), canonical_json_bytes(value))

    def test_shared_substructure_is_not_a_cycle(self) -> None:
        shared = [1]
        self.assertEqual(canonical_json_bytes({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestCanonicalJSONAndDigest(unittest.TestCase):
    def test_canonicalize_returns_bytes_and_digest(self) -> None:
        result = canonicalize({"a": 1})
        self.assertIsInstance(result, CanonicalJSON)
        self.assertEqual(result.data, b'{"a":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"a":1}').hexdigest())

    def test_canonical_sha256_matches_canonicalize(self) -> None:
        value = {"z": [1, 2.5, None], "a": "text"}
        self.assertEqual(canonical_sha256(value), canonicalize(value).sha256)
        self.assertEqual(len(canonical_sha256(value)), 64)

    def test_digest_is_stable_across_key_order(self) -> None:
        self.assertEqual(canonical_sha256({"a": 1, "b": 2}), canonical_sha256({"b": 2, "a": 1}))

    def test_digest_changes_with_value(self) -> None:
        self.assertNotEqual(canonical_sha256({"a": 1}), canonical_sha256({"a": 2}))

    def test_digest_distinguishes_bool_from_int(self) -> None:
        self.assertNotEqual(canonical_sha256(True), canonical_sha256(1))

    def test_dataclass_rejects_mismatched_digest(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalJSON(data=b"{}", sha256="0" * 64)

    def test_dataclass_rejects_bad_digest_format(self) -> None:
        digest = hashlib.sha256(b"{}").hexdigest()
        for bad in (digest.upper(), digest[:-1], 12, None):
            with self.subTest(sha256=bad):
                with self.assertRaises((TypeError, ValueError)):
                    CanonicalJSON(data=b"{}", sha256=bad)

    def test_dataclass_rejects_non_bytes_data(self) -> None:
        digest = hashlib.sha256(b"{}").hexdigest()
        with self.assertRaises(TypeError):
            CanonicalJSON(data="{}", sha256=digest)

    def test_dataclass_is_frozen(self) -> None:
        result = canonicalize([])
        with self.assertRaises(AttributeError):
            result.data = b"[1]"  # type: ignore[misc]


class TestRejectedFloats(unittest.TestCase):
    def test_nan_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes(float("nan"))

    def test_infinities_are_rejected(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    canonical_json_bytes(value)

    def test_nested_nan_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"a": [1, {"b": float("nan")}]})

    def test_nan_as_key_is_rejected_by_type(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({float("nan"): 1})


class TestRejectedInputs(unittest.TestCase):
    def test_non_str_keys_are_rejected(self) -> None:
        for key in (1, None, True, (1, 2), b"k"):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    canonical_json_bytes({key: 1})

    def test_unsupported_types_are_rejected(self) -> None:
        for value in (b"bytes", (1, 2), {1, 2}, object(), 1 + 2j, bytearray(b"x")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    canonical_json_bytes(value)

    def test_unsupported_type_nested_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json_bytes({"a": [1, {"b": (1,)}]})

    def test_list_holding_list_is_handled_without_set_error(self) -> None:
        self.assertEqual(canonical_json_bytes([[1], [2, [3]]]), b"[[1],[2,[3]]]")

    def test_lone_surrogate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes("\ud800")
        with self.assertRaises(ValueError):
            canonical_json_bytes({"\udfff": 1})

    def test_self_referencing_dict_is_rejected(self) -> None:
        value: dict = {}
        value["self"] = value
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_self_referencing_list_is_rejected(self) -> None:
        value: list = []
        value.append(value)
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)

    def test_depth_boundary(self) -> None:
        ok: object = []
        for _ in range(MAX_DEPTH - 1):
            ok = [ok]
        canonical_json_bytes(ok)

        too_deep: object = []
        for _ in range(MAX_DEPTH):
            too_deep = [too_deep]
        with self.assertRaises(ValueError):
            canonical_json_bytes(too_deep)

    def test_deep_dict_nesting_is_rejected(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 5):
            value = {"k": value}
        with self.assertRaises(ValueError):
            canonical_json_bytes(value)


class TestBoundaries(unittest.TestCase):
    def test_float_extremes_are_finite_and_accepted(self) -> None:
        self.assertEqual(canonical_json_bytes(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonical_json_bytes(5e-324), b"5e-324")

    def test_huge_int_does_not_overflow_float_checks(self) -> None:
        huge = 10**400
        self.assertEqual(canonical_json_bytes(huge), str(huge).encode("ascii"))

    def test_empty_key_is_allowed(self) -> None:
        self.assertEqual(canonical_json_bytes({"": 0}), b'{"":0}')


if __name__ == "__main__":
    unittest.main()
