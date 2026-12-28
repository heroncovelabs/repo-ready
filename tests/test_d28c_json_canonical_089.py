import hashlib
import unittest
from collections import OrderedDict

from repo_ready.d28c_json_canonical_089 import (
    DEFAULT_MAX_DEPTH,
    CanonicalJson,
    CanonicalJsonError,
    canonical_digest,
    canonicalize,
    encode,
)


class TestEncodeHappyPath(unittest.TestCase):
    def test_scalars(self) -> None:
        cases = [
            (None, b"null"),
            (True, b"true"),
            (False, b"false"),
            (0, b"0"),
            (-17, b"-17"),
            (1.5, b"1.5"),
            ("hi", b'"hi"'),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(encode(value), expected)

    def test_empty_containers(self) -> None:
        self.assertEqual(encode({}), b"{}")
        self.assertEqual(encode([]), b"[]")
        self.assertEqual(encode(()), b"[]")
        self.assertEqual(encode(""), b'""')

    def test_keys_sorted_and_compact(self) -> None:
        value = {"b": 1, "a": [1, 2, {"z": None, "y": True}], "c": {"e": 1.0, "d": "x"}}
        self.assertEqual(
            encode(value),
            b'{"a":[1,2,{"y":true,"z":null}],"b":1,"c":{"d":"x","e":1.0}}',
        )

    def test_key_order_is_by_code_point(self) -> None:
        value = {"b": 0, "B": 0, "a": 0, "é": 0, "10": 0, "9": 0}
        self.assertEqual(encode(value), '{"10":0,"9":0,"B":0,"a":0,"b":0,"é":0}'.encode())

    def test_insertion_order_does_not_matter(self) -> None:
        first = OrderedDict([("x", 1), ("y", 2), ("z", [3])])
        second = {"z": [3], "y": 2, "x": 1}
        self.assertEqual(encode(first), encode(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(encode([3, 1, 2]), b"[3,1,2]")
        self.assertNotEqual(encode([1, 2]), encode([2, 1]))

    def test_non_ascii_emitted_as_utf8(self) -> None:
        self.assertEqual(encode({"k": "café ☃"}), '{"k":"café ☃"}'.encode("utf-8"))

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(encode('a"b\\c\n'), b'"a\\"b\\\\c\\n"')

    def test_boundary_numbers(self) -> None:
        self.assertEqual(encode(2**63), b"9223372036854775808")
        self.assertEqual(encode(-(2**63)), b"-9223372036854775808")
        self.assertEqual(encode(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(encode(5e-324), b"5e-324")

    def test_bool_not_coerced_to_int(self) -> None:
        self.assertEqual(encode([True, 1, False, 0]), b"[true,1,false,0]")

    def test_depth_at_limit_is_allowed(self) -> None:
        self.assertEqual(encode([[1]], max_depth=2), b"[[1]]")
        self.assertEqual(encode(1, max_depth=1), b"1")

    def test_shared_non_circular_reference_is_allowed(self) -> None:
        shared = {"v": 1}
        self.assertEqual(encode([shared, shared]), b'[{"v":1},{"v":1}]')


class TestEncodeErrors(unittest.TestCase):
    def test_non_finite_floats_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(CanonicalJsonError):
                    encode({"x": [bad]})

    def test_error_message_includes_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"\$\.a\[1\]"):
            encode({"a": [0, float("nan")]})

    def test_non_str_keys_rejected(self) -> None:
        for key in (1, 1.5, None, True, ("t",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(CanonicalJsonError, "must be str"):
                    encode({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j, frozenset()):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                    encode([bad])

    def test_lone_surrogate_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            encode({"k": "\ud800"})
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            encode({"\udfff": 1})

    def test_circular_reference_rejected(self) -> None:
        loop: list = []
        loop.append(loop)
        with self.assertRaisesRegex(CanonicalJsonError, "circular"):
            encode(loop)
        cycle: dict = {}
        cycle["self"] = cycle
        with self.assertRaisesRegex(CanonicalJsonError, "circular"):
            encode(cycle)

    def test_depth_over_limit_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "max depth"):
            encode([[1]], max_depth=1)

    def test_default_depth_limit(self) -> None:
        value: list = []
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            value = [value]
        encode(value)
        with self.assertRaises(CanonicalJsonError):
            encode([value])

    def test_invalid_max_depth_rejected(self) -> None:
        for bad in (0, -1, True, 2.0, "3", None):
            with self.subTest(max_depth=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "max_depth"):
                    encode({}, max_depth=bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


class TestDigest(unittest.TestCase):
    def test_known_digests(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )
        self.assertEqual(canonical_digest({"b": 2, "a": 1}), hashlib.sha256(b'{"a":1,"b":2}').hexdigest())

    def test_digest_is_order_independent_for_objects(self) -> None:
        self.assertEqual(
            canonical_digest({"a": {"y": 1, "x": 2}, "b": [1]}),
            canonical_digest({"b": [1], "a": {"x": 2, "y": 1}}),
        )

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest({"x": float("inf")})


class TestCanonicalize(unittest.TestCase):
    def test_result_fields(self) -> None:
        result = canonicalize({"name": "café", "n": [1, 2]})
        self.assertIsInstance(result, CanonicalJson)
        self.assertEqual(result.data, '{"n":[1,2],"name":"café"}'.encode("utf-8"))
        self.assertEqual(result.text, '{"n":[1,2],"name":"café"}')
        self.assertEqual(result.sha256, hashlib.sha256(result.data).hexdigest())
        self.assertEqual(result.sha256, canonical_digest({"n": [1, 2], "name": "café"}))

    def test_result_is_frozen(self) -> None:
        result = canonicalize([])
        with self.assertRaises(AttributeError):
            result.data = b"x"  # type: ignore[misc]

    def test_repeated_calls_are_identical(self) -> None:
        value = {"k": [{"b": 1, "a": 2}, None, 0.1]}
        self.assertEqual(canonicalize(value), canonicalize(value))

    def test_input_not_mutated(self) -> None:
        value = {"b": [2, 1], "a": {"d": 1, "c": 2}}
        canonicalize(value)
        self.assertEqual(list(value), ["b", "a"])
        self.assertEqual(list(value["a"]), ["d", "c"])
        self.assertEqual(value["b"], [2, 1])


if __name__ == "__main__":
    unittest.main()
