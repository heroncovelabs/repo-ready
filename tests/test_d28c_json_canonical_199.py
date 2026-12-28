import hashlib
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_199 import (
    DEFAULT_MAX_DEPTH,
    CanonicalJson,
    CanonicalJsonError,
    canonical_digest,
    canonicalize,
    canonicalize_with_digest,
)

EMPTY_OBJECT_SHA256 = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


def nested(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


class TestCanonicalize(unittest.TestCase):
    def test_sorts_keys_and_uses_compact_separators(self) -> None:
        value = {"b": 1, "a": [True, False, None], "c": {"z": "x", "y": 2.5}}
        self.assertEqual(canonicalize(value), b'{"a":[true,false,null],"b":1,"c":{"y":2.5,"z":"x"}}')

    def test_output_independent_of_insertion_order(self) -> None:
        forward = {"alpha": 1, "beta": {"x": 1, "y": 2}, "gamma": [3, 2, 1]}
        backward = {"gamma": [3, 2, 1], "beta": {"y": 2, "x": 1}, "alpha": 1}
        self.assertEqual(canonicalize(forward), canonicalize(backward))
        self.assertEqual(canonical_digest(forward), canonical_digest(backward))

    def test_list_order_is_preserved(self) -> None:
        self.assertNotEqual(canonicalize([1, 2]), canonicalize([2, 1]))

    def test_keys_sorted_by_code_point(self) -> None:
        self.assertEqual(canonicalize({"b": 0, "B": 0, "a": 0, "é": 0}), '{"B":0,"a":0,"b":0,"é":0}'.encode())

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(()), b"[]")
        self.assertEqual(canonicalize({"": ""}), b'{"":""}')
        self.assertEqual(canonicalize({"a": {}, "b": []}), b'{"a":{},"b":[]}')

    def test_scalars(self) -> None:
        self.assertEqual(canonicalize(None), b"null")
        self.assertEqual(canonicalize(True), b"true")
        self.assertEqual(canonicalize(0), b"0")
        self.assertEqual(canonicalize("hi"), b'"hi"')

    def test_tuples_encode_as_arrays(self) -> None:
        self.assertEqual(canonicalize({"t": (1, (2, 3))}), b'{"t":[1,[2,3]]}')

    def test_numeric_boundaries(self) -> None:
        self.assertEqual(canonicalize(2**64), b"18446744073709551616")
        self.assertEqual(canonicalize(-(2**63)), b"-9223372036854775808")
        self.assertEqual(canonicalize(1.0), b"1.0")
        self.assertEqual(canonicalize(-0.0), b"-0.0")
        self.assertEqual(canonicalize(1e308), b"1e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")

    def test_unicode_is_utf8_not_escaped(self) -> None:
        self.assertEqual(canonicalize({"k": "naïve ☃ 😀"}), '{"k":"naïve ☃ 😀"}'.encode("utf-8"))

    def test_control_characters_and_quotes_are_escaped(self) -> None:
        self.assertEqual(canonicalize('a"b\\c\n\x00'), b'"a\\"b\\\\c\\n\\u0000"')

    def test_shared_non_cyclic_references_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(canonicalize([shared, shared]), b'[{"x":1},{"x":1}]')

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(canonicalize(nested(DEFAULT_MAX_DEPTH)), b"[" * DEFAULT_MAX_DEPTH + b"]" * DEFAULT_MAX_DEPTH)
        with self.assertRaisesRegex(CanonicalJsonError, "max_depth"):
            canonicalize(nested(DEFAULT_MAX_DEPTH + 1))
        self.assertEqual(canonicalize([[1]], max_depth=2), b"[[1]]")
        self.assertEqual(canonicalize("scalar", max_depth=0), b'"scalar"')
        with self.assertRaises(CanonicalJsonError):
            canonicalize([], max_depth=0)

    def test_deterministic_across_calls(self) -> None:
        value = {"records": [{"id": i, "tags": ["b", "a"]} for i in range(5)]}
        self.assertEqual(len({canonicalize(value) for _ in range(10)}), 1)

    def test_input_not_mutated(self) -> None:
        value = {"b": [2, 1], "a": {"d": 1, "c": 2}}
        canonicalize(value)
        self.assertEqual(list(value), ["b", "a"])
        self.assertEqual(list(value["a"]), ["d", "c"])
        self.assertEqual(value["b"], [2, 1])


class TestInvalidInput(unittest.TestCase):
    def test_rejects_nan_and_infinity(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            for value in (bad, [bad], {"x": {"y": bad}}):
                with self.subTest(value=value), self.assertRaisesRegex(CanonicalJsonError, "NaN and Infinity"):
                    canonicalize(value)

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, 1.5, True, None, ("a",)):
            with self.subTest(key=key), self.assertRaisesRegex(CanonicalJsonError, "keys must be str"):
                canonicalize({key: 1})

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", bytearray(b"x"), object(), 1 + 2j, frozenset()):
            with self.subTest(bad=bad), self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                canonicalize({"v": [bad]})

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            canonicalize({"k": "\ud800"})
        with self.assertRaisesRegex(CanonicalJsonError, "UTF-8"):
            canonicalize({"\udfff": 1})

    def test_rejects_cycles(self) -> None:
        loop: list = []
        loop.append(loop)
        with self.assertRaisesRegex(CanonicalJsonError, "cycle"):
            canonicalize(loop)
        obj: dict = {}
        obj["self"] = {"inner": obj}
        with self.assertRaisesRegex(CanonicalJsonError, "cycle"):
            canonicalize(obj)

    def test_error_message_names_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$/records/1/score: "):
            canonicalize({"records": [{"score": 1.0}, {"score": float("nan")}]})

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(CanonicalJsonError, "max_depth"):
                canonicalize({}, max_depth=bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize(float("nan"))

    def test_max_depth_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize({}, 3)  # type: ignore[misc]


class TestDigest(unittest.TestCase):
    def test_known_digest(self) -> None:
        self.assertEqual(canonical_digest({}), EMPTY_OBJECT_SHA256)
        self.assertEqual(canonical_digest({}), hashlib.sha256(b"{}").hexdigest())

    def test_digest_matches_canonical_bytes(self) -> None:
        value = {"z": [1, 2.5, "s"], "a": None}
        self.assertEqual(canonical_digest(value), hashlib.sha256(canonicalize(value)).hexdigest())

    def test_digest_differs_for_different_values(self) -> None:
        self.assertNotEqual(canonical_digest({"a": 1}), canonical_digest({"a": 2}))
        self.assertNotEqual(canonical_digest({"a": 1}), canonical_digest({"a": 1.0}))

    def test_canonicalize_with_digest(self) -> None:
        result = canonicalize_with_digest({"b": 2, "a": 1})
        self.assertEqual(
            result,
            CanonicalJson(data=b'{"a":1,"b":2}', sha256=hashlib.sha256(b'{"a":1,"b":2}').hexdigest()),
        )
        self.assertEqual(len(result.sha256), 64)

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest({"x": float("inf")})
        with self.assertRaises(CanonicalJsonError):
            canonicalize_with_digest([object()])

    def test_result_is_frozen(self) -> None:
        result = canonicalize_with_digest([])
        with self.assertRaises(FrozenInstanceError):
            result.sha256 = ""  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
