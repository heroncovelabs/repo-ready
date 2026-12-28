import hashlib
import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_json_canonical_059 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDigest,
    CanonicalJsonError,
    canonical_digest,
    canonical_json,
)


def nested_lists(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


class TestCanonicalJson(unittest.TestCase):
    def test_sorts_keys_and_strips_whitespace(self) -> None:
        value = {"b": 1, "a": [True, False, None], "c": {"z": "x", "y": 2.5}}
        self.assertEqual(
            canonical_json(value),
            b'{"a":[true,false,null],"b":1,"c":{"y":2.5,"z":"x"}}',
        )

    def test_key_insertion_order_does_not_matter(self) -> None:
        first = {"x": {"b": 2, "a": 1}, "w": [1, 2]}
        second = {"w": [1, 2], "x": {"a": 1, "b": 2}}
        self.assertEqual(canonical_json(first), canonical_json(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonical_json([3, 1, 2]), b"[3,1,2]")
        self.assertNotEqual(canonical_json([1, 2]), canonical_json([2, 1]))

    def test_keys_sort_by_code_point(self) -> None:
        value = {"b": 0, "B": 0, "a": 0, "é": 0, "10": 0, "9": 0}
        self.assertEqual(
            canonical_json(value),
            '{"10":0,"9":0,"B":0,"a":0,"b":0,"é":0}'.encode(),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(canonical_json({}), b"{}")
        self.assertEqual(canonical_json([]), b"[]")
        self.assertEqual(canonical_json(""), b'""')
        self.assertEqual(canonical_json({"": []}), b'{"":[]}')

    def test_scalars(self) -> None:
        self.assertEqual(canonical_json(None), b"null")
        self.assertEqual(canonical_json(True), b"true")
        self.assertEqual(canonical_json(0), b"0")
        self.assertEqual(canonical_json(-7), b"-7")
        self.assertEqual(canonical_json(1.5), b"1.5")

    def test_tuples_serialize_as_arrays(self) -> None:
        self.assertEqual(canonical_json((1, (2, 3))), b"[1,[2,3]]")
        self.assertEqual(canonical_json((1, 2)), canonical_json([1, 2]))

    def test_unicode_is_utf8_not_escaped(self) -> None:
        self.assertEqual(canonical_json({"name": "café ☃"}), '{"name":"café ☃"}'.encode())

    def test_control_characters_and_quotes_are_escaped(self) -> None:
        self.assertEqual(canonical_json('a"b\\c\n\t'), b'"a\\"b\\\\c\\n\\t"')

    def test_boundary_numbers(self) -> None:
        big = 2**64 + 1
        self.assertEqual(canonical_json(big), str(big).encode())
        self.assertEqual(canonical_json(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonical_json(5e-324), b"5e-324")
        self.assertEqual(canonical_json(-0.0), b"-0.0")

    def test_output_round_trips(self) -> None:
        value = {"k": [1, 2.25, "s", None, {"n": False}]}
        self.assertEqual(json.loads(canonical_json(value)), value)

    def test_shared_references_are_not_cycles(self) -> None:
        shared = [1, 2]
        self.assertEqual(canonical_json({"a": shared, "b": shared}), b'{"a":[1,2],"b":[1,2]}')

    def test_does_not_mutate_input(self) -> None:
        value = {"b": [2, 1], "a": {}}
        canonical_json(value)
        self.assertEqual(list(value), ["b", "a"])
        self.assertEqual(value["b"], [2, 1])

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(canonical_json(nested_lists(DEFAULT_MAX_DEPTH)), b"[" * 64 + b"]" * 64)
        with self.assertRaises(CanonicalJsonError):
            canonical_json(nested_lists(DEFAULT_MAX_DEPTH + 1))
        self.assertEqual(canonical_json([[]], max_depth=2), b"[[]]")
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\[0\]: nesting exceeds max_depth 1$"):
            canonical_json([[]], max_depth=1)

    def test_max_depth_zero_allows_only_scalars(self) -> None:
        self.assertEqual(canonical_json("x", max_depth=0), b'"x"')
        with self.assertRaises(CanonicalJsonError):
            canonical_json({}, max_depth=0)

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, 1.5, True, "3", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                canonical_json({}, max_depth=bad)  # type: ignore[arg-type]

    def test_max_depth_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            canonical_json({}, 3)  # type: ignore[misc]


class TestCanonicalJsonRejections(unittest.TestCase):
    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(CanonicalJsonError):
                canonical_json({"v": [bad]})

    def test_error_names_location(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\.a\.b\[1\]: non-finite float nan"):
            canonical_json({"a": {"b": [0, float("nan")]}})

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, None, True, 1.5, ("t",)):
            with self.subTest(key=key), self.assertRaisesRegex(CanonicalJsonError, "must be a string"):
                canonical_json({key: 1})

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j, frozenset()):
            with self.subTest(bad=bad), self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                canonical_json({"v": bad})

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "not valid UTF-8"):
            canonical_json(["\ud800"])
        with self.assertRaisesRegex(CanonicalJsonError, "not valid UTF-8"):
            canonical_json({"\udfff": 1})

    def test_rejects_cycles(self) -> None:
        looped: list = []
        looped.append(looped)
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\[0\]: reference cycle detected$"):
            canonical_json(looped)
        mapping: dict = {}
        mapping["self"] = {"back": mapping}
        with self.assertRaisesRegex(CanonicalJsonError, "reference cycle"):
            canonical_json(mapping)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


class TestCanonicalDigest(unittest.TestCase):
    def test_digest_matches_payload(self) -> None:
        result = canonical_digest({"b": 1, "a": 2})
        self.assertEqual(result.payload, b'{"a":2,"b":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"a":2,"b":1}').hexdigest())

    def test_known_digests(self) -> None:
        self.assertEqual(
            canonical_digest({}).sha256,
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )
        self.assertEqual(
            canonical_digest([]).sha256,
            "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        )

    def test_equal_data_hashes_equally(self) -> None:
        first = canonical_digest({"x": [1, {"q": 1, "p": 2}], "y": None})
        second = canonical_digest({"y": None, "x": [1, {"p": 2, "q": 1}]})
        self.assertEqual(first, second)
        self.assertNotEqual(first.sha256, canonical_digest({"y": None}).sha256)

    def test_digest_is_frozen_dataclass(self) -> None:
        result = canonical_digest([1])
        self.assertIsInstance(result, CanonicalDigest)
        with self.assertRaises(FrozenInstanceError):
            result.sha256 = "0"  # type: ignore[misc]

    def test_digest_validates_input(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest({"v": float("inf")})
        with self.assertRaises(CanonicalJsonError):
            canonical_digest([[]], max_depth=1)


if __name__ == "__main__":
    unittest.main()
