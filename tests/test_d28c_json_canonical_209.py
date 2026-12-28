import hashlib
import math
import unittest

from repo_ready.d28c_json_canonical_209 import (
    DEFAULT_MAX_DEPTH,
    CanonicalJson,
    CanonicalJsonError,
    canonicalize,
    encode,
    sha256_digest,
)


class TestCanonicalize(unittest.TestCase):
    def test_compact_sorted_output(self) -> None:
        value = {"b": "x", "a": [1, 2.5, None, True]}
        self.assertEqual(canonicalize(value), b'{"a":[1,2.5,null,true],"b":"x"}')

    def test_key_order_does_not_matter(self) -> None:
        first = {"z": 1, "a": {"y": 2, "b": 3}}
        second = {"a": {"b": 3, "y": 2}, "z": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))
        self.assertEqual(canonicalize(first), b'{"a":{"b":3,"y":2},"z":1}')

    def test_keys_sorted_by_code_point(self) -> None:
        value = {"b": 1, "B": 2, "a": 3, "é": 4, "_": 5}
        self.assertEqual(canonicalize(value), '{"B":2,"_":5,"a":3,"b":1,"é":4}'.encode())

    def test_list_order_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")

    def test_tuple_serializes_like_list(self) -> None:
        self.assertEqual(canonicalize((1, (2, 3))), canonicalize([1, [2, 3]]))

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(()), b"[]")
        self.assertEqual(canonicalize({"a": {}, "b": []}), b'{"a":{},"b":[]}')

    def test_scalars(self) -> None:
        cases = [
            (None, b"null"),
            (True, b"true"),
            (False, b"false"),
            (0, b"0"),
            (-7, b"-7"),
            ("", b'""'),
            (1.5, b"1.5"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(canonicalize(value), expected)

    def test_boundary_numbers(self) -> None:
        self.assertEqual(canonicalize(2**64), b"18446744073709551616")
        self.assertEqual(canonicalize(-(2**63)), b"-9223372036854775808")
        self.assertEqual(canonicalize(1e308), b"1e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")
        self.assertEqual(canonicalize(-0.0), b"-0.0")

    def test_non_ascii_emitted_as_utf8(self) -> None:
        self.assertEqual(canonicalize({"k": "café ☃"}), '{"k":"café ☃"}'.encode())

    def test_control_characters_escaped(self) -> None:
        self.assertEqual(canonicalize('a"b\\c\n\x00'), b'"a\\"b\\\\c\\n\\u0000"')

    def test_repeatable(self) -> None:
        value = {"x": [{"b": 1, "a": 2}] * 3}
        self.assertEqual(canonicalize(value), canonicalize(value))

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = [1]
        self.assertEqual(canonicalize({"a": shared, "b": shared}), b'{"a":[1],"b":[1]}')


class TestDigest(unittest.TestCase):
    def test_known_digest(self) -> None:
        value = {"b": "x", "a": [1, 2.5, None, True]}
        self.assertEqual(
            sha256_digest(value),
            "eb68bad33141c1838809b2db65164deeb826e79de5b49b20fa63966595e28b01",
        )

    def test_empty_object_digest(self) -> None:
        self.assertEqual(
            sha256_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_independent_of_key_order(self) -> None:
        self.assertEqual(sha256_digest({"a": 1, "b": 2}), sha256_digest({"b": 2, "a": 1}))

    def test_encode_returns_bytes_and_digest(self) -> None:
        result = encode({"n": 1})
        self.assertIsInstance(result, CanonicalJson)
        self.assertEqual(result.data, b'{"n":1}')
        self.assertEqual(result.text, '{"n":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"n":1}').hexdigest())
        self.assertEqual(result.sha256, sha256_digest({"n": 1}))


class TestInvalidInput(unittest.TestCase):
    def test_rejects_nan_and_infinity(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "NaN and Infinity"):
                    canonicalize({"a": [bad]})

    def test_error_names_path(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\['a'\]\[1\]: "):
            canonicalize({"a": [0, math.nan]})

    def test_rejects_non_string_keys(self) -> None:
        for key in (1, None, True, 1.5, ("t",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(CanonicalJsonError, "object key must be str"):
                    canonicalize({key: 1})

    def test_rejects_unsupported_types(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), 1j, frozenset()):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                    canonicalize([bad])

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "not valid UTF-8"):
            canonicalize("\ud800")
        with self.assertRaisesRegex(CanonicalJsonError, "not valid UTF-8"):
            canonicalize({"\udfff": 1})

    def test_rejects_cycles(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(CanonicalJsonError, "reference cycle"):
            canonicalize(cyclic)
        looped: dict[str, object] = {}
        looped["self"] = {"inner": looped}
        with self.assertRaisesRegex(CanonicalJsonError, "reference cycle"):
            canonicalize(looped)

    def test_max_depth_boundary(self) -> None:
        nested: object = 0
        for _ in range(3):
            nested = [nested]
        self.assertEqual(canonicalize(nested, max_depth=3), b"[[[0]]]")
        with self.assertRaisesRegex(CanonicalJsonError, "max_depth 2"):
            canonicalize(nested, max_depth=2)
        self.assertEqual(canonicalize(1, max_depth=0), b"1")
        with self.assertRaisesRegex(CanonicalJsonError, "max_depth 0"):
            canonicalize([], max_depth=0)

    def test_default_max_depth(self) -> None:
        nested: object = None
        for _ in range(DEFAULT_MAX_DEPTH + 1):
            nested = [nested]
        with self.assertRaises(CanonicalJsonError):
            canonicalize(nested)

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, True, 1.0, "3"):
            with self.subTest(max_depth=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "max_depth must be"):
                    canonicalize({}, max_depth=bad)  # type: ignore[arg-type]

    def test_digest_and_encode_validate(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            sha256_digest({"a": math.inf})
        with self.assertRaises(CanonicalJsonError):
            encode({1: "a"})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


if __name__ == "__main__":
    unittest.main()
