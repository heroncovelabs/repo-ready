import hashlib
import json
import unittest

from repo_ready.d28c_json_canonical_029 import (
    DEFAULT_MAX_DEPTH,
    CanonicalDocument,
    CanonicalJsonError,
    canonical_digest,
    canonicalize,
    encode_document,
)


class TestCanonicalize(unittest.TestCase):
    def test_scalars(self) -> None:
        expected = [
            (None, b"null"),
            (True, b"true"),
            (False, b"false"),
            (0, b"0"),
            (-17, b"-17"),
            (1.5, b"1.5"),
            ("hi", b'"hi"'),
        ]
        for value, encoded in expected:
            with self.subTest(value=value):
                self.assertEqual(canonicalize(value), encoded)

    def test_empty_containers(self) -> None:
        self.assertEqual(canonicalize({}), b"{}")
        self.assertEqual(canonicalize([]), b"[]")
        self.assertEqual(canonicalize(()), b"[]")
        self.assertEqual(canonicalize(""), b'""')

    def test_keys_sorted_recursively_without_whitespace(self) -> None:
        value = {"b": [3, {"z": 1, "a": 2}], "a": None, "c": {"y": True, "x": False}}
        self.assertEqual(
            canonicalize(value),
            b'{"a":null,"b":[3,{"a":2,"z":1}],"c":{"x":false,"y":true}}',
        )

    def test_insertion_order_does_not_matter(self) -> None:
        first = {"alpha": 1, "beta": {"one": 1, "two": 2}}
        second = {"beta": {"two": 2, "one": 1}, "alpha": 1}
        self.assertEqual(canonicalize(first), canonicalize(second))

    def test_list_order_is_preserved(self) -> None:
        self.assertEqual(canonicalize([3, 1, 2]), b"[3,1,2]")
        self.assertNotEqual(canonicalize([1, 2]), canonicalize([2, 1]))

    def test_tuples_match_lists(self) -> None:
        self.assertEqual(canonicalize({"k": (1, (2, 3))}), canonicalize({"k": [1, [2, 3]]}))

    def test_keys_sorted_by_code_point(self) -> None:
        value = {"b": 1, "B": 2, "a": 3, "é": 4, "": 5}
        self.assertEqual(canonicalize(value), '{"":5,"B":2,"a":3,"b":1,"é":4}'.encode())

    def test_non_ascii_emitted_as_utf8(self) -> None:
        self.assertEqual(canonicalize("naïve ☃"), '"naïve ☃"'.encode("utf-8"))

    def test_control_characters_and_quotes_escaped(self) -> None:
        self.assertEqual(canonicalize('a"b\\c\n\t'), b'"a\\"b\\\\c\\n\\t"')

    def test_boundary_numbers(self) -> None:
        big = 2**64
        self.assertEqual(canonicalize(big), str(big).encode())
        self.assertEqual(canonicalize(-big), str(-big).encode())
        self.assertEqual(canonicalize(1.7976931348623157e308), b"1.7976931348623157e+308")
        self.assertEqual(canonicalize(5e-324), b"5e-324")
        self.assertEqual(canonicalize(-0.0), b"-0.0")

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(canonicalize([shared, shared]), b'[{"x":1},{"x":1}]')

    def test_round_trips_through_json(self) -> None:
        value = {"list": [1, 2.25, "s", None, True], "nested": {"k": {}}}
        self.assertEqual(json.loads(canonicalize(value)), value)

    def test_output_is_bytes(self) -> None:
        self.assertIsInstance(canonicalize({"a": 1}), bytes)


class TestMaxDepth(unittest.TestCase):
    @staticmethod
    def _nested(depth: int) -> object:
        value: object = 0
        for _ in range(depth):
            value = [value]
        return value

    def test_exactly_max_depth_is_accepted(self) -> None:
        self.assertEqual(canonicalize(self._nested(3), max_depth=3), b"[[[0]]]")
        canonicalize(self._nested(DEFAULT_MAX_DEPTH))

    def test_one_beyond_max_depth_is_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"max_depth=3"):
            canonicalize(self._nested(4), max_depth=3)
        with self.assertRaises(CanonicalJsonError):
            canonicalize(self._nested(DEFAULT_MAX_DEPTH + 1))

    def test_zero_depth_allows_only_scalars(self) -> None:
        self.assertEqual(canonicalize("x", max_depth=0), b'"x"')
        with self.assertRaises(CanonicalJsonError):
            canonicalize({}, max_depth=0)

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, 1.0, True, "3", None):
            with self.subTest(max_depth=bad):
                with self.assertRaises(ValueError):
                    canonicalize([], max_depth=bad)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_non_finite_floats_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "NaN and Infinity"):
                    canonicalize({"a": [1, bad]})

    def test_error_names_location(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, r"^\$\['a'\]\[1\]: "):
            canonicalize({"a": [1, float("nan")]})

    def test_non_string_keys_rejected(self) -> None:
        for key in (1, None, True, ("t",), 1.5):
            with self.subTest(key=key):
                with self.assertRaisesRegex(CanonicalJsonError, "is not a string"):
                    canonicalize({key: 1})

    def test_unsupported_types_rejected(self) -> None:
        for bad in ({1, 2}, b"bytes", object(), frozenset(), 1j):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(CanonicalJsonError, "unsupported type"):
                    canonicalize([bad])

    def test_lone_surrogates_rejected(self) -> None:
        with self.assertRaisesRegex(CanonicalJsonError, "lone surrogate"):
            canonicalize("bad\ud800")
        with self.assertRaisesRegex(CanonicalJsonError, "lone surrogate"):
            canonicalize({"\udfff": 1})

    def test_cycles_rejected(self) -> None:
        looped: list[object] = []
        looped.append(looped)
        with self.assertRaisesRegex(CanonicalJsonError, "cycle"):
            canonicalize(looped)
        self_ref: dict[str, object] = {}
        self_ref["me"] = self_ref
        with self.assertRaisesRegex(CanonicalJsonError, "cycle"):
            canonicalize(self_ref)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CanonicalJsonError, ValueError))


class TestDigest(unittest.TestCase):
    def test_digest_matches_sha256_of_bytes(self) -> None:
        value = {"b": 2, "a": [1, "x"]}
        self.assertEqual(
            canonical_digest(value),
            hashlib.sha256(b'{"a":[1,"x"],"b":2}').hexdigest(),
        )

    def test_known_digest_of_empty_object(self) -> None:
        self.assertEqual(
            canonical_digest({}),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_digest_independent_of_key_order(self) -> None:
        self.assertEqual(canonical_digest({"x": 1, "y": 2}), canonical_digest({"y": 2, "x": 1}))
        self.assertNotEqual(canonical_digest({"x": 1}), canonical_digest({"x": 2}))

    def test_digest_rejects_invalid_input(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            canonical_digest([float("inf")])

    def test_encode_document(self) -> None:
        document = encode_document({"z": "é", "a": 0})
        self.assertIsInstance(document, CanonicalDocument)
        self.assertEqual(document.data, '{"a":0,"z":"é"}'.encode("utf-8"))
        self.assertEqual(document.text, '{"a":0,"z":"é"}')
        self.assertEqual(document.sha256, hashlib.sha256(document.data).hexdigest())

    def test_encode_document_respects_max_depth(self) -> None:
        with self.assertRaises(CanonicalJsonError):
            encode_document([[1]], max_depth=1)


if __name__ == "__main__":
    unittest.main()
