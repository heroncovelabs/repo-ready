import hashlib
import unittest

from repo_ready.d28c_json_canonical_009 import (
    MAX_DEPTH,
    CanonicalJson,
    canonical_bytes,
    canonical_digest,
    canonicalize,
)


class TestCanonical(unittest.TestCase):
    def test_sorted_compact(self) -> None:
        self.assertEqual(canonical_bytes({"b": 1, "a": [True, None, 1.5]}), b'{"a":[true,null,1.5],"b":1}')

    def test_order_independent(self) -> None:
        self.assertEqual(canonical_bytes({"x": 1, "y": 2}), canonical_bytes({"y": 2, "x": 1}))

    def test_empty(self) -> None:
        self.assertEqual(canonical_bytes({}), b"{}")
        self.assertEqual(canonical_bytes([]), b"[]")

    def test_unicode_utf8(self) -> None:
        self.assertEqual(canonical_bytes("é"), '"é"'.encode("utf-8"))

    def test_digest(self) -> None:
        self.assertEqual(canonical_digest([]), hashlib.sha256(b"[]").hexdigest())
        result = canonicalize({"a": 1})
        self.assertIsInstance(result, CanonicalJson)
        self.assertEqual(result.data, b'{"a":1}')
        self.assertEqual(result.sha256, hashlib.sha256(b'{"a":1}').hexdigest())

    def test_depth_boundary(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH):
            value = [value]
        canonical_bytes(value)
        with self.assertRaises(ValueError):
            canonical_bytes([value])

    def test_rejects_invalid(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        bad = [
            float("nan"), float("inf"), float("-inf"), {1: "a"}, {"a": (1,)},
            {"a": {1}}, b"x", "\ud800", {"\ud800": 1}, cyc, object(),
        ]
        for value in bad:
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    canonical_bytes(value)

    def test_shared_reference_is_not_cycle(self) -> None:
        shared = [1]
        self.assertEqual(canonical_bytes([shared, shared]), b"[[1],[1]]")


if __name__ == "__main__":
    unittest.main()
