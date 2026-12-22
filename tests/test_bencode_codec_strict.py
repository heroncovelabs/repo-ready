import unittest

from repo_ready.bencode_codec_strict import BencodeError, decode, encode


class TestEncode(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(encode(0), b"i0e")
        self.assertEqual(encode(-42), b"i-42e")
        self.assertEqual(encode(b""), b"0:")
        self.assertEqual(encode(b"spam"), b"4:spam")
        self.assertEqual(encode([1, b"a"]), b"li1e1:ae")
        self.assertEqual(encode([]), b"le")
        self.assertEqual(encode({}), b"de")

    def test_dict_sorted(self) -> None:
        self.assertEqual(encode({b"b": 1, b"a": [2]}), b"d1:ali2ee1:bi1ee")

    def test_errors(self) -> None:
        for bad in (True, 1.5, "str", None, {"a": 1}, {1: 1}, (1,)):
            with self.assertRaises(BencodeError):
                encode(bad)

    def test_deep_nesting(self) -> None:
        v: list = []
        for _ in range(1000):
            v = [v]
        with self.assertRaises(BencodeError):
            encode(v)


class TestDecode(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(decode(b"i-42e"), -42)
        self.assertEqual(decode(b"i0e"), 0)
        self.assertEqual(decode(b"4:spam"), b"spam")
        self.assertEqual(decode(b"0:"), b"")
        self.assertEqual(decode(b"li1e1:ae"), [1, b"a"])
        self.assertEqual(decode(b"d1:ai1e1:blee"), {b"a": 1, b"b": []})

    def test_roundtrip(self) -> None:
        v = {b"x": [1, -2, b"\x00\xff", {b"k": b""}], b"y": 10**30}
        self.assertEqual(decode(encode(v)), v)

    def test_rejects(self) -> None:
        bad = [
            b"", b"i-0e", b"i03e", b"i00e", b"ie", b"i-e", b"i1", b"i1.5e", b"i 1e",
            b"01:a", b"4:spa", b"4spam", b"x", b"l", b"li1e", b"d", b"d1:a",
            b"d1:ae", b"di1ei2ee", b"d1:bi1e1:ai2ee", b"d1:ai1e1:ai2ee",
            b"i1ei2e", b"4:spamx", b"le" b"e", b"e", b"-1:a", b"i+1e",
        ]
        for data in bad:
            with self.assertRaises(BencodeError, msg=repr(data)):
                decode(data)

    def test_non_bytes_input(self) -> None:
        with self.assertRaises(BencodeError):
            decode("i1e")  # type: ignore[arg-type]

    def test_deep_nesting(self) -> None:
        with self.assertRaises(BencodeError):
            decode(b"l" * 1000 + b"e" * 1000)


if __name__ == "__main__":
    unittest.main()
