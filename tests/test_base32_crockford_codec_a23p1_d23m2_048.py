import unittest

from repo_ready.base32_crockford_codec_a23p1_d23m2_048 import (
    CrockfordError,
    decode_bytes,
    decode_int,
    encode_bytes,
    encode_int,
)


class TestInt(unittest.TestCase):
    def test_known(self) -> None:
        self.assertEqual(encode_int(0), "0")
        self.assertEqual(encode_int(31), "Z")
        self.assertEqual(encode_int(32), "10")
        self.assertEqual(encode_int(1234), "16J")
        self.assertEqual(encode_int(1234, check=True), "16JD")

    def test_roundtrip(self) -> None:
        for n in (0, 1, 31, 32, 1023, 2**64 + 5):
            self.assertEqual(decode_int(encode_int(n)), n)
            self.assertEqual(decode_int(encode_int(n, check=True), check=True), n)

    def test_case_and_aliases(self) -> None:
        self.assertEqual(decode_int("16j"), 1234)
        self.assertEqual(decode_int("iL"), decode_int("11"))
        self.assertEqual(decode_int("o"), 0)
        self.assertEqual(decode_int("16jd", check=True), 1234)

    def test_check_symbols(self) -> None:
        self.assertEqual(encode_int(37 - 1, check=True)[-1], "U")
        self.assertEqual(encode_int(32, check=True), "10" + "*")
        self.assertEqual(decode_int("10*", check=True), 32)

    def test_errors(self) -> None:
        for bad in ("", "U", "1-2", "1 2", "1!", "é"):
            with self.assertRaises(CrockfordError):
                decode_int(bad)
        with self.assertRaises(CrockfordError):
            decode_int("16JE", check=True)
        with self.assertRaises(CrockfordError):
            decode_int("16J!", check=True)
        with self.assertRaises(CrockfordError):
            decode_int("", check=True)
        with self.assertRaises(CrockfordError):
            decode_int("D", check=True)
        with self.assertRaises(CrockfordError):
            encode_int(-1)
        with self.assertRaises(CrockfordError):
            encode_int(True)
        with self.assertRaises(CrockfordError):
            encode_int("1")  # type: ignore[arg-type]
        with self.assertRaises(CrockfordError):
            decode_int(5)  # type: ignore[arg-type]


class TestBytes(unittest.TestCase):
    def test_known(self) -> None:
        self.assertEqual(encode_bytes(b""), "")
        self.assertEqual(encode_bytes(b"\xff"), "ZW")
        self.assertEqual(encode_bytes(b"hello"), "D1JPRV3F")

    def test_roundtrip(self) -> None:
        for data in (b"", b"\x00", b"\x00\x01", b"hello world", bytes(range(256))):
            self.assertEqual(decode_bytes(encode_bytes(data)), data)
            enc = encode_bytes(data, check=True)
            self.assertEqual(decode_bytes(enc.lower(), check=True), data)

    def test_deterministic(self) -> None:
        self.assertEqual(encode_bytes(b"abc"), encode_bytes(b"abc"))

    def test_errors(self) -> None:
        with self.assertRaises(CrockfordError):
            decode_bytes("ZU")
        with self.assertRaises(CrockfordError):
            decode_bytes("ZX")  # non-zero padding bits
        with self.assertRaises(CrockfordError):
            decode_bytes("Z")  # dangling 5 bits
        with self.assertRaises(CrockfordError):
            decode_bytes("D1JPRV3F-")
        with self.assertRaises(CrockfordError):
            encode_bytes("text")  # type: ignore[arg-type]
        with self.assertRaises(CrockfordError):
            decode_bytes("ZW0", check=True)
        with self.assertRaises(CrockfordError):
            decode_bytes("", check=True)


if __name__ == "__main__":
    unittest.main()
