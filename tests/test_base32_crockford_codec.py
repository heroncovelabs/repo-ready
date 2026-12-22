import unittest

from repo_ready.base32_crockford_codec import (
    CrockfordError,
    decode_bytes,
    decode_int,
    encode_bytes,
    encode_int,
)


class TestInt(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(encode_int(0), "0")
        self.assertEqual(encode_int(31), "Z")
        self.assertEqual(encode_int(32), "10")
        self.assertEqual(encode_int(1234), "16J")
        self.assertEqual(decode_int("16J"), 1234)

    def test_roundtrip(self) -> None:
        for n in (0, 1, 31, 32, 1023, 10**12, 2**200):
            self.assertEqual(decode_int(encode_int(n)), n)
            self.assertEqual(decode_int(encode_int(n, True), True), n)

    def test_check_symbols(self) -> None:
        self.assertEqual(encode_int(1234, True), "16JD")
        self.assertEqual(encode_int(32, True), "10*")
        self.assertEqual(encode_int(36, True), "14U")
        self.assertEqual(decode_int("14u", True), 36)

    def test_case_and_aliases(self) -> None:
        self.assertEqual(decode_int("16j"), 1234)
        self.assertEqual(decode_int("l6J"), decode_int("16J"))
        self.assertEqual(decode_int("I6J"), decode_int("16J"))
        self.assertEqual(decode_int("o"), 0)

    def test_check_mismatch(self) -> None:
        with self.assertRaises(CrockfordError):
            decode_int("16JE", True)

    def test_invalid(self) -> None:
        for bad in ("", "U", "16-J", " 1", "1 ", "1*", "é", "1U"):
            with self.assertRaises(CrockfordError, msg=bad):
                decode_int(bad)
        for bad in ("1", "", "1U1", "16J!"):
            with self.assertRaises(CrockfordError, msg=bad):
                decode_int(bad, True)
        with self.assertRaises(CrockfordError):
            decode_int(5)  # type: ignore[arg-type]

    def test_encode_invalid(self) -> None:
        for bad in (-1, True, 1.5, "1"):
            with self.assertRaises(CrockfordError):
                encode_int(bad)  # type: ignore[arg-type]


class TestBytes(unittest.TestCase):
    def test_known(self) -> None:
        self.assertEqual(encode_bytes(b"\xff"), "ZW")
        self.assertEqual(encode_bytes(b"foobar"), "CSQPYRK1E8")
        self.assertEqual(decode_bytes("csqpyrk1e8"), b"foobar")

    def test_roundtrip(self) -> None:
        for data in (b"\x00", b"\x00\x00\x01", b"hello world", bytes(range(256))):
            self.assertEqual(decode_bytes(encode_bytes(data)), data)
            self.assertEqual(decode_bytes(encode_bytes(data, True), True), data)

    def test_empty(self) -> None:
        self.assertEqual(encode_bytes(b""), "")
        self.assertEqual(decode_bytes(""), b"")
        with self.assertRaises(CrockfordError):
            encode_bytes(b"", True)
        with self.assertRaises(CrockfordError):
            decode_bytes("", True)

    def test_errors(self) -> None:
        for bad in ("Z", "ZX", "ZW-", "ZU", "Z!"):
            with self.assertRaises(CrockfordError, msg=bad):
                decode_bytes(bad)
        with self.assertRaises(CrockfordError):
            decode_bytes("ZWA", True)
        with self.assertRaises(CrockfordError):
            encode_bytes("abc")  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(encode_bytes(b"abc", True), encode_bytes(b"abc", True))


if __name__ == "__main__":
    unittest.main()
