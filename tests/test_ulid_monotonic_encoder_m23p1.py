import unittest

from repo_ready.ulid_monotonic_encoder_m23p1 import (
    ALPHABET,
    MAX_RANDOMNESS,
    MAX_TIMESTAMP_MS,
    MonotonicEncoder,
    decode,
    encode,
)


class EncodeTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(encode(0, 0), "0" * 26)

    def test_max(self):
        self.assertEqual(encode(MAX_TIMESTAMP_MS, MAX_RANDOMNESS), "7" + "Z" * 25)

    def test_known_values(self):
        self.assertEqual(encode(1, 1), "0000000001" + "0" * 15 + "1")
        self.assertEqual(encode(32, 31), "0000000010" + "0" * 15 + "Z")

    def test_length_and_alphabet(self):
        out = encode(1469918176385, 12345678901234567890)
        self.assertEqual(len(out), 26)
        self.assertTrue(set(out) <= set(ALPHABET))

    def test_roundtrip(self):
        for ts, rnd in [(0, 0), (1, 2), (1469918176385, 2**79 + 5), (MAX_TIMESTAMP_MS, MAX_RANDOMNESS)]:
            self.assertEqual(decode(encode(ts, rnd)), (ts, rnd))

    def test_sortable(self):
        self.assertLess(encode(1, MAX_RANDOMNESS), encode(2, 0))

    def test_invalid(self):
        for ts, rnd in [(-1, 0), (MAX_TIMESTAMP_MS + 1, 0), (0, -1), (0, MAX_RANDOMNESS + 1)]:
            with self.assertRaises(ValueError):
                encode(ts, rnd)
        for ts, rnd in [(1.0, 0), (0, "1"), (True, 0), (0, None)]:
            with self.assertRaises(TypeError):
                encode(ts, rnd)


class DecodeTests(unittest.TestCase):
    def test_lowercase(self):
        u = encode(123456, 987654321)
        self.assertEqual(decode(u.lower()), (123456, 987654321))

    def test_bad_length(self):
        for s in ["", "0" * 25, "0" * 27]:
            with self.assertRaises(ValueError):
                decode(s)

    def test_bad_chars(self):
        for ch in "ILOU-!":
            with self.assertRaises(ValueError):
                decode("0" * 25 + ch)

    def test_overflow(self):
        with self.assertRaises(ValueError):
            decode("8" + "0" * 25)

    def test_type(self):
        with self.assertRaises(TypeError):
            decode(123)


class MonotonicTests(unittest.TestCase):
    def test_new_timestamp_uses_given_randomness(self):
        enc = MonotonicEncoder()
        self.assertEqual(decode(enc.generate(10, 5)), (10, 5))
        self.assertEqual(decode(enc.generate(11, 3)), (11, 3))

    def test_same_timestamp_increments(self):
        enc = MonotonicEncoder()
        a = enc.generate(10, 5)
        b = enc.generate(10, 1)
        c = enc.generate(10, 999)
        self.assertEqual(decode(b), (10, 6))
        self.assertEqual(decode(c), (10, 7))
        self.assertLess(a, b)
        self.assertLess(b, c)

    def test_clock_going_backwards(self):
        enc = MonotonicEncoder()
        enc.generate(10, 5)
        self.assertEqual(decode(enc.generate(5, 0)), (10, 6))

    def test_carry_across_chars(self):
        enc = MonotonicEncoder()
        enc.generate(1, 31)
        self.assertEqual(decode(enc.generate(1, 0)), (1, 32))

    def test_overflow(self):
        enc = MonotonicEncoder()
        enc.generate(1, MAX_RANDOMNESS)
        with self.assertRaises(OverflowError):
            enc.generate(1, 0)
        self.assertEqual(decode(enc.generate(2, 0)), (2, 0))

    def test_invalid_input_does_not_change_state(self):
        enc = MonotonicEncoder()
        enc.generate(10, 5)
        with self.assertRaises(ValueError):
            enc.generate(-1, 0)
        self.assertEqual(decode(enc.generate(10, 0)), (10, 6))


if __name__ == "__main__":
    unittest.main()
