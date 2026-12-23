import unittest

from repo_ready.ulid_monotonic_encoder_n23p1 import (
    MAX_RANDOMNESS,
    MAX_TIMESTAMP_MS,
    decode_ulid,
    encode_ulid,
    monotonic_next,
)


class TestEncodeDecode(unittest.TestCase):
    def test_zero(self) -> None:
        self.assertEqual(encode_ulid(0, 0), "0" * 26)
        self.assertEqual(decode_ulid("0" * 26), (0, 0))

    def test_max(self) -> None:
        u = encode_ulid(MAX_TIMESTAMP_MS, MAX_RANDOMNESS)
        self.assertEqual(u, "7" + "Z" * 25)
        self.assertEqual(decode_ulid(u), (MAX_TIMESTAMP_MS, MAX_RANDOMNESS))

    def test_known_values(self) -> None:
        self.assertEqual(encode_ulid(1, 1), "0000000001" + "0" * 15 + "1")
        self.assertEqual(encode_ulid(32, 31), "0000000010" + "0" * 15 + "Z")

    def test_roundtrip(self) -> None:
        for ts, r in [(1700000000000, 12345678901234567890), (5, MAX_RANDOMNESS)]:
            u = encode_ulid(ts, r)
            self.assertEqual(len(u), 26)
            self.assertEqual(decode_ulid(u), (ts, r))

    def test_deterministic(self) -> None:
        self.assertEqual(encode_ulid(99, 7), encode_ulid(99, 7))

    def test_decode_lowercase(self) -> None:
        u = encode_ulid(1700000000000, 42)
        self.assertEqual(decode_ulid(u.lower()), decode_ulid(u))

    def test_sortable(self) -> None:
        self.assertLess(encode_ulid(1, MAX_RANDOMNESS), encode_ulid(2, 0))

    def test_encode_errors(self) -> None:
        with self.assertRaises(ValueError):
            encode_ulid(-1, 0)
        with self.assertRaises(ValueError):
            encode_ulid(MAX_TIMESTAMP_MS + 1, 0)
        with self.assertRaises(ValueError):
            encode_ulid(0, -1)
        with self.assertRaises(ValueError):
            encode_ulid(0, MAX_RANDOMNESS + 1)
        for bad in (True, 1.0, "1", None):
            with self.assertRaises(TypeError):
                encode_ulid(bad, 0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                encode_ulid(0, bad)  # type: ignore[arg-type]

    def test_decode_errors(self) -> None:
        for bad in ("", "0" * 25, "0" * 27, "I" + "0" * 25, "0" * 25 + "U",
                    "0" * 25 + "L", "0" * 25 + "O", "0" * 25 + "-", "8" + "0" * 25,
                    "Z" * 26):
            with self.assertRaises(ValueError, msg=bad):
                decode_ulid(bad)
        with self.assertRaises(TypeError):
            decode_ulid(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_ulid(b"0" * 26)  # type: ignore[arg-type]


class TestMonotonic(unittest.TestCase):
    def test_first(self) -> None:
        self.assertEqual(monotonic_next(None, 10, 5), encode_ulid(10, 5))

    def test_newer_timestamp_uses_new_values(self) -> None:
        prev = encode_ulid(10, 5)
        self.assertEqual(monotonic_next(prev, 11, 99), encode_ulid(11, 99))

    def test_same_timestamp_increments(self) -> None:
        prev = encode_ulid(10, 5)
        self.assertEqual(monotonic_next(prev, 10, 1), encode_ulid(10, 6))

    def test_older_timestamp_increments(self) -> None:
        prev = encode_ulid(10, 31)
        nxt = monotonic_next(prev, 3, 0)
        self.assertEqual(nxt, encode_ulid(10, 32))
        self.assertGreater(nxt, prev)

    def test_carry_across_chars(self) -> None:
        prev = encode_ulid(1, (1 << 75) - 1)
        self.assertEqual(monotonic_next(prev, 1, 0), encode_ulid(1, 1 << 75))

    def test_sequence_strictly_increasing(self) -> None:
        cur = monotonic_next(None, 100, 0)
        seen = [cur]
        for _ in range(100):
            cur = monotonic_next(cur, 100, 0)
            seen.append(cur)
        self.assertEqual(seen, sorted(set(seen)))

    def test_overflow(self) -> None:
        prev = encode_ulid(10, MAX_RANDOMNESS)
        with self.assertRaises(OverflowError):
            monotonic_next(prev, 10, 0)
        self.assertEqual(monotonic_next(prev, 11, 0), encode_ulid(11, 0))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            monotonic_next("bad", 1, 1)
        with self.assertRaises(ValueError):
            monotonic_next(None, -1, 1)
        with self.assertRaises(ValueError):
            monotonic_next(None, 1, MAX_RANDOMNESS + 1)
        with self.assertRaises(TypeError):
            monotonic_next(None, 1.5, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            monotonic_next(5, 1, 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
