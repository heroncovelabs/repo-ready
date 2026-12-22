import unittest

from repo_ready.ulid_monotonic_encoder import (
    MAX_RANDOMNESS,
    MAX_TIMESTAMP_MS,
    DecodedUlid,
    MonotonicUlidEncoder,
    decode_ulid,
    encode_ulid,
)

# Reference ULID from the ulid reference implementation's decodeTime example.
SPEC_ULID = "01ARYZ6S41TSV4RRFFQ69G5FAV"
SPEC_TIMESTAMP_MS = 1469918176385


class TestEncode(unittest.TestCase):
    def test_minimum_value(self) -> None:
        self.assertEqual(encode_ulid(0, 0), "0" * 26)

    def test_maximum_value(self) -> None:
        self.assertEqual(
            encode_ulid(MAX_TIMESTAMP_MS, MAX_RANDOMNESS), "7" + "Z" * 25
        )

    def test_timestamp_occupies_first_ten_characters(self) -> None:
        ulid = encode_ulid(SPEC_TIMESTAMP_MS, 0)
        self.assertEqual(ulid[:10], SPEC_ULID[:10])
        self.assertEqual(ulid[10:], "0" * 16)

    def test_randomness_occupies_last_sixteen_characters(self) -> None:
        self.assertEqual(encode_ulid(0, 1), "0" * 25 + "1")
        self.assertEqual(encode_ulid(0, MAX_RANDOMNESS), "0" * 10 + "Z" * 16)

    def test_bytes_randomness_matches_int(self) -> None:
        raw = bytes(range(1, 11))
        self.assertEqual(
            encode_ulid(123, raw), encode_ulid(123, int.from_bytes(raw, "big"))
        )
        self.assertEqual(
            encode_ulid(123, bytearray(raw)), encode_ulid(123, raw)
        )

    def test_output_is_deterministic_and_uppercase_crockford(self) -> None:
        first = encode_ulid(SPEC_TIMESTAMP_MS, 0xABCDEF0123456789ABCD)
        second = encode_ulid(SPEC_TIMESTAMP_MS, 0xABCDEF0123456789ABCD)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 26)
        self.assertTrue(set(first) <= set("0123456789ABCDEFGHJKMNPQRSTVWXYZ"))

    def test_lexicographic_order_follows_numeric_order(self) -> None:
        pairs = [(0, 0), (0, 1), (1, 0), (SPEC_TIMESTAMP_MS, 5),
                 (SPEC_TIMESTAMP_MS + 1, 0), (MAX_TIMESTAMP_MS, 0)]
        encoded = [encode_ulid(ts, rnd) for ts, rnd in pairs]
        self.assertEqual(encoded, sorted(encoded))


class TestEncodeErrors(unittest.TestCase):
    def test_timestamp_out_of_range(self) -> None:
        for bad in (-1, MAX_TIMESTAMP_MS + 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                encode_ulid(bad, 0)

    def test_randomness_out_of_range(self) -> None:
        for bad in (-1, MAX_RANDOMNESS + 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                encode_ulid(0, bad)

    def test_randomness_bytes_wrong_length(self) -> None:
        for bad in (b"", b"\x00" * 9, b"\x00" * 11):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                encode_ulid(0, bad)

    def test_timestamp_wrong_type(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                encode_ulid(bad, 0)  # type: ignore[arg-type]

    def test_randomness_wrong_type(self) -> None:
        for bad in (1.0, "1", None, False, [0] * 10):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                encode_ulid(0, bad)  # type: ignore[arg-type]


class TestDecode(unittest.TestCase):
    def test_spec_reference_timestamp(self) -> None:
        self.assertEqual(decode_ulid(SPEC_ULID).timestamp_ms, SPEC_TIMESTAMP_MS)

    def test_round_trip(self) -> None:
        cases = [(0, 0), (1, 1), (SPEC_TIMESTAMP_MS, 0x0123456789ABCDEF0123),
                 (MAX_TIMESTAMP_MS, MAX_RANDOMNESS)]
        for ts, rnd in cases:
            with self.subTest(ts=ts, rnd=rnd):
                self.assertEqual(
                    decode_ulid(encode_ulid(ts, rnd)), DecodedUlid(ts, rnd)
                )

    def test_spec_reference_round_trip(self) -> None:
        decoded = decode_ulid(SPEC_ULID)
        self.assertEqual(
            encode_ulid(decoded.timestamp_ms, decoded.randomness), SPEC_ULID
        )

    def test_lowercase_is_accepted(self) -> None:
        self.assertEqual(decode_ulid(SPEC_ULID.lower()), decode_ulid(SPEC_ULID))

    def test_crockford_aliases(self) -> None:
        canonical = decode_ulid("0" * 24 + "10")
        for alias in ("O" * 24 + "IO", "o" * 24 + "lo", "0" * 24 + "L0"):
            with self.subTest(alias=alias):
                self.assertEqual(decode_ulid(alias), canonical)


class TestDecodeErrors(unittest.TestCase):
    def test_wrong_length(self) -> None:
        for bad in ("", SPEC_ULID[:-1], SPEC_ULID + "0"):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                decode_ulid(bad)

    def test_invalid_characters(self) -> None:
        for char in ("U", "u", "-", " ", "*", "é"):
            bad = SPEC_ULID[:-1] + char
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "position 25"):
                    decode_ulid(bad)

    def test_overflow_beyond_128_bits(self) -> None:
        with self.assertRaisesRegex(ValueError, "128 bits"):
            decode_ulid("8" + "0" * 25)

    def test_wrong_type(self) -> None:
        for bad in (None, 123, SPEC_ULID.encode()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                decode_ulid(bad)  # type: ignore[arg-type]


class TestMonotonicEncoder(unittest.TestCase):
    def test_first_call_uses_inputs_verbatim(self) -> None:
        encoder = MonotonicUlidEncoder()
        self.assertEqual(encoder.encode(1000, 42), encode_ulid(1000, 42))

    def test_same_millisecond_increments_previous_randomness(self) -> None:
        encoder = MonotonicUlidEncoder()
        first = encoder.encode(1000, 42)
        second = encoder.encode(1000, 7)
        third = encoder.encode(1000, MAX_RANDOMNESS)
        self.assertEqual(decode_ulid(second), DecodedUlid(1000, 43))
        self.assertEqual(decode_ulid(third), DecodedUlid(1000, 44))
        self.assertLess(first, second)
        self.assertLess(second, third)

    def test_increment_carries_across_characters(self) -> None:
        encoder = MonotonicUlidEncoder()
        self.assertEqual(encoder.encode(0, 31), "0" * 24 + "0Z")
        self.assertEqual(encoder.encode(0, 0), "0" * 24 + "10")

    def test_advancing_timestamp_uses_new_randomness(self) -> None:
        encoder = MonotonicUlidEncoder()
        encoder.encode(1000, 500)
        self.assertEqual(
            decode_ulid(encoder.encode(1001, 3)), DecodedUlid(1001, 3)
        )

    def test_clock_regression_keeps_previous_timestamp(self) -> None:
        encoder = MonotonicUlidEncoder()
        first = encoder.encode(2000, 10)
        second = encoder.encode(1500, 0)
        self.assertEqual(decode_ulid(second), DecodedUlid(2000, 11))
        self.assertLess(first, second)

    def test_overflow_raises_and_preserves_state(self) -> None:
        encoder = MonotonicUlidEncoder()
        encoder.encode(1000, MAX_RANDOMNESS)
        with self.assertRaises(OverflowError):
            encoder.encode(1000, 0)
        with self.assertRaises(OverflowError):
            encoder.encode(999, 0)
        self.assertEqual(
            decode_ulid(encoder.encode(1001, 0)), DecodedUlid(1001, 0)
        )

    def test_sequence_is_strictly_increasing_and_deterministic(self) -> None:
        inputs = [(5, 100), (5, 1), (5, 2), (4, 0), (6, 0), (6, 0)]

        def run() -> list:
            encoder = MonotonicUlidEncoder()
            return [encoder.encode(ts, rnd) for ts, rnd in inputs]

        ulids = run()
        self.assertEqual(ulids, run())
        self.assertEqual(ulids, sorted(set(ulids)))

    def test_bytes_randomness_supported(self) -> None:
        encoder = MonotonicUlidEncoder()
        encoder.encode(7, b"\x00" * 9 + b"\x05")
        self.assertEqual(
            decode_ulid(encoder.encode(7, b"\xff" * 10)), DecodedUlid(7, 6)
        )

    def test_invalid_input_does_not_change_state(self) -> None:
        encoder = MonotonicUlidEncoder()
        encoder.encode(1000, 1)
        with self.assertRaises(ValueError):
            encoder.encode(-1, 0)
        with self.assertRaises(TypeError):
            encoder.encode(1000, "x")  # type: ignore[arg-type]
        self.assertEqual(
            decode_ulid(encoder.encode(1000, 0)), DecodedUlid(1000, 2)
        )


if __name__ == "__main__":
    unittest.main()
