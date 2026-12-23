import unittest
from dataclasses import FrozenInstanceError

from repo_ready.ulid_monotonic_encoder_a23p1 import (
    ENCODING,
    MAX_RANDOMNESS,
    MAX_TIMESTAMP,
    ULID_LENGTH,
    DecodedUlid,
    MonotonicUlidEncoder,
    decode_ulid,
    encode_ulid,
)

SPEC_TIMESTAMP = 1469918176385
MAX_ULID = "7" + "Z" * 25


class TestEncodeUlid(unittest.TestCase):
    def test_all_zero(self) -> None:
        self.assertEqual(encode_ulid(0, 0), "0" * 26)

    def test_maximum(self) -> None:
        self.assertEqual(encode_ulid(MAX_TIMESTAMP, MAX_RANDOMNESS), MAX_ULID)

    def test_component_boundaries(self) -> None:
        self.assertEqual(encode_ulid(0, 1), "0" * 25 + "1")
        self.assertEqual(encode_ulid(1, 0), "0000000001" + "0" * 16)
        self.assertEqual(encode_ulid(0, MAX_RANDOMNESS), "0" * 10 + "Z" * 16)
        self.assertEqual(encode_ulid(MAX_TIMESTAMP, 0), "7" + "Z" * 9 + "0" * 16)

    def test_known_spec_timestamp(self) -> None:
        self.assertEqual(encode_ulid(SPEC_TIMESTAMP, 0)[:10], "01ARYZ6S41")

    def test_each_symbol_in_last_position(self) -> None:
        for index, char in enumerate(ENCODING):
            self.assertEqual(encode_ulid(0, index), "0" * 25 + char)

    def test_bytes_randomness_matches_int(self) -> None:
        raw = bytes(range(1, 11))
        self.assertEqual(
            encode_ulid(SPEC_TIMESTAMP, raw),
            encode_ulid(SPEC_TIMESTAMP, int.from_bytes(raw, "big")),
        )
        self.assertEqual(encode_ulid(0, b"\xff" * 10), "0" * 10 + "Z" * 16)

    def test_output_is_canonical(self) -> None:
        ulid = encode_ulid(SPEC_TIMESTAMP, 0x0123456789ABCDEF0123)
        self.assertEqual(len(ulid), ULID_LENGTH)
        self.assertTrue(set(ulid) <= set(ENCODING))
        self.assertEqual(ulid, encode_ulid(SPEC_TIMESTAMP, 0x0123456789ABCDEF0123))

    def test_lexicographic_order_follows_timestamp(self) -> None:
        self.assertLess(encode_ulid(1, MAX_RANDOMNESS), encode_ulid(2, 0))

    def test_timestamp_out_of_range(self) -> None:
        for bad in (-1, MAX_TIMESTAMP + 1):
            with self.assertRaisesRegex(ValueError, "timestamp_ms must be in"):
                encode_ulid(bad, 0)

    def test_randomness_out_of_range(self) -> None:
        for bad in (-1, MAX_RANDOMNESS + 1):
            with self.assertRaisesRegex(ValueError, "randomness must be in"):
                encode_ulid(0, bad)

    def test_randomness_bytes_wrong_length(self) -> None:
        for bad in (b"", b"\x00" * 9, b"\x00" * 11):
            with self.assertRaisesRegex(ValueError, "exactly 10"):
                encode_ulid(0, bad)

    def test_timestamp_wrong_type(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.assertRaises(TypeError):
                encode_ulid(bad, 0)  # type: ignore[arg-type]

    def test_randomness_wrong_type(self) -> None:
        for bad in (1.0, "1", None, False, bytearray(10)):
            with self.assertRaises(TypeError):
                encode_ulid(0, bad)  # type: ignore[arg-type]


class TestDecodeUlid(unittest.TestCase):
    def test_round_trip(self) -> None:
        cases = [
            (0, 0),
            (0, 1),
            (1, 0),
            (SPEC_TIMESTAMP, 0x0123456789ABCDEF0123),
            (MAX_TIMESTAMP, MAX_RANDOMNESS),
        ]
        for timestamp_ms, randomness in cases:
            decoded = decode_ulid(encode_ulid(timestamp_ms, randomness))
            self.assertEqual(decoded, DecodedUlid(timestamp_ms, randomness))

    def test_spec_example(self) -> None:
        example = "01ARZ3NDEKTSV4RRFFQ69G5FAV"
        decoded = decode_ulid(example)
        self.assertEqual(decoded.timestamp_ms, 1469922850259)
        self.assertEqual(
            encode_ulid(decoded.timestamp_ms, decoded.randomness), example
        )

    def test_maximum(self) -> None:
        self.assertEqual(
            decode_ulid(MAX_ULID), DecodedUlid(MAX_TIMESTAMP, MAX_RANDOMNESS)
        )

    def test_lowercase_accepted(self) -> None:
        ulid = encode_ulid(SPEC_TIMESTAMP, 12345)
        self.assertEqual(decode_ulid(ulid.lower()), decode_ulid(ulid))

    def test_crockford_aliases(self) -> None:
        self.assertEqual(decode_ulid("O" * 26), DecodedUlid(0, 0))
        self.assertEqual(decode_ulid("o" * 25 + "I"), DecodedUlid(0, 1))
        self.assertEqual(decode_ulid("0" * 25 + "l"), DecodedUlid(0, 1))
        self.assertEqual(decode_ulid("0" * 25 + "L"), DecodedUlid(0, 1))

    def test_randomness_bytes(self) -> None:
        raw = bytes(range(10, 20))
        decoded = decode_ulid(encode_ulid(5, raw))
        self.assertEqual(decoded.randomness_bytes, raw)
        self.assertEqual(DecodedUlid(0, 0).randomness_bytes, b"\x00" * 10)

    def test_decoded_is_frozen(self) -> None:
        decoded = decode_ulid("0" * 26)
        with self.assertRaises(FrozenInstanceError):
            decoded.timestamp_ms = 1  # type: ignore[misc]

    def test_wrong_length(self) -> None:
        for bad in ("", "0" * 25, "0" * 27):
            with self.assertRaisesRegex(ValueError, "26 characters"):
                decode_ulid(bad)

    def test_invalid_characters(self) -> None:
        for char in ("U", "u", "-", " ", "!", "é"):
            bad = "0" * 13 + char + "0" * 12
            with self.assertRaisesRegex(ValueError, "position 13"):
                decode_ulid(bad)

    def test_overflow_rejected(self) -> None:
        for first in "89ABZ":
            with self.assertRaisesRegex(ValueError, "128-bit maximum"):
                decode_ulid(first + "0" * 25)

    def test_wrong_type(self) -> None:
        for bad in (None, 0, b"0" * 26):
            with self.assertRaises(TypeError):
                decode_ulid(bad)  # type: ignore[arg-type]


class TestMonotonicUlidEncoder(unittest.TestCase):
    def test_last_is_none_initially(self) -> None:
        self.assertIsNone(MonotonicUlidEncoder().last)

    def test_first_uses_supplied_randomness(self) -> None:
        encoder = MonotonicUlidEncoder()
        ulid = encoder.encode(SPEC_TIMESTAMP, 42)
        self.assertEqual(ulid, encode_ulid(SPEC_TIMESTAMP, 42))
        self.assertEqual(encoder.last, ulid)

    def test_same_millisecond_increments(self) -> None:
        encoder = MonotonicUlidEncoder()
        ulids = [encoder.encode(SPEC_TIMESTAMP, r) for r in (100, 7, MAX_RANDOMNESS)]
        self.assertEqual(
            [decode_ulid(u).randomness for u in ulids], [100, 101, 102]
        )
        self.assertEqual(ulids, sorted(ulids))
        self.assertEqual(len(set(ulids)), 3)

    def test_increment_carries_across_characters(self) -> None:
        encoder = MonotonicUlidEncoder()
        self.assertEqual(encoder.encode(0, 31), "0" * 25 + "Z")
        self.assertEqual(encoder.encode(0, 0), "0" * 24 + "10")

    def test_new_millisecond_uses_supplied_randomness(self) -> None:
        encoder = MonotonicUlidEncoder()
        encoder.encode(10, 500)
        encoder.encode(10, 0)
        ulid = encoder.encode(11, 3)
        self.assertEqual(decode_ulid(ulid), DecodedUlid(11, 3))

    def test_accepts_bytes_randomness(self) -> None:
        encoder = MonotonicUlidEncoder()
        first = encoder.encode(1, b"\x00" * 9 + b"\x05")
        second = encoder.encode(1, b"\xff" * 10)
        self.assertEqual(decode_ulid(first).randomness, 5)
        self.assertEqual(decode_ulid(second).randomness, 6)

    def test_overflow_raises_and_preserves_state(self) -> None:
        encoder = MonotonicUlidEncoder()
        top = encoder.encode(9, MAX_RANDOMNESS)
        with self.assertRaisesRegex(ValueError, "overflow within millisecond 9"):
            encoder.encode(9, 0)
        self.assertEqual(encoder.last, top)
        self.assertEqual(encoder.encode(10, 0), encode_ulid(10, 0))

    def test_backwards_timestamp_raises_and_preserves_state(self) -> None:
        encoder = MonotonicUlidEncoder()
        last = encoder.encode(100, 1)
        with self.assertRaisesRegex(ValueError, "earlier than the previous"):
            encoder.encode(99, 1)
        self.assertEqual(encoder.last, last)

    def test_invalid_inputs_do_not_change_state(self) -> None:
        encoder = MonotonicUlidEncoder()
        last = encoder.encode(5, 5)
        with self.assertRaises(ValueError):
            encoder.encode(MAX_TIMESTAMP + 1, 0)
        with self.assertRaises(ValueError):
            encoder.encode(5, MAX_RANDOMNESS + 1)
        with self.assertRaises(TypeError):
            encoder.encode(5, "x")  # type: ignore[arg-type]
        self.assertEqual(encoder.last, last)
        self.assertEqual(encoder.encode(5, 0), encode_ulid(5, 6))

    def test_independent_instances_are_deterministic(self) -> None:
        steps = [(1, 9), (1, 0), (2, 4), (2, 0), (2, 0), (7, 1)]
        first = MonotonicUlidEncoder()
        second = MonotonicUlidEncoder()
        out_first = [first.encode(t, r) for t, r in steps]
        out_second = [second.encode(t, r) for t, r in steps]
        self.assertEqual(out_first, out_second)
        self.assertEqual(out_first, sorted(out_first))
        self.assertEqual(len(set(out_first)), len(steps))


if __name__ == "__main__":
    unittest.main()
