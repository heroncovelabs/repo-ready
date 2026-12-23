import pytest

from repo_ready.ulid_monotonic_encoder_a23p1_d23m2_035 import (
    CROCKFORD_ALPHABET,
    MAX_RANDOMNESS,
    MAX_TIMESTAMP_MS,
    ULID_LENGTH,
    DecodedUlid,
    MonotonicUlidEncoder,
    decode_ulid,
    encode_ulid,
    next_monotonic_ulid,
)

# Reference vector from the ULID specification's example timestamp.
SPEC_TIMESTAMP_MS = 1469918176385
SPEC_TIMESTAMP_TEXT = "01ARYZ6S41"


class TestEncode:
    def test_zero(self) -> None:
        assert encode_ulid(0, 0) == "0" * 26

    def test_maximum(self) -> None:
        assert encode_ulid(MAX_TIMESTAMP_MS, MAX_RANDOMNESS) == "7" + "Z" * 25

    def test_spec_timestamp_prefix(self) -> None:
        assert encode_ulid(SPEC_TIMESTAMP_MS, 0) == SPEC_TIMESTAMP_TEXT + "0" * 16

    def test_randomness_occupies_last_sixteen_chars(self) -> None:
        assert encode_ulid(0, 1) == "0" * 25 + "1"
        assert encode_ulid(0, MAX_RANDOMNESS) == "0" * 10 + "Z" * 16
        assert encode_ulid(1, 0) == "0" * 9 + "1" + "0" * 16

    def test_known_value(self) -> None:
        assert encode_ulid(SPEC_TIMESTAMP_MS, 0x0123456789ABCDEF0123) == "01ARYZ6S4104HMASW9NF6YY093"

    def test_output_shape_and_alphabet(self) -> None:
        ulid = encode_ulid(SPEC_TIMESTAMP_MS, 0xDEADBEEF)
        assert len(ulid) == ULID_LENGTH
        assert set(ulid) <= set(CROCKFORD_ALPHABET)

    def test_deterministic(self) -> None:
        assert encode_ulid(123456789, 987654321) == encode_ulid(123456789, 987654321)

    def test_lexicographic_order_matches_numeric_order(self) -> None:
        pairs = [(0, 5), (0, 6), (1, 0), (SPEC_TIMESTAMP_MS, 0), (SPEC_TIMESTAMP_MS, MAX_RANDOMNESS), (MAX_TIMESTAMP_MS, 0)]
        encoded = [encode_ulid(t, r) for t, r in pairs]
        assert encoded == sorted(encoded)

    @pytest.mark.parametrize("timestamp_ms", [-1, MAX_TIMESTAMP_MS + 1])
    def test_timestamp_out_of_range(self, timestamp_ms: int) -> None:
        with pytest.raises(ValueError, match="timestamp_ms"):
            encode_ulid(timestamp_ms, 0)

    @pytest.mark.parametrize("randomness", [-1, MAX_RANDOMNESS + 1])
    def test_randomness_out_of_range(self, randomness: int) -> None:
        with pytest.raises(ValueError, match="randomness"):
            encode_ulid(0, randomness)

    @pytest.mark.parametrize("bad", [1.0, "1", None, True, b"\x00"])
    def test_rejects_non_int_timestamp(self, bad: object) -> None:
        with pytest.raises(TypeError, match="timestamp_ms"):
            encode_ulid(bad, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [1.0, "1", None, False, bytes(10)])
    def test_rejects_non_int_randomness(self, bad: object) -> None:
        with pytest.raises(TypeError, match="randomness"):
            encode_ulid(0, bad)  # type: ignore[arg-type]


class TestDecode:
    @pytest.mark.parametrize(
        ("timestamp_ms", "randomness"),
        [(0, 0), (1, 1), (SPEC_TIMESTAMP_MS, 0x0123456789ABCDEF0123), (MAX_TIMESTAMP_MS, MAX_RANDOMNESS)],
    )
    def test_round_trip(self, timestamp_ms: int, randomness: int) -> None:
        decoded = decode_ulid(encode_ulid(timestamp_ms, randomness))
        assert decoded == DecodedUlid(timestamp_ms, randomness)
        assert decoded.timestamp_ms == timestamp_ms
        assert decoded.randomness == randomness

    def test_case_insensitive(self) -> None:
        assert decode_ulid("01aryz6s4104hmasw9nf6yy093") == decode_ulid("01ARYZ6S4104HMASW9NF6YY093")

    @pytest.mark.parametrize("length", [0, 25, 27])
    def test_wrong_length(self, length: int) -> None:
        with pytest.raises(ValueError, match="26 characters"):
            decode_ulid("0" * length)

    @pytest.mark.parametrize("char", ["I", "L", "O", "U", "i", "-", " ", "é"])
    def test_invalid_character(self, char: str) -> None:
        text = "0" * 12 + char + "0" * 13
        with pytest.raises(ValueError, match="index 12"):
            decode_ulid(text)

    def test_overflow(self) -> None:
        with pytest.raises(ValueError, match="128-bit"):
            decode_ulid("8" + "0" * 25)

    @pytest.mark.parametrize("bad", [None, 0, b"0" * 26])
    def test_rejects_non_str(self, bad: object) -> None:
        with pytest.raises(TypeError, match="ulid"):
            decode_ulid(bad)  # type: ignore[arg-type]


class TestNextMonotonic:
    def test_without_previous_encodes_directly(self) -> None:
        assert next_monotonic_ulid(None, SPEC_TIMESTAMP_MS, 42) == encode_ulid(SPEC_TIMESTAMP_MS, 42)

    def test_later_timestamp_uses_new_randomness(self) -> None:
        previous = encode_ulid(100, 500)
        assert next_monotonic_ulid(previous, 101, 7) == encode_ulid(101, 7)

    def test_same_timestamp_increments_randomness(self) -> None:
        previous = encode_ulid(100, 500)
        assert next_monotonic_ulid(previous, 100, 7) == encode_ulid(100, 501)

    def test_backwards_clock_keeps_previous_timestamp(self) -> None:
        previous = encode_ulid(100, 500)
        assert next_monotonic_ulid(previous, 50, 7) == encode_ulid(100, 501)

    def test_increment_carries_across_characters(self) -> None:
        previous = encode_ulid(100, 0x1F)
        result = next_monotonic_ulid(previous, 100, 0)
        assert result == encode_ulid(100, 0x20)
        assert result[-2:] == "10"

    def test_result_sorts_after_previous(self) -> None:
        previous = encode_ulid(100, MAX_RANDOMNESS - 1)
        result = next_monotonic_ulid(previous, 100, 0)
        assert result > previous
        assert decode_ulid(result) == DecodedUlid(100, MAX_RANDOMNESS)

    def test_overflow_raises(self) -> None:
        previous = encode_ulid(100, MAX_RANDOMNESS)
        with pytest.raises(ValueError, match="overflow"):
            next_monotonic_ulid(previous, 100, 0)

    def test_overflow_resolved_by_later_timestamp(self) -> None:
        previous = encode_ulid(100, MAX_RANDOMNESS)
        assert next_monotonic_ulid(previous, 101, 0) == encode_ulid(101, 0)

    def test_lowercase_previous_accepted(self) -> None:
        previous = encode_ulid(100, 500).lower()
        assert next_monotonic_ulid(previous, 100, 0) == encode_ulid(100, 501)

    def test_invalid_previous(self) -> None:
        with pytest.raises(ValueError, match="26 characters"):
            next_monotonic_ulid("short", 100, 0)

    def test_validates_arguments_even_when_incrementing(self) -> None:
        previous = encode_ulid(100, 500)
        with pytest.raises(ValueError, match="randomness"):
            next_monotonic_ulid(previous, 100, -1)
        with pytest.raises(TypeError, match="timestamp_ms"):
            next_monotonic_ulid(previous, "100", 0)  # type: ignore[arg-type]


class TestMonotonicUlidEncoder:
    def test_sequence_is_strictly_increasing(self) -> None:
        encoder = MonotonicUlidEncoder()
        steps = [(100, 900), (100, 5), (100, 5), (99, 5), (101, 3), (101, 8)]
        issued = [encoder.encode(t, r) for t, r in steps]
        assert [decode_ulid(u) for u in issued] == [
            DecodedUlid(100, 900),
            DecodedUlid(100, 901),
            DecodedUlid(100, 902),
            DecodedUlid(100, 903),
            DecodedUlid(101, 3),
            DecodedUlid(101, 4),
        ]
        assert issued == sorted(issued)
        assert len(set(issued)) == len(issued)
        assert encoder.last == issued[-1]

    def test_starts_empty(self) -> None:
        assert MonotonicUlidEncoder().last is None

    def test_seed_is_canonicalised(self) -> None:
        seed = encode_ulid(100, 500)
        encoder = MonotonicUlidEncoder(seed.lower())
        assert encoder.last == seed
        assert encoder.encode(100, 0) == encode_ulid(100, 501)

    def test_invalid_seed(self) -> None:
        with pytest.raises(ValueError):
            MonotonicUlidEncoder("not-a-ulid")

    def test_state_unchanged_after_error(self) -> None:
        seed = encode_ulid(100, MAX_RANDOMNESS)
        encoder = MonotonicUlidEncoder(seed)
        with pytest.raises(ValueError, match="overflow"):
            encoder.encode(100, 0)
        assert encoder.last == seed
        with pytest.raises(ValueError, match="timestamp_ms"):
            encoder.encode(-1, 0)
        assert encoder.last == seed
        assert encoder.encode(101, 0) == encode_ulid(101, 0)
