import pytest

from repo_ready.ulid_monotonic_encoder_c23p1 import (
    ALPHABET,
    MAX_RANDOMNESS,
    MAX_TIMESTAMP_MS,
    MonotonicULIDGenerator,
    decode_ulid,
    encode_ulid,
)


def test_alphabet_is_crockford() -> None:
    assert ALPHABET == "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    assert len(set(ALPHABET)) == 32


def test_encode_zero_is_all_zeros() -> None:
    assert encode_ulid(0, 0) == "0" * 26


def test_encode_max_is_leading_seven_then_z() -> None:
    assert encode_ulid(MAX_TIMESTAMP_MS, MAX_RANDOMNESS) == "7" + "Z" * 25


def test_encode_known_vector() -> None:
    # Canonical example from the ULID specification.
    assert encode_ulid(1469918176385, 0) == "01ARYZ6S410000000000000000"


def test_encode_length_and_alphabet() -> None:
    text = encode_ulid(1234567890123, 987654321)
    assert len(text) == 26
    assert set(text) <= set(ALPHABET)


def test_decode_known_vector() -> None:
    assert decode_ulid("01ARYZ6S410000000000000000") == (1469918176385, 0)


def test_roundtrip_boundaries() -> None:
    for ts in (0, 1, 31, 32, MAX_TIMESTAMP_MS):
        for rnd in (0, 1, 31, 32, MAX_RANDOMNESS):
            assert decode_ulid(encode_ulid(ts, rnd)) == (ts, rnd)


def test_decode_accepts_lowercase() -> None:
    assert decode_ulid("01arYz6s410000000000000000") == (1469918176385, 0)


def test_decode_accepts_crockford_aliases() -> None:
    upper = "01ARYZ6S410000000000000000"
    aliased = upper.replace("0", "O").replace("1", "I")
    assert decode_ulid(aliased) == decode_ulid(upper)
    assert decode_ulid("LLLLLLLLLLLLLLLLLLLLLLLLLL") == decode_ulid("11111111111111111111111111")
    assert decode_ulid("oooooooooooooooooooooooooo") == (0, 0)


@pytest.mark.parametrize("ts", [-1, MAX_TIMESTAMP_MS + 1])
def test_encode_rejects_timestamp_out_of_range(ts: int) -> None:
    with pytest.raises(ValueError):
        encode_ulid(ts, 0)


@pytest.mark.parametrize("rnd", [-1, MAX_RANDOMNESS + 1])
def test_encode_rejects_randomness_out_of_range(rnd: int) -> None:
    with pytest.raises(ValueError):
        encode_ulid(0, rnd)


@pytest.mark.parametrize("ts, rnd", [(1.5, 0), ("1", 0), (None, 0), (True, 0)])
def test_encode_rejects_non_int_timestamp(ts: object, rnd: object) -> None:
    with pytest.raises(TypeError):
        encode_ulid(ts, rnd)  # type: ignore[arg-type]


def test_encode_rejects_non_int_randomness() -> None:
    with pytest.raises(TypeError):
        encode_ulid(0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encode_ulid(0, False)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    ["", "0" * 25, "0" * 27, "0" * 26 + "0", "U" + "0" * 25, "!" + "0" * 25, "0" * 25 + "-"],
)
def test_decode_rejects_bad_length_or_chars(text: str) -> None:
    with pytest.raises(ValueError):
        decode_ulid(text)


def test_decode_rejects_u_and_symbols() -> None:
    with pytest.raises(ValueError):
        decode_ulid("U" * 26)


def test_decode_rejects_overflow_beyond_128_bits() -> None:
    with pytest.raises(ValueError):
        decode_ulid("8" + "0" * 25)
    with pytest.raises(ValueError):
        decode_ulid("Z" * 26)


@pytest.mark.parametrize("value", [None, 123, b"0" * 26])
def test_decode_rejects_non_str(value: object) -> None:
    with pytest.raises(TypeError):
        decode_ulid(value)  # type: ignore[arg-type]


def test_monotonic_new_millisecond_uses_supplied_randomness() -> None:
    gen = MonotonicULIDGenerator()
    assert gen.next_ulid(1000, 5) == encode_ulid(1000, 5)


def test_monotonic_same_millisecond_increments() -> None:
    gen = MonotonicULIDGenerator()
    first = gen.next_ulid(1000, 5)
    second = gen.next_ulid(1000, 999)  # supplied randomness ignored within same ms
    third = gen.next_ulid(1000, 0)
    assert decode_ulid(first) == (1000, 5)
    assert decode_ulid(second) == (1000, 6)
    assert decode_ulid(third) == (1000, 7)
    assert first < second < third


def test_monotonic_new_millisecond_resets_randomness() -> None:
    gen = MonotonicULIDGenerator()
    gen.next_ulid(1000, 50)
    assert decode_ulid(gen.next_ulid(1001, 3)) == (1001, 3)


def test_monotonic_output_is_strictly_increasing_sequence() -> None:
    gen = MonotonicULIDGenerator()
    seq = [gen.next_ulid(ts, 0) for ts in (1, 1, 1, 2, 2, 10, 10, 11)]
    assert seq == sorted(seq)
    assert len(set(seq)) == len(seq)


def test_monotonic_is_deterministic() -> None:
    a = MonotonicULIDGenerator()
    b = MonotonicULIDGenerator()
    inputs = [(5, 1), (5, 0), (6, 9)]
    assert [a.next_ulid(t, r) for t, r in inputs] == [b.next_ulid(t, r) for t, r in inputs]


def test_monotonic_rejects_backwards_timestamp() -> None:
    gen = MonotonicULIDGenerator()
    gen.next_ulid(2000, 0)
    with pytest.raises(ValueError):
        gen.next_ulid(1999, 0)


def test_monotonic_overflow_within_same_millisecond() -> None:
    gen = MonotonicULIDGenerator()
    gen.next_ulid(7, MAX_RANDOMNESS - 1)
    assert decode_ulid(gen.next_ulid(7, 0)) == (7, MAX_RANDOMNESS)
    with pytest.raises(OverflowError):
        gen.next_ulid(7, 0)


def test_monotonic_overflow_does_not_advance_state() -> None:
    gen = MonotonicULIDGenerator()
    gen.next_ulid(7, MAX_RANDOMNESS)
    with pytest.raises(OverflowError):
        gen.next_ulid(7, 0)
    # A later millisecond still works.
    assert decode_ulid(gen.next_ulid(8, 1)) == (8, 1)


def test_monotonic_validates_inputs() -> None:
    gen = MonotonicULIDGenerator()
    with pytest.raises(ValueError):
        gen.next_ulid(-1, 0)
    with pytest.raises(ValueError):
        gen.next_ulid(MAX_TIMESTAMP_MS + 1, 0)
    with pytest.raises(ValueError):
        gen.next_ulid(0, MAX_RANDOMNESS + 1)
    with pytest.raises(TypeError):
        gen.next_ulid("0", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gen.next_ulid(0, None)  # type: ignore[arg-type]
    # Invalid calls must not change state.
    assert decode_ulid(gen.next_ulid(0, 0)) == (0, 0)
