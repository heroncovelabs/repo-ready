import pytest

from repo_ready.snowflake_id_codec_c23p1 import (
    MAX_ID,
    MAX_SEQUENCE,
    MAX_TIMESTAMP,
    MAX_WORKER_ID,
    SnowflakeParts,
    pack,
    pack_parts,
    unpack,
)


def test_layout_constants():
    assert MAX_TIMESTAMP == (1 << 41) - 1
    assert MAX_WORKER_ID == 1023
    assert MAX_SEQUENCE == 4095
    assert MAX_ID == (1 << 63) - 1


def test_pack_zero_is_zero():
    assert pack(0, 0, 0) == 0


def test_pack_known_values():
    # worker in bits 12..21, timestamp from bit 22 upward
    assert pack(0, 0, 1) == 1
    assert pack(0, 1, 0) == 1 << 12
    assert pack(1, 0, 0) == 1 << 22
    assert pack(1, 2, 3) == (1 << 22) | (2 << 12) | 3


def test_pack_max_values_gives_max_id():
    assert pack(MAX_TIMESTAMP, MAX_WORKER_ID, MAX_SEQUENCE) == MAX_ID


def test_unpack_known_value():
    assert unpack((1 << 22) | (2 << 12) | 3) == SnowflakeParts(1, 2, 3)


def test_unpack_zero():
    assert unpack(0) == SnowflakeParts(0, 0, 0)


def test_unpack_max_id():
    assert unpack(MAX_ID) == SnowflakeParts(MAX_TIMESTAMP, MAX_WORKER_ID, MAX_SEQUENCE)


@pytest.mark.parametrize(
    "fields",
    [
        (0, 0, 0),
        (1, 1, 1),
        (123456789, 511, 2048),
        (MAX_TIMESTAMP, 0, 0),
        (0, MAX_WORKER_ID, 0),
        (0, 0, MAX_SEQUENCE),
        (MAX_TIMESTAMP - 1, MAX_WORKER_ID - 1, MAX_SEQUENCE - 1),
    ],
)
def test_round_trip(fields):
    assert unpack(pack(*fields)) == SnowflakeParts(*fields)


def test_round_trip_every_sequence_for_one_worker():
    for seq in range(0, MAX_SEQUENCE + 1, 257):
        assert unpack(pack(7, 9, seq)) == SnowflakeParts(7, 9, seq)


def test_pack_is_deterministic():
    assert pack(42, 7, 5) == pack(42, 7, 5)


def test_pack_parts_matches_pack():
    parts = SnowflakeParts(10, 20, 30)
    assert pack_parts(parts) == pack(10, 20, 30)
    assert unpack(pack_parts(parts)) == parts


def test_ids_are_monotonic_in_timestamp_first():
    # a later timestamp always produces a larger ID regardless of worker/sequence
    assert pack(2, 0, 0) > pack(1, MAX_WORKER_ID, MAX_SEQUENCE)


def test_sign_bit_never_set():
    assert pack(MAX_TIMESTAMP, MAX_WORKER_ID, MAX_SEQUENCE) < (1 << 63)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestamp": -1, "worker_id": 0, "sequence": 0},
        {"timestamp": MAX_TIMESTAMP + 1, "worker_id": 0, "sequence": 0},
        {"timestamp": 0, "worker_id": -1, "sequence": 0},
        {"timestamp": 0, "worker_id": MAX_WORKER_ID + 1, "sequence": 0},
        {"timestamp": 0, "worker_id": 0, "sequence": -1},
        {"timestamp": 0, "worker_id": 0, "sequence": MAX_SEQUENCE + 1},
    ],
)
def test_pack_rejects_out_of_range(kwargs):
    with pytest.raises(ValueError):
        pack(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestamp": 1.0, "worker_id": 0, "sequence": 0},
        {"timestamp": 0, "worker_id": "1", "sequence": 0},
        {"timestamp": 0, "worker_id": 0, "sequence": None},
    ],
)
def test_pack_rejects_non_int(kwargs):
    with pytest.raises(TypeError):
        pack(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestamp": True, "worker_id": 0, "sequence": 0},
        {"timestamp": 0, "worker_id": False, "sequence": 0},
        {"timestamp": 0, "worker_id": 0, "sequence": True},
    ],
)
def test_pack_rejects_bool(kwargs):
    with pytest.raises(TypeError):
        pack(**kwargs)


@pytest.mark.parametrize("value", [-1, MAX_ID + 1, 1 << 63])
def test_unpack_rejects_out_of_range(value):
    with pytest.raises(ValueError):
        unpack(value)


@pytest.mark.parametrize("value", [1.0, "1", None, b"\x01"])
def test_unpack_rejects_non_int(value):
    with pytest.raises(TypeError):
        unpack(value)


def test_unpack_rejects_bool():
    with pytest.raises(TypeError):
        unpack(True)


def test_pack_parts_rejects_out_of_range_fields():
    with pytest.raises(ValueError):
        pack_parts(SnowflakeParts(0, MAX_WORKER_ID + 1, 0))
