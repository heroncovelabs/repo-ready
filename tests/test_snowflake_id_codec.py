import unittest

from repo_ready.snowflake_id_codec import (
    MAX_SEQUENCE,
    MAX_TIMESTAMP_DELTA,
    MAX_WORKER_ID,
    SnowflakeParts,
    pack_snowflake,
    unpack_snowflake,
)


class TestPackSnowflake(unittest.TestCase):
    def test_all_zero(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, 0), 0)

    def test_sequence_only(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, 1), 1)
        self.assertEqual(pack_snowflake(0, 0, 4095), 4095)

    def test_worker_position(self) -> None:
        self.assertEqual(pack_snowflake(0, 1, 0), 1 << 12)
        self.assertEqual(pack_snowflake(0, MAX_WORKER_ID, 0), MAX_WORKER_ID << 12)

    def test_timestamp_position(self) -> None:
        self.assertEqual(pack_snowflake(1, 0, 0), 1 << 22)

    def test_max_fields_yield_max_63_bit_id(self) -> None:
        self.assertEqual(
            pack_snowflake(MAX_TIMESTAMP_DELTA, MAX_WORKER_ID, MAX_SEQUENCE),
            (1 << 63) - 1,
        )

    def test_known_vector(self) -> None:
        # 1000 << 22 | 5 << 12 | 7
        self.assertEqual(pack_snowflake(1000, 5, 7), (1000 << 22) | (5 << 12) | 7)

    def test_result_is_deterministic(self) -> None:
        first = pack_snowflake(123456, 42, 99)
        second = pack_snowflake(123456, 42, 99)
        self.assertEqual(first, second)

    def test_rejects_negative_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(-1, 0, 0)

    def test_rejects_timestamp_overflow(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(MAX_TIMESTAMP_DELTA + 1, 0, 0)

    def test_rejects_negative_worker(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(0, -1, 0)

    def test_rejects_worker_overflow(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(0, MAX_WORKER_ID + 1, 0)

    def test_rejects_negative_sequence(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(0, 0, -1)

    def test_rejects_sequence_overflow(self) -> None:
        with self.assertRaises(ValueError):
            pack_snowflake(0, 0, MAX_SEQUENCE + 1)

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            pack_snowflake(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            pack_snowflake(0, False, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            pack_snowflake(0, 0, True)  # type: ignore[arg-type]

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            pack_snowflake(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            pack_snowflake("1", 0, 0)  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            pack_snowflake(0, None, 0)  # type: ignore[arg-type]


class TestUnpackSnowflake(unittest.TestCase):
    def test_zero(self) -> None:
        self.assertEqual(unpack_snowflake(0), SnowflakeParts(0, 0, 0))

    def test_max_63_bit_id(self) -> None:
        self.assertEqual(
            unpack_snowflake((1 << 63) - 1),
            SnowflakeParts(MAX_TIMESTAMP_DELTA, MAX_WORKER_ID, MAX_SEQUENCE),
        )

    def test_fields_are_isolated(self) -> None:
        self.assertEqual(unpack_snowflake(1 << 22), SnowflakeParts(1, 0, 0))
        self.assertEqual(unpack_snowflake(1 << 12), SnowflakeParts(0, 1, 0))
        self.assertEqual(unpack_snowflake(1), SnowflakeParts(0, 0, 1))

    def test_known_vector(self) -> None:
        value = (1000 << 22) | (5 << 12) | 7
        self.assertEqual(unpack_snowflake(value), SnowflakeParts(1000, 5, 7))

    def test_returns_named_tuple_fields(self) -> None:
        parts = unpack_snowflake(pack_snowflake(9, 8, 7))
        self.assertEqual(parts.timestamp_delta, 9)
        self.assertEqual(parts.worker_id, 8)
        self.assertEqual(parts.sequence, 7)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            unpack_snowflake(-1)

    def test_rejects_sign_bit_set(self) -> None:
        with self.assertRaises(ValueError):
            unpack_snowflake(1 << 63)

    def test_rejects_beyond_uint64(self) -> None:
        with self.assertRaises(ValueError):
            unpack_snowflake(1 << 64)

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            unpack_snowflake(True)

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            unpack_snowflake(1.0)  # type: ignore[arg-type]

    def test_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            unpack_snowflake("1")  # type: ignore[arg-type]


class TestRoundTrip(unittest.TestCase):
    def test_boundary_combinations_round_trip(self) -> None:
        timestamps = [0, 1, MAX_TIMESTAMP_DELTA]
        workers = [0, 1, MAX_WORKER_ID]
        sequences = [0, 1, MAX_SEQUENCE]
        for ts in timestamps:
            for worker in workers:
                for seq in sequences:
                    with self.subTest(ts=ts, worker=worker, seq=seq):
                        packed = pack_snowflake(ts, worker, seq)
                        self.assertEqual(
                            unpack_snowflake(packed),
                            SnowflakeParts(ts, worker, seq),
                        )

    def test_pseudo_random_round_trip_is_deterministic(self) -> None:
        # Simple linear congruential sequence: deterministic, no randomness.
        state = 12345
        for _ in range(500):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            ts = state % (MAX_TIMESTAMP_DELTA + 1)
            worker = (state >> 7) % (MAX_WORKER_ID + 1)
            seq = (state >> 3) % (MAX_SEQUENCE + 1)
            packed = pack_snowflake(ts, worker, seq)
            self.assertLess(packed, 1 << 63)
            self.assertEqual(unpack_snowflake(packed), SnowflakeParts(ts, worker, seq))

    def test_ordering_follows_timestamp_then_worker_then_sequence(self) -> None:
        self.assertLess(pack_snowflake(1, 0, 0), pack_snowflake(2, 0, 0))
        self.assertLess(pack_snowflake(1, 1023, 4095), pack_snowflake(2, 0, 0))
        self.assertLess(pack_snowflake(1, 0, 4095), pack_snowflake(1, 1, 0))


if __name__ == "__main__":
    unittest.main()
