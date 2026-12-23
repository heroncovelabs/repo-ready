import unittest

from repo_ready.snowflake_id_codec_n23p1 import (
    MAX_SEQUENCE,
    MAX_SNOWFLAKE_ID,
    MAX_TIMESTAMP_DELTA,
    MAX_WORKER_ID,
    SnowflakeParts,
    pack_snowflake,
    unpack_snowflake,
)


class TestLayoutConstants(unittest.TestCase):
    def test_field_maxima(self) -> None:
        self.assertEqual(MAX_TIMESTAMP_DELTA, 2**41 - 1)
        self.assertEqual(MAX_WORKER_ID, 1023)
        self.assertEqual(MAX_SEQUENCE, 4095)

    def test_max_id_fits_signed_64_bits(self) -> None:
        self.assertEqual(MAX_SNOWFLAKE_ID, 2**63 - 1)


class TestPackSnowflake(unittest.TestCase):
    def test_all_zero(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, 0), 0)

    def test_known_value(self) -> None:
        expected = (1 << 22) | (2 << 12) | 3
        self.assertEqual(pack_snowflake(1, 2, 3), expected)

    def test_each_field_occupies_its_own_bits(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, 1), 1)
        self.assertEqual(pack_snowflake(0, 1, 0), 1 << 12)
        self.assertEqual(pack_snowflake(1, 0, 0), 1 << 22)

    def test_all_fields_at_maximum(self) -> None:
        packed = pack_snowflake(MAX_TIMESTAMP_DELTA, MAX_WORKER_ID, MAX_SEQUENCE)
        self.assertEqual(packed, MAX_SNOWFLAKE_ID)
        self.assertLess(packed, 2**63)

    def test_fields_do_not_overlap(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, MAX_SEQUENCE), 0xFFF)
        self.assertEqual(pack_snowflake(0, MAX_WORKER_ID, 0), 0x3FF << 12)
        self.assertEqual(pack_snowflake(MAX_TIMESTAMP_DELTA, 0, 0), MAX_TIMESTAMP_DELTA << 22)

    def test_deterministic(self) -> None:
        args = (1_700_000_000_000 - 1_288_834_974_657, 17, 42)
        self.assertEqual(pack_snowflake(*args), pack_snowflake(*args))

    def test_rejects_values_above_bit_width(self) -> None:
        cases = [
            (MAX_TIMESTAMP_DELTA + 1, 0, 0, "timestamp_delta"),
            (0, MAX_WORKER_ID + 1, 0, "worker_id"),
            (0, 0, MAX_SEQUENCE + 1, "sequence"),
        ]
        for ts, worker, seq, name in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    pack_snowflake(ts, worker, seq)

    def test_rejects_negative_values(self) -> None:
        cases = [
            (-1, 0, 0, "timestamp_delta"),
            (0, -1, 0, "worker_id"),
            (0, 0, -1, "sequence"),
        ]
        for ts, worker, seq, name in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    pack_snowflake(ts, worker, seq)

    def test_rejects_non_int_types(self) -> None:
        bad_values = [1.0, "1", None, True, False]
        for bad in bad_values:
            for position, name in enumerate(("timestamp_delta", "worker_id", "sequence")):
                args: list[object] = [0, 0, 0]
                args[position] = bad
                with self.subTest(value=bad, field=name):
                    with self.assertRaisesRegex(TypeError, name):
                        pack_snowflake(*args)  # type: ignore[arg-type]


class TestUnpackSnowflake(unittest.TestCase):
    def test_zero(self) -> None:
        self.assertEqual(unpack_snowflake(0), SnowflakeParts(0, 0, 0))

    def test_known_value(self) -> None:
        packed = (1 << 22) | (2 << 12) | 3
        self.assertEqual(
            unpack_snowflake(packed),
            SnowflakeParts(timestamp_delta=1, worker_id=2, sequence=3),
        )

    def test_maximum_id(self) -> None:
        self.assertEqual(
            unpack_snowflake(MAX_SNOWFLAKE_ID),
            SnowflakeParts(MAX_TIMESTAMP_DELTA, MAX_WORKER_ID, MAX_SEQUENCE),
        )

    def test_rejects_negative(self) -> None:
        with self.assertRaisesRegex(ValueError, "snowflake_id"):
            unpack_snowflake(-1)

    def test_rejects_sign_bit_and_wider_values(self) -> None:
        for bad in (2**63, 2**64 - 1, 2**64):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "snowflake_id"):
                    unpack_snowflake(bad)

    def test_rejects_non_int_types(self) -> None:
        for bad in (1.0, "1", None, True, b"\x01"):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(TypeError, "snowflake_id"):
                    unpack_snowflake(bad)  # type: ignore[arg-type]

    def test_result_is_immutable(self) -> None:
        parts = unpack_snowflake(1)
        with self.assertRaises(AttributeError):
            parts.sequence = 2  # type: ignore[misc]


class TestRoundTrip(unittest.TestCase):
    def test_round_trip_boundaries(self) -> None:
        timestamps = (0, 1, MAX_TIMESTAMP_DELTA - 1, MAX_TIMESTAMP_DELTA)
        workers = (0, 1, 512, MAX_WORKER_ID)
        sequences = (0, 1, 2048, MAX_SEQUENCE)
        for ts in timestamps:
            for worker in workers:
                for seq in sequences:
                    with self.subTest(ts=ts, worker=worker, seq=seq):
                        packed = pack_snowflake(ts, worker, seq)
                        self.assertEqual(
                            unpack_snowflake(packed), SnowflakeParts(ts, worker, seq)
                        )

    def test_unpack_then_pack_is_identity(self) -> None:
        for snowflake_id in (0, 1, 4095, 4096, 1 << 22, 0x123456789ABCDEF, MAX_SNOWFLAKE_ID):
            with self.subTest(snowflake_id=snowflake_id):
                parts = unpack_snowflake(snowflake_id)
                self.assertEqual(
                    pack_snowflake(parts.timestamp_delta, parts.worker_id, parts.sequence),
                    snowflake_id,
                )

    def test_ordering_follows_timestamp_then_worker_then_sequence(self) -> None:
        ids = [
            pack_snowflake(5, 0, MAX_SEQUENCE),
            pack_snowflake(5, 1, 0),
            pack_snowflake(5, 1, 1),
            pack_snowflake(6, 0, 0),
        ]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), len(ids))


if __name__ == "__main__":
    unittest.main()
