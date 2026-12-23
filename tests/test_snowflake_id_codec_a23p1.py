import dataclasses
import unittest

from repo_ready.snowflake_id_codec_a23p1 import (
    MAX_SEQUENCE,
    MAX_SNOWFLAKE_ID,
    MAX_TIMESTAMP_DELTA,
    MAX_WORKER_ID,
    SnowflakeParts,
    pack_snowflake_id,
    unpack_snowflake_id,
)


class TestSnowflakeIdCodec(unittest.TestCase):
    def test_limits(self) -> None:
        self.assertEqual(MAX_TIMESTAMP_DELTA, 2199023255551)
        self.assertEqual(MAX_WORKER_ID, 1023)
        self.assertEqual(MAX_SEQUENCE, 4095)
        self.assertEqual(MAX_SNOWFLAKE_ID, 9223372036854775807)

    def test_known_vectors(self) -> None:
        cases = [
            ((0, 0, 0), 0),
            ((0, 0, 1), 1),
            ((0, 1, 0), 4096),
            ((1, 0, 0), 4194304),
            ((1, 1, 1), 4198401),
            ((5, 3, 7), 20983815),
            ((0, 0, 4095), 4095),
            ((0, 1023, 0), 4190208),
            ((2199023255551, 0, 0), 9223372036850581504),
            ((2199023255551, 1023, 4095), 9223372036854775807),
        ]
        for fields, packed in cases:
            with self.subTest(fields=fields):
                self.assertEqual(pack_snowflake_id(*fields), packed)
                self.assertEqual(unpack_snowflake_id(packed), SnowflakeParts(*fields))

    def test_round_trip_at_boundaries(self) -> None:
        for timestamp_delta in (0, 1, MAX_TIMESTAMP_DELTA - 1, MAX_TIMESTAMP_DELTA):
            for worker_id in (0, 1, MAX_WORKER_ID - 1, MAX_WORKER_ID):
                for sequence in (0, 1, MAX_SEQUENCE - 1, MAX_SEQUENCE):
                    fields = (timestamp_delta, worker_id, sequence)
                    with self.subTest(fields=fields):
                        packed = pack_snowflake_id(*fields)
                        self.assertEqual(
                            unpack_snowflake_id(packed), SnowflakeParts(*fields)
                        )

    def test_ids_order_by_timestamp_then_worker_then_sequence(self) -> None:
        ids = [
            pack_snowflake_id(0, 0, MAX_SEQUENCE),
            pack_snowflake_id(0, 1, 0),
            pack_snowflake_id(0, MAX_WORKER_ID, MAX_SEQUENCE),
            pack_snowflake_id(1, 0, 0),
        ]
        self.assertEqual(ids, sorted(ids))

    def test_pack_out_of_range_raises_value_error(self) -> None:
        cases = [
            ("timestamp_delta", (-1, 0, 0)),
            ("timestamp_delta", (MAX_TIMESTAMP_DELTA + 1, 0, 0)),
            ("worker_id", (0, -1, 0)),
            ("worker_id", (0, MAX_WORKER_ID + 1, 0)),
            ("sequence", (0, 0, -1)),
            ("sequence", (0, 0, MAX_SEQUENCE + 1)),
        ]
        for name, fields in cases:
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(ValueError, name):
                    pack_snowflake_id(*fields)

    def test_pack_non_int_raises_type_error(self) -> None:
        for bad in (1.0, "1", None, True):
            for index, name in enumerate(("timestamp_delta", "worker_id", "sequence")):
                fields: list = [0, 0, 0]
                fields[index] = bad
                with self.subTest(name=name, bad=bad):
                    with self.assertRaisesRegex(TypeError, name):
                        pack_snowflake_id(*fields)

    def test_unpack_out_of_range_raises_value_error(self) -> None:
        for bad in (-1, MAX_SNOWFLAKE_ID + 1, (1 << 64) - 1, 1 << 64):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "snowflake_id"):
                    unpack_snowflake_id(bad)

    def test_unpack_non_int_raises_type_error(self) -> None:
        for bad in (1.0, "1", b"1", None, False):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "snowflake_id"):
                    unpack_snowflake_id(bad)  # type: ignore[arg-type]

    def test_parts_are_immutable(self) -> None:
        parts = unpack_snowflake_id(0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parts.sequence = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
