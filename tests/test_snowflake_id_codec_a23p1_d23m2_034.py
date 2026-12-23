import unittest

from repo_ready.snowflake_id_codec_a23p1_d23m2_034 import (
    MAX_ID,
    MAX_SEQUENCE,
    MAX_TIMESTAMP,
    MAX_WORKER,
    SnowflakeError,
    pack_snowflake,
    unpack_snowflake,
)


class TestSnowflake(unittest.TestCase):
    def test_known_value(self) -> None:
        self.assertEqual(pack_snowflake(1, 2, 3), (1 << 22) | (2 << 12) | 3)

    def test_zero(self) -> None:
        self.assertEqual(pack_snowflake(0, 0, 0), 0)
        self.assertEqual(tuple(unpack_snowflake(0)), (0, 0, 0))

    def test_max(self) -> None:
        packed = pack_snowflake(MAX_TIMESTAMP, MAX_WORKER, MAX_SEQUENCE)
        self.assertEqual(packed, MAX_ID)
        self.assertEqual(MAX_ID.bit_length(), 63)
        self.assertEqual(
            tuple(unpack_snowflake(packed)), (MAX_TIMESTAMP, MAX_WORKER, MAX_SEQUENCE)
        )

    def test_roundtrip(self) -> None:
        for t, w, s in [(123456789, 17, 4095), (1, 1023, 0), (MAX_TIMESTAMP, 0, 1)]:
            parts = unpack_snowflake(pack_snowflake(t, w, s))
            self.assertEqual((parts.timestamp, parts.worker_id, parts.sequence), (t, w, s))

    def test_deterministic(self) -> None:
        self.assertEqual(pack_snowflake(5, 6, 7), pack_snowflake(5, 6, 7))

    def test_out_of_range_fields(self) -> None:
        for args in [
            (-1, 0, 0),
            (MAX_TIMESTAMP + 1, 0, 0),
            (0, -1, 0),
            (0, MAX_WORKER + 1, 0),
            (0, 0, -1),
            (0, 0, MAX_SEQUENCE + 1),
        ]:
            with self.assertRaises(SnowflakeError):
                pack_snowflake(*args)

    def test_bad_types(self) -> None:
        for bad in [1.0, "1", None, True]:
            with self.assertRaises(SnowflakeError):
                pack_snowflake(bad, 0, 0)  # type: ignore[arg-type]
            with self.assertRaises(SnowflakeError):
                pack_snowflake(0, bad, 0)  # type: ignore[arg-type]
            with self.assertRaises(SnowflakeError):
                pack_snowflake(0, 0, bad)  # type: ignore[arg-type]
            with self.assertRaises(SnowflakeError):
                unpack_snowflake(bad)  # type: ignore[arg-type]

    def test_unpack_out_of_range(self) -> None:
        for bad in [-1, MAX_ID + 1, 1 << 64]:
            with self.assertRaises(SnowflakeError):
                unpack_snowflake(bad)


if __name__ == "__main__":
    unittest.main()
