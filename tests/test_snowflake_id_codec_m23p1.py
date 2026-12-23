import unittest

from repo_ready.snowflake_id_codec_m23p1 import (
    MAX_SEQUENCE,
    MAX_SNOWFLAKE_ID,
    MAX_TIMESTAMP_DELTA,
    MAX_WORKER_ID,
    SEQUENCE_BITS,
    TIMESTAMP_BITS,
    WORKER_ID_BITS,
    SnowflakeParts,
    pack_snowflake_id,
    unpack_snowflake_id,
)

FIELD_MAXIMA = (
    ("timestamp_delta", MAX_TIMESTAMP_DELTA),
    ("worker_id", MAX_WORKER_ID),
    ("sequence", MAX_SEQUENCE),
)


class TestLayout(unittest.TestCase):
    def test_bit_widths_and_maxima(self) -> None:
        self.assertEqual((TIMESTAMP_BITS, WORKER_ID_BITS, SEQUENCE_BITS), (41, 10, 12))
        self.assertEqual(MAX_TIMESTAMP_DELTA, 2199023255551)
        self.assertEqual(MAX_WORKER_ID, 1023)
        self.assertEqual(MAX_SEQUENCE, 4095)
        self.assertEqual(MAX_SNOWFLAKE_ID, 9223372036854775807)


class TestPackUnpack(unittest.TestCase):
    def _assert_pair(self, parts: tuple[int, int, int], snowflake_id: int) -> None:
        self.assertEqual(pack_snowflake_id(*parts), snowflake_id)
        self.assertEqual(unpack_snowflake_id(snowflake_id), SnowflakeParts(*parts))

    def test_zero(self) -> None:
        self._assert_pair((0, 0, 0), 0)

    def test_each_field_lowest_bit(self) -> None:
        self._assert_pair((0, 0, 1), 1)
        self._assert_pair((0, 1, 0), 4096)
        self._assert_pair((1, 0, 0), 4194304)

    def test_mixed_value(self) -> None:
        # 5 * 4194304 + 3 * 4096 + 7
        self._assert_pair((5, 3, 7), 20983815)

    def test_each_field_at_maximum_does_not_bleed(self) -> None:
        self._assert_pair((0, 0, MAX_SEQUENCE), 4095)
        self._assert_pair((0, MAX_WORKER_ID, 0), 4190208)
        self._assert_pair((MAX_TIMESTAMP_DELTA, 0, 0), 9223372036850581504)

    def test_all_fields_at_maximum(self) -> None:
        self._assert_pair(
            (MAX_TIMESTAMP_DELTA, MAX_WORKER_ID, MAX_SEQUENCE), MAX_SNOWFLAKE_ID
        )

    def test_unpack_exposes_named_fields(self) -> None:
        parts = unpack_snowflake_id(20983815)
        self.assertEqual(parts.timestamp_delta, 5)
        self.assertEqual(parts.worker_id, 3)
        self.assertEqual(parts.sequence, 7)

    def test_ids_order_by_timestamp_then_worker_then_sequence(self) -> None:
        ids = [
            pack_snowflake_id(0, 0, MAX_SEQUENCE),
            pack_snowflake_id(0, 1, 0),
            pack_snowflake_id(0, MAX_WORKER_ID, MAX_SEQUENCE),
            pack_snowflake_id(1, 0, 0),
        ]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), len(ids))


class TestErrors(unittest.TestCase):
    def _pack_with(self, field: str, value: object) -> int:
        kwargs = {"timestamp_delta": 0, "worker_id": 0, "sequence": 0}
        kwargs[field] = value
        return pack_snowflake_id(**kwargs)

    def test_pack_rejects_out_of_range(self) -> None:
        for field, maximum in FIELD_MAXIMA:
            for value in (-1, maximum + 1):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        self._pack_with(field, value)

    def test_pack_rejects_non_int(self) -> None:
        for field, _ in FIELD_MAXIMA:
            for value in (True, False, 1.0, "1", None):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(TypeError, field):
                        self._pack_with(field, value)

    def test_unpack_rejects_out_of_range(self) -> None:
        for value in (-1, MAX_SNOWFLAKE_ID + 1, 1 << 64):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "snowflake_id"):
                    unpack_snowflake_id(value)

    def test_unpack_rejects_non_int(self) -> None:
        for value in (True, False, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "snowflake_id"):
                    unpack_snowflake_id(value)


if __name__ == "__main__":
    unittest.main()
