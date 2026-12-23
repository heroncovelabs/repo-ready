import unittest

from repo_ready.uuid_version_inspector_a23p2 import (
    inspect_uuid,
    uuid_v7_timestamp_ms,
    uuid_variant,
    uuid_version,
)

V7 = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
V4 = "550e8400-e29b-41d4-a716-446655440000"


class TestUuidInspector(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(uuid_version(V7), 7)
        self.assertEqual(uuid_version(V4), 4)
        self.assertEqual(uuid_version("00000000-0000-0000-0000-000000000000"), 0)

    def test_variants(self) -> None:
        self.assertEqual(uuid_variant("00000000-0000-1000-0000-000000000000"), "ncs")
        self.assertEqual(uuid_variant(V4), "rfc4122")
        self.assertEqual(uuid_variant("00000000-0000-1000-c000-000000000000"), "microsoft")
        self.assertEqual(uuid_variant("00000000-0000-1000-e000-000000000000"), "future")

    def test_v7_timestamp(self) -> None:
        self.assertEqual(uuid_v7_timestamp_ms(V7), 0x017F22E279B0)
        info = inspect_uuid(V7.upper())
        self.assertEqual(info.uuid, V7)
        self.assertEqual(info.timestamp_ms, 1645557742000)
        self.assertEqual(info.timestamp_iso, "2022-02-22T19:22:22.000Z")

    def test_epoch(self) -> None:
        info = inspect_uuid("00000000-0000-7000-8000-000000000000")
        self.assertEqual(info.timestamp_ms, 0)
        self.assertEqual(info.timestamp_iso, "1970-01-01T00:00:00.000Z")

    def test_non_v7_has_no_timestamp(self) -> None:
        info = inspect_uuid(V4)
        self.assertIsNone(info.timestamp_ms)
        self.assertIsNone(info.timestamp_iso)
        self.assertEqual((info.version, info.variant), (4, "rfc4122"))

    def test_v7_wrong_variant_no_timestamp(self) -> None:
        bad = "017f22e2-79b0-7cc3-c8c4-dc0c0c07398f"
        self.assertIsNone(inspect_uuid(bad).timestamp_ms)
        with self.assertRaises(ValueError):
            uuid_v7_timestamp_ms(bad)

    def test_timestamp_on_non_v7_raises(self) -> None:
        with self.assertRaises(ValueError):
            uuid_v7_timestamp_ms(V4)

    def test_invalid_inputs(self) -> None:
        for bad in [
            "",
            " " + V4,
            V4 + "\n",
            V4.replace("-", ""),
            "{" + V4 + "}",
            "urn:uuid:" + V4,
            V4[:-1],
            V4 + "0",
            V4.replace("5", "g", 1),
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    inspect_uuid(bad)
                with self.assertRaises(ValueError):
                    uuid_version(bad)
                with self.assertRaises(ValueError):
                    uuid_variant(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            inspect_uuid(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
