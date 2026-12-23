import unittest

from repo_ready.uuid_version_inspector_a23p2_d23m2_096 import (
    inspect_uuid,
    v7_datetime,
    v7_timestamp_ms,
)

V7 = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"


class TestInspector(unittest.TestCase):
    def test_v7(self) -> None:
        i = inspect_uuid(V7)
        self.assertEqual((i.version, i.variant), (7, "rfc"))
        self.assertEqual(i.timestamp_ms, 0x017F22E279B0)
        self.assertEqual(v7_timestamp_ms(V7), 1645557742000)

    def test_datetime(self) -> None:
        self.assertEqual(v7_datetime(V7).isoformat(), "2022-02-22T19:22:22+00:00")

    def test_v4_no_timestamp(self) -> None:
        i = inspect_uuid("123E4567-E89B-42D3-A456-426614174000")
        self.assertEqual((i.version, i.timestamp_ms), (4, None))
        self.assertEqual(i.canonical, "123e4567-e89b-42d3-a456-426614174000")
        with self.assertRaises(ValueError):
            v7_timestamp_ms("123e4567-e89b-42d3-a456-426614174000")

    def test_nil_max(self) -> None:
        self.assertEqual(inspect_uuid("0" * 8 + "-0000-0000-0000-" + "0" * 12).variant, "nil")
        m = inspect_uuid("ffffffff-ffff-ffff-ffff-ffffffffffff")
        self.assertEqual((m.variant, m.version), ("max", None))

    def test_variants(self) -> None:
        self.assertEqual(inspect_uuid("123e4567-e89b-12d3-7456-426614174000").variant, "ncs")
        self.assertEqual(inspect_uuid("123e4567-e89b-12d3-c456-426614174000").variant, "microsoft")
        self.assertEqual(inspect_uuid("123e4567-e89b-12d3-e456-426614174000").variant, "future")

    def test_non_rfc_v7_nibble(self) -> None:
        i = inspect_uuid("017f22e2-79b0-7cc3-48c4-dc0c0c07398f")
        self.assertIsNone(i.version)
        self.assertIsNone(i.timestamp_ms)

    def test_invalid(self) -> None:
        for bad in ["", "abc", V7.replace("-", ""), " " + V7, V7 + "\n",
                    "{" + V7 + "}", V7[:-1] + "g", "urn:uuid:" + V7]:
            with self.assertRaises(ValueError, msg=bad):
                inspect_uuid(bad)
        with self.assertRaises(TypeError):
            inspect_uuid(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
