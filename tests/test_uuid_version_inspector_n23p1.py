import dataclasses
import unittest
import uuid

from repo_ready.uuid_version_inspector_n23p1 import (
    VARIANT_FUTURE,
    VARIANT_MICROSOFT,
    VARIANT_NCS,
    VARIANT_RFC9562,
    UuidInfo,
    inspect_uuid,
    uuid7_timestamp_ms,
)

# Example values from RFC 9562 Appendix A.
RFC_V1 = "c232ab00-9414-11ec-b3c8-9f6bdeced846"
RFC_V3 = "5df41881-3aed-3515-88a7-2f4a814cf09e"
RFC_V4 = "919108f7-52d1-4320-9bac-f847db4148a8"
RFC_V5 = "2ed6657d-e927-568b-95e1-2665a8aea6a2"
RFC_V6 = "1ec9414c-232a-6b00-b3c8-9f6bdeced846"
RFC_V7 = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
RFC_V7_MS = 1645557742000  # 2022-02-22T19:22:22.000Z
RFC_V8 = "2489e9ad-2ee2-8e00-8ec9-32d5f69181c0"

NIL = "00000000-0000-0000-0000-000000000000"
MAX = "ffffffff-ffff-ffff-ffff-ffffffffffff"
IUNKNOWN = "00000000-0000-0000-c000-000000000046"


class TestVersions(unittest.TestCase):
    def test_rfc_example_versions(self) -> None:
        cases = {
            RFC_V1: 1,
            RFC_V3: 3,
            RFC_V4: 4,
            RFC_V5: 5,
            RFC_V6: 6,
            RFC_V7: 7,
            RFC_V8: 8,
        }
        for text, version in cases.items():
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.variant, VARIANT_RFC9562)
                self.assertEqual(info.version, version)

    def test_unassigned_version_numbers_are_reported(self) -> None:
        self.assertEqual(inspect_uuid("00000000-0000-0000-8000-000000000000").version, 0)
        self.assertEqual(inspect_uuid("00000000-0000-f000-8000-000000000000").version, 15)

    def test_only_v7_carries_timestamp(self) -> None:
        for text in (RFC_V1, RFC_V3, RFC_V4, RFC_V5, RFC_V6, RFC_V8):
            with self.subTest(text=text):
                self.assertIsNone(inspect_uuid(text).timestamp_ms)

    def test_matches_stdlib_uuid(self) -> None:
        for text in (RFC_V1, RFC_V3, RFC_V4, RFC_V5, RFC_V6, RFC_V7, RFC_V8):
            with self.subTest(text=text):
                self.assertEqual(inspect_uuid(text).version, uuid.UUID(text).version)


class TestVariants(unittest.TestCase):
    def test_variant_boundaries(self) -> None:
        cases = {
            "0": VARIANT_NCS,
            "7": VARIANT_NCS,
            "8": VARIANT_RFC9562,
            "b": VARIANT_RFC9562,
            "c": VARIANT_MICROSOFT,
            "d": VARIANT_MICROSOFT,
            "e": VARIANT_FUTURE,
            "f": VARIANT_FUTURE,
        }
        for nibble, variant in cases.items():
            text = f"12345678-1234-4234-{nibble}234-123456789abc"
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.variant, variant)
                if variant == VARIANT_RFC9562:
                    self.assertEqual(info.version, 4)
                else:
                    self.assertIsNone(info.version)
                self.assertIsNone(info.timestamp_ms)

    def test_microsoft_guid(self) -> None:
        info = inspect_uuid(IUNKNOWN)
        self.assertEqual(info.variant, VARIANT_MICROSOFT)
        self.assertIsNone(info.version)

    def test_nil_and_max(self) -> None:
        self.assertEqual(
            inspect_uuid(NIL), UuidInfo(NIL, VARIANT_NCS, None, None)
        )
        self.assertEqual(
            inspect_uuid(MAX), UuidInfo(MAX, VARIANT_FUTURE, None, None)
        )

    def test_v7_nibble_outside_rfc_variant_has_no_timestamp(self) -> None:
        info = inspect_uuid("017f22e2-79b0-7cc3-c8c4-dc0c0c07398f")
        self.assertEqual(info.variant, VARIANT_MICROSOFT)
        self.assertIsNone(info.version)
        self.assertIsNone(info.timestamp_ms)


class TestV7Timestamp(unittest.TestCase):
    def test_rfc_example(self) -> None:
        self.assertEqual(
            inspect_uuid(RFC_V7),
            UuidInfo(RFC_V7, VARIANT_RFC9562, 7, RFC_V7_MS),
        )
        self.assertEqual(uuid7_timestamp_ms(RFC_V7), RFC_V7_MS)

    def test_zero_and_maximum_timestamp(self) -> None:
        self.assertEqual(uuid7_timestamp_ms("00000000-0000-7000-8000-000000000000"), 0)
        self.assertEqual(
            uuid7_timestamp_ms("ffffffff-ffff-7fff-bfff-ffffffffffff"), 2**48 - 1
        )

    def test_random_bits_do_not_affect_timestamp(self) -> None:
        a = uuid7_timestamp_ms("017f22e2-79b0-7000-8000-000000000000")
        b = uuid7_timestamp_ms("017f22e2-79b0-7fff-bfff-ffffffffffff")
        self.assertEqual(a, RFC_V7_MS)
        self.assertEqual(b, RFC_V7_MS)

    def test_rejects_non_v7(self) -> None:
        for text in (RFC_V4, RFC_V6, NIL, MAX, IUNKNOWN):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "version 7"):
                    uuid7_timestamp_ms(text)

    def test_rejects_invalid_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical"):
            uuid7_timestamp_ms("not-a-uuid")
        with self.assertRaises(TypeError):
            uuid7_timestamp_ms(None)  # type: ignore[arg-type]


class TestParsing(unittest.TestCase):
    def test_uppercase_and_mixed_case_are_normalised(self) -> None:
        for text in (RFC_V7.upper(), "017F22e2-79B0-7cC3-98c4-DC0C0C07398f"):
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.canonical, RFC_V7)
                self.assertEqual(info.timestamp_ms, RFC_V7_MS)

    def test_deterministic(self) -> None:
        self.assertEqual(inspect_uuid(RFC_V7), inspect_uuid(RFC_V7))

    def test_result_is_frozen(self) -> None:
        info = inspect_uuid(RFC_V4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            info.version = 7  # type: ignore[misc]

    def test_rejects_non_canonical_strings(self) -> None:
        bad = [
            "",
            "not-a-uuid",
            RFC_V4.replace("-", ""),
            "{" + RFC_V4 + "}",
            "urn:uuid:" + RFC_V4,
            " " + RFC_V4,
            RFC_V4 + " ",
            RFC_V4 + "\n",
            RFC_V4[:-1],
            RFC_V4 + "0",
            RFC_V4[:-1] + "g",
            "919108f752d1-4320-9bac-f847-db4148a8",
            "919108f7_52d1_4320_9bac_f847db4148a8",
            "919108f7-52d1-4320-9bac-f847db4148a٣",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "canonical"):
                    inspect_uuid(text)

    def test_rejects_non_string_input(self) -> None:
        for value in (None, 123, b"919108f7-52d1-4320-9bac-f847db4148a8", uuid.UUID(RFC_V4)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "must be a str"):
                    inspect_uuid(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
