import unittest
import uuid
from datetime import datetime, timezone

from repo_ready.uuid_version_inspector import (
    VARIANTS,
    InvalidUuidError,
    UuidInfo,
    inspect_uuid,
    uuid7_datetime,
    uuid7_timestamp_ms,
)

# Test vectors from RFC 9562 Appendix A.
RFC_V1 = "c232ab00-9414-11ec-b3c8-9f6bdeced846"
RFC_V3 = "5df41881-3aed-3515-88a7-2f4a814cf09e"
RFC_V4 = "919108f7-52d1-4320-9bac-f847db4148a8"
RFC_V5 = "2ed6657d-e927-568b-95e1-2665a8aea6a2"
RFC_V6 = "1ec9414c-232a-6b00-b3c8-9f6bdeced846"
RFC_V7 = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
RFC_V8 = "2489e9ad-2ee2-8e00-8ec9-32d5f69181c0"
RFC_V7_MS = 1645557742000  # 2022-02-22T19:22:22Z

NIL = "00000000-0000-0000-0000-000000000000"
MAX = "ffffffff-ffff-ffff-ffff-ffffffffffff"


class TestInspectHappyPaths(unittest.TestCase):
    def test_rfc_vectors_report_version_and_variant(self) -> None:
        cases = {RFC_V1: 1, RFC_V3: 3, RFC_V4: 4, RFC_V5: 5, RFC_V6: 6, RFC_V7: 7, RFC_V8: 8}
        for text, version in cases.items():
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.version, version)
                self.assertEqual(info.variant, "rfc9562")

    def test_v7_reports_timestamp(self) -> None:
        self.assertEqual(
            inspect_uuid(RFC_V7),
            UuidInfo(uuid=RFC_V7, variant="rfc9562", version=7, timestamp_ms=RFC_V7_MS),
        )

    def test_non_v7_has_no_timestamp(self) -> None:
        for text in (RFC_V1, RFC_V4, RFC_V6, RFC_V8):
            with self.subTest(text=text):
                self.assertIsNone(inspect_uuid(text).timestamp_ms)

    def test_uppercase_and_mixed_case_are_lowercased(self) -> None:
        self.assertEqual(inspect_uuid(RFC_V7.upper()), inspect_uuid(RFC_V7))
        self.assertEqual(inspect_uuid("017F22e2-79B0-7cC3-98c4-DC0C0C07398f").uuid, RFC_V7)

    def test_agrees_with_stdlib_uuid(self) -> None:
        for text in (RFC_V1, RFC_V3, RFC_V4, RFC_V5, str(uuid.UUID(int=0x1234, version=4))):
            with self.subTest(text=text):
                self.assertEqual(inspect_uuid(text).version, uuid.UUID(text).version)

    def test_to_dict_is_stable(self) -> None:
        self.assertEqual(
            list(inspect_uuid(RFC_V7).to_dict().items()),
            [("uuid", RFC_V7), ("variant", "rfc9562"), ("version", 7), ("timestamp_ms", RFC_V7_MS)],
        )

    def test_deterministic(self) -> None:
        self.assertEqual(inspect_uuid(RFC_V4), inspect_uuid(RFC_V4))


class TestVariants(unittest.TestCase):
    def test_variant_names(self) -> None:
        self.assertEqual(VARIANTS, ("ncs", "rfc9562", "microsoft", "future"))

    def test_variant_boundaries(self) -> None:
        cases = {
            "0": "ncs",
            "7": "ncs",
            "8": "rfc9562",
            "b": "rfc9562",
            "c": "microsoft",
            "d": "microsoft",
            "e": "future",
            "f": "future",
        }
        for nibble, variant in cases.items():
            with self.subTest(nibble=nibble):
                info = inspect_uuid(f"017f22e2-79b0-7cc3-{nibble}8c4-dc0c0c07398f")
                self.assertEqual(info.variant, variant)

    def test_non_rfc_variant_has_no_version_or_timestamp(self) -> None:
        for nibble in "0cf":
            with self.subTest(nibble=nibble):
                info = inspect_uuid(f"017f22e2-79b0-7cc3-{nibble}8c4-dc0c0c07398f")
                self.assertIsNone(info.version)
                self.assertIsNone(info.timestamp_ms)

    def test_nil_and_max(self) -> None:
        self.assertEqual(inspect_uuid(NIL), UuidInfo(uuid=NIL, variant="ncs", version=None, timestamp_ms=None))
        self.assertEqual(inspect_uuid(MAX), UuidInfo(uuid=MAX, variant="future", version=None, timestamp_ms=None))

    def test_unassigned_versions_are_reported(self) -> None:
        self.assertEqual(inspect_uuid("00000000-0000-0000-8000-000000000000").version, 0)
        self.assertEqual(inspect_uuid("00000000-0000-f000-8000-000000000000").version, 15)


class TestUuid7Timestamp(unittest.TestCase):
    def test_timestamp_ms(self) -> None:
        self.assertEqual(uuid7_timestamp_ms(RFC_V7), RFC_V7_MS)

    def test_datetime(self) -> None:
        self.assertEqual(uuid7_datetime(RFC_V7), datetime(2022, 2, 22, 19, 22, 22, tzinfo=timezone.utc))

    def test_millisecond_precision(self) -> None:
        text = "00000000-03e9-7000-8000-000000000000"
        self.assertEqual(uuid7_timestamp_ms(text), 1001)
        self.assertEqual(uuid7_datetime(text), datetime(1970, 1, 1, 0, 0, 1, 1000, tzinfo=timezone.utc))

    def test_epoch_and_max_timestamp(self) -> None:
        self.assertEqual(uuid7_timestamp_ms("00000000-0000-7000-8000-000000000000"), 0)
        self.assertEqual(
            uuid7_datetime("00000000-0000-7000-8000-000000000000"), datetime(1970, 1, 1, tzinfo=timezone.utc)
        )
        self.assertEqual(uuid7_timestamp_ms("ffffffff-ffff-7fff-bfff-ffffffffffff"), 2**48 - 1)

    def test_datetime_out_of_range(self) -> None:
        with self.assertRaisesRegex(InvalidUuidError, "beyond datetime range"):
            uuid7_datetime("ffffffff-ffff-7fff-bfff-ffffffffffff")

    def test_rejects_non_v7(self) -> None:
        for text in (RFC_V1, RFC_V4, RFC_V6, RFC_V8, NIL, MAX):
            with self.subTest(text=text):
                with self.assertRaisesRegex(InvalidUuidError, "not an RFC 9562 version 7"):
                    uuid7_timestamp_ms(text)
                with self.assertRaises(InvalidUuidError):
                    uuid7_datetime(text)

    def test_rejects_v7_nibble_with_non_rfc_variant(self) -> None:
        with self.assertRaisesRegex(InvalidUuidError, "variant=microsoft, version=None"):
            uuid7_timestamp_ms("017f22e2-79b0-7cc3-c8c4-dc0c0c07398f")


class TestInvalidInput(unittest.TestCase):
    def test_malformed_strings(self) -> None:
        cases = [
            "",
            RFC_V7.replace("-", ""),
            "{" + RFC_V7 + "}",
            "urn:uuid:" + RFC_V7,
            " " + RFC_V7,
            RFC_V7 + "\n",
            RFC_V7[:-1],
            RFC_V7 + "0",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398g",
            "017f22e279b0-7cc3-98c4-dc0c-0c07398f",
            "017f22e2_79b0_7cc3_98c4_dc0c0c07398f",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398０",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(InvalidUuidError, "not a canonical"):
                    inspect_uuid(text)
                with self.assertRaises(InvalidUuidError):
                    uuid7_timestamp_ms(text)

    def test_invalid_uuid_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            inspect_uuid("not-a-uuid")

    def test_non_string_input(self) -> None:
        for value in (None, 123, b"017f22e2-79b0-7cc3-98c4-dc0c0c07398f", uuid.UUID(RFC_V7)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "must be a str"):
                    inspect_uuid(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
