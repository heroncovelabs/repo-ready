import unittest
import uuid

from repo_ready.uuid_version_inspector_m23p1 import (
    VARIANT_FUTURE,
    VARIANT_MICROSOFT,
    VARIANT_NCS,
    VARIANT_RFC9562,
    UUIDInfo,
    UUIDInspectionError,
    inspect_uuid,
    v7_timestamp_ms,
)

# Example values from RFC 9562 Appendix A.
RFC_V1 = "C232AB00-9414-11EC-B3C8-9F6BDECED846"
RFC_V3 = "5df41881-3aed-3515-88a7-2f4a814cf09e"
RFC_V4 = "919108f7-52d1-4320-9bac-f847db4148a8"
RFC_V5 = "2ed6657d-e927-568b-95e1-2665a8aea6a2"
RFC_V6 = "1EC9414C-232A-6B00-B3C8-9F6BDECED846"
RFC_V7 = "017F22E2-79B0-7CC3-98C4-DC0C0C07398F"
RFC_V7_MS = 1645557742000  # 2022-02-22T19:22:22.000Z
NIL = "00000000-0000-0000-0000-000000000000"
MAX = "ffffffff-ffff-ffff-ffff-ffffffffffff"


class TestInspectVersions(unittest.TestCase):
    def test_rfc_examples_report_expected_versions(self) -> None:
        cases = {RFC_V1: 1, RFC_V3: 3, RFC_V4: 4, RFC_V5: 5, RFC_V6: 6, RFC_V7: 7}
        for text, version in cases.items():
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.version, version)
                self.assertEqual(info.variant, VARIANT_RFC9562)

    def test_v7_reports_timestamp(self) -> None:
        info = inspect_uuid(RFC_V7)
        self.assertEqual(info.timestamp_ms, RFC_V7_MS)
        self.assertEqual(v7_timestamp_ms(RFC_V7), RFC_V7_MS)

    def test_non_v7_has_no_timestamp(self) -> None:
        for text in (RFC_V1, RFC_V3, RFC_V4, RFC_V5, RFC_V6):
            with self.subTest(text=text):
                self.assertIsNone(inspect_uuid(text).timestamp_ms)

    def test_full_info_for_v4(self) -> None:
        self.assertEqual(
            inspect_uuid(RFC_V4),
            UUIDInfo(
                canonical=RFC_V4,
                value=uuid.UUID(RFC_V4).int,
                variant=VARIANT_RFC9562,
                version=4,
                timestamp_ms=None,
                is_nil=False,
                is_max=False,
            ),
        )

    def test_versions_8_and_reserved_values_are_reported(self) -> None:
        self.assertEqual(inspect_uuid("2489e9ad-2ee2-8e00-8ec9-32d5f69181c0").version, 8)
        self.assertEqual(inspect_uuid("00000000-0000-0000-8000-000000000000").version, 0)
        self.assertEqual(inspect_uuid("00000000-0000-f000-8000-000000000000").version, 15)

    def test_matches_stdlib_for_deterministic_uuids(self) -> None:
        namespace = uuid.NAMESPACE_DNS
        for value in (uuid.uuid3(namespace, "example.org"), uuid.uuid5(namespace, "example.org")):
            with self.subTest(value=value):
                info = inspect_uuid(str(value))
                self.assertEqual(info.version, value.version)
                self.assertEqual(info.value, value.int)


class TestTimestampEdges(unittest.TestCase):
    def test_zero_timestamp(self) -> None:
        self.assertEqual(v7_timestamp_ms("00000000-0000-7000-8000-000000000000"), 0)

    def test_maximum_48_bit_timestamp(self) -> None:
        self.assertEqual(
            v7_timestamp_ms("ffffffff-ffff-7fff-bfff-ffffffffffff"), (1 << 48) - 1
        )

    def test_random_bits_do_not_affect_timestamp(self) -> None:
        a = v7_timestamp_ms("017f22e2-79b0-7000-8000-000000000000")
        b = v7_timestamp_ms("017f22e2-79b0-7fff-bfff-ffffffffffff")
        self.assertEqual(a, b)
        self.assertEqual(a, RFC_V7_MS)

    def test_version_7_nibble_with_non_rfc_variant_has_no_timestamp(self) -> None:
        info = inspect_uuid("017f22e2-79b0-7cc3-c8c4-dc0c0c07398f")
        self.assertEqual(info.variant, VARIANT_MICROSOFT)
        self.assertIsNone(info.version)
        self.assertIsNone(info.timestamp_ms)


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
            with self.subTest(nibble=nibble):
                info = inspect_uuid(f"12345678-1234-4234-{nibble}234-123456789abc")
                self.assertEqual(info.variant, variant)

    def test_variant_matches_stdlib_labels(self) -> None:
        stdlib = {
            uuid.RESERVED_NCS: VARIANT_NCS,
            uuid.RFC_4122: VARIANT_RFC9562,
            uuid.RESERVED_MICROSOFT: VARIANT_MICROSOFT,
            uuid.RESERVED_FUTURE: VARIANT_FUTURE,
        }
        for nibble in "0123456789abcdef":
            text = f"12345678-1234-4234-{nibble}234-123456789abc"
            with self.subTest(text=text):
                self.assertEqual(inspect_uuid(text).variant, stdlib[uuid.UUID(text).variant])

    def test_non_rfc_variants_have_no_version(self) -> None:
        for nibble in "0ce":
            with self.subTest(nibble=nibble):
                self.assertIsNone(inspect_uuid(f"12345678-1234-4234-{nibble}234-123456789abc").version)

    def test_nil_uuid(self) -> None:
        info = inspect_uuid(NIL)
        self.assertTrue(info.is_nil)
        self.assertFalse(info.is_max)
        self.assertEqual(info.variant, VARIANT_NCS)
        self.assertIsNone(info.version)
        self.assertEqual(info.value, 0)

    def test_max_uuid(self) -> None:
        info = inspect_uuid(MAX.upper())
        self.assertTrue(info.is_max)
        self.assertFalse(info.is_nil)
        self.assertEqual(info.variant, VARIANT_FUTURE)
        self.assertIsNone(info.version)
        self.assertEqual(info.canonical, MAX)


class TestCanonicalForm(unittest.TestCase):
    def test_canonical_is_lowercase(self) -> None:
        self.assertEqual(inspect_uuid(RFC_V7).canonical, RFC_V7.lower())

    def test_mixed_case_is_accepted_and_equal(self) -> None:
        self.assertEqual(inspect_uuid("017f22E2-79b0-7Cc3-98c4-dC0c0c07398F"), inspect_uuid(RFC_V7))

    def test_deterministic(self) -> None:
        self.assertEqual(inspect_uuid(RFC_V7), inspect_uuid(RFC_V7))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 123, b"017f22e2-79b0-7cc3-98c4-dc0c0c07398f", uuid.UUID(RFC_V4)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    inspect_uuid(value)  # type: ignore[arg-type]

    def test_non_canonical_strings_are_rejected(self) -> None:
        bad = [
            "",
            "not-a-uuid",
            "017f22e279b07cc398c4dc0c0c07398f",
            "{017f22e2-79b0-7cc3-98c4-dc0c0c07398f}",
            "urn:uuid:017f22e2-79b0-7cc3-98c4-dc0c0c07398f",
            " 017f22e2-79b0-7cc3-98c4-dc0c0c07398f",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398f ",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398f\n",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398",
            "017f22e2-79b0-7cc3-98c4-dc0c0c07398f0",
            "017f22e2_79b0_7cc3_98c4_dc0c0c07398f",
            "017f22e-279b0-7cc3-98c4-dc0c0c07398f",
            "g17f22e2-79b0-7cc3-98c4-dc0c0c07398f",
            "０" + "17f22e2-79b0-7cc3-98c4-dc0c0c07398f",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(UUIDInspectionError):
                    inspect_uuid(text)

    def test_inspection_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            inspect_uuid("nope")

    def test_v7_timestamp_rejects_other_versions(self) -> None:
        for text in (RFC_V1, RFC_V4, RFC_V6, NIL, MAX):
            with self.subTest(text=text):
                with self.assertRaisesRegex(UUIDInspectionError, "not a version 7 UUID"):
                    v7_timestamp_ms(text)

    def test_v7_timestamp_rejects_invalid_strings(self) -> None:
        with self.assertRaises(UUIDInspectionError):
            v7_timestamp_ms("017f22e2-79b0-7cc3-98c4")
        with self.assertRaises(TypeError):
            v7_timestamp_ms(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
