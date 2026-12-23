import unittest

from repo_ready.uuid_version_inspector_a23p1 import InvalidUUIDError, inspect_uuid

V7_RFC_EXAMPLE = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
V4_EXAMPLE = "f47ac10b-58cc-4372-a567-0e02b2c3d479"
NIL = "00000000-0000-0000-0000-000000000000"
MAX = "ffffffff-ffff-ffff-ffff-ffffffffffff"


class TestVersionAndVariant(unittest.TestCase):
    def test_v7_rfc_example_has_embedded_timestamp(self) -> None:
        self.assertEqual(
            inspect_uuid(V7_RFC_EXAMPLE),
            {
                "uuid": V7_RFC_EXAMPLE,
                "version": 7,
                "variant": "rfc9562",
                "timestamp_ms": 1645557742000,
            },
        )

    def test_v4_has_no_timestamp(self) -> None:
        result = inspect_uuid(V4_EXAMPLE)
        self.assertEqual(result["version"], 4)
        self.assertEqual(result["variant"], "rfc9562")
        self.assertIsNone(result["timestamp_ms"])

    def test_nil_uuid(self) -> None:
        self.assertEqual(
            inspect_uuid(NIL),
            {"uuid": NIL, "version": 0, "variant": "ncs", "timestamp_ms": None},
        )

    def test_max_uuid(self) -> None:
        self.assertEqual(
            inspect_uuid(MAX),
            {"uuid": MAX, "version": 15, "variant": "reserved", "timestamp_ms": None},
        )

    def test_ncs_variant(self) -> None:
        result = inspect_uuid("00000000-0000-1000-0000-000000000000")
        self.assertEqual(result["variant"], "ncs")
        self.assertEqual(result["version"], 1)

    def test_microsoft_variant(self) -> None:
        result = inspect_uuid("00000000-0000-1000-c000-000000000046")
        self.assertEqual(result["variant"], "microsoft")
        self.assertEqual(result["version"], 1)

    def test_reserved_variant(self) -> None:
        result = inspect_uuid("00000000-0000-4000-e000-000000000000")
        self.assertEqual(result["variant"], "reserved")
        self.assertEqual(result["version"], 4)

    def test_variant_boundaries(self) -> None:
        cases = {
            "80": "rfc9562",
            "bf": "rfc9562",
            "c0": "microsoft",
            "df": "microsoft",
            "e0": "reserved",
            "ff": "reserved",
            "7f": "ncs",
        }
        for octet, expected in cases.items():
            with self.subTest(octet=octet):
                uuid = f"00000000-0000-4000-{octet}00-000000000000"
                self.assertEqual(inspect_uuid(uuid)["variant"], expected)


class TestV7Timestamps(unittest.TestCase):
    def test_zero_timestamp(self) -> None:
        result = inspect_uuid("00000000-0000-7000-8000-000000000000")
        self.assertEqual(result["version"], 7)
        self.assertEqual(result["variant"], "rfc9562")
        self.assertEqual(result["timestamp_ms"], 0)

    def test_maximum_48_bit_timestamp(self) -> None:
        result = inspect_uuid("ffffffff-ffff-7fff-bfff-ffffffffffff")
        self.assertEqual(result["timestamp_ms"], 2**48 - 1)

    def test_timestamp_is_independent_of_random_bits(self) -> None:
        a = inspect_uuid("017f22e2-79b0-7000-8000-000000000000")
        b = inspect_uuid("017f22e2-79b0-7fff-bfff-ffffffffffff")
        self.assertEqual(a["timestamp_ms"], b["timestamp_ms"])
        self.assertEqual(a["timestamp_ms"], 1645557742000)

    def test_v7_with_microsoft_variant_has_no_timestamp(self) -> None:
        result = inspect_uuid("017f22e2-79b0-7cc3-c8c4-dc0c0c07398f")
        self.assertEqual(result["version"], 7)
        self.assertEqual(result["variant"], "microsoft")
        self.assertIsNone(result["timestamp_ms"])

    def test_v7_with_reserved_variant_has_no_timestamp(self) -> None:
        result = inspect_uuid("017f22e2-79b0-7cc3-f8c4-dc0c0c07398f")
        self.assertEqual(result["variant"], "reserved")
        self.assertIsNone(result["timestamp_ms"])

    def test_non_v7_with_timestamp_looking_prefix_has_no_timestamp(self) -> None:
        result = inspect_uuid("017f22e2-79b0-6cc3-98c4-dc0c0c07398f")
        self.assertEqual(result["version"], 6)
        self.assertIsNone(result["timestamp_ms"])


class TestNormalisation(unittest.TestCase):
    def test_uppercase_is_accepted_and_lowercased(self) -> None:
        result = inspect_uuid("017F22E2-79B0-7CC3-98C4-DC0C0C07398F")
        self.assertEqual(result["uuid"], V7_RFC_EXAMPLE)
        self.assertEqual(result["timestamp_ms"], 1645557742000)

    def test_mixed_case_is_accepted(self) -> None:
        self.assertEqual(inspect_uuid("F47ac10b-58CC-4372-a567-0E02b2c3d479")["version"], 4)

    def test_result_is_deterministic(self) -> None:
        self.assertEqual(inspect_uuid(V4_EXAMPLE), inspect_uuid(V4_EXAMPLE))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 123, b"f47ac10b-58cc-4372-a567-0e02b2c3d479"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    inspect_uuid(value)  # type: ignore[arg-type]

    def test_empty_string_raises(self) -> None:
        with self.assertRaisesRegex(InvalidUUIDError, "must not be empty"):
            inspect_uuid("")

    def test_malformed_strings_raise(self) -> None:
        bad = [
            "not-a-uuid",
            "f47ac10b58cc4372a5670e02b2c3d479",  # no hyphens
            "{f47ac10b-58cc-4372-a567-0e02b2c3d479}",  # braces
            "urn:uuid:f47ac10b-58cc-4372-a567-0e02b2c3d479",  # URN prefix
            " f47ac10b-58cc-4372-a567-0e02b2c3d479",  # leading space
            "f47ac10b-58cc-4372-a567-0e02b2c3d479 ",  # trailing space
            "f47ac10b-58cc-4372-a567-0e02b2c3d479\n",  # trailing newline
            "f47ac10b-58cc-4372-a567-0e02b2c3d4790",  # one char too long
            "f47ac10b-58cc-4372-a567-0e02b2c3d47",  # one char too short
            "f47ac10b-58cc-4372-a567-0e02b2c3d47g",  # non-hex character
            "f47ac10b-58cc-4372-a5670-e02b2c3d479",  # group shifted
            "f47ac10b_58cc_4372_a567_0e02b2c3d479",  # wrong separators
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(InvalidUUIDError):
                    inspect_uuid(value)

    def test_invalid_uuid_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(InvalidUUIDError, ValueError))


if __name__ == "__main__":
    unittest.main()
