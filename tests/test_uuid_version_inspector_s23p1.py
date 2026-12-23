import unittest
import uuid

from repo_ready.uuid_version_inspector_s23p1 import (
    UUIDInfo,
    UUIDParseError,
    parse_uuid,
)


def _with_clock_byte(clock_hex: str, version_nibble: str = "7") -> str:
    """Build a canonical UUID with a chosen variant byte and version nibble."""
    return "00000000-0000-{}000-{}00-000000000000".format(version_nibble, clock_hex)


class TestHappyPaths(unittest.TestCase):
    def test_rfc_v7_example_from_rfc9562(self) -> None:
        info = parse_uuid("017f22e2-79b0-7cc3-98c4-dc0c0c07398f")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.variant, "RFC 9562")
        self.assertEqual(info.timestamp_ms, 1645557742000)

    def test_v4_random_uuid(self) -> None:
        info = parse_uuid("f47ac10b-58cc-4372-a567-0e02b2c3d479")
        self.assertEqual(info.version, 4)
        self.assertEqual(info.variant, "RFC 9562")
        self.assertIsNone(info.timestamp_ms)

    def test_v1_time_based_uuid(self) -> None:
        info = parse_uuid("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
        self.assertEqual(info.version, 1)
        self.assertEqual(info.variant, "RFC 9562")
        self.assertIsNone(info.timestamp_ms)

    def test_nil_uuid(self) -> None:
        info = parse_uuid("00000000-0000-0000-0000-000000000000")
        self.assertEqual(info.version, 0)
        self.assertEqual(info.variant, "NCS")
        self.assertIsNone(info.timestamp_ms)

    def test_max_uuid(self) -> None:
        info = parse_uuid("ffffffff-ffff-ffff-ffff-ffffffffffff")
        self.assertEqual(info.version, 15)
        self.assertEqual(info.variant, "Future")
        self.assertIsNone(info.timestamp_ms)

    def test_microsoft_variant(self) -> None:
        info = parse_uuid("00000000-0000-4000-c000-000000000046")
        self.assertEqual(info.version, 4)
        self.assertEqual(info.variant, "Microsoft")
        self.assertIsNone(info.timestamp_ms)

    def test_returns_uuidinfo_dataclass(self) -> None:
        info = parse_uuid("017f22e2-79b0-7cc3-98c4-dc0c0c07398f")
        self.assertIsInstance(info, UUIDInfo)
        self.assertEqual(info.value, "017f22e2-79b0-7cc3-98c4-dc0c0c07398f")

    def test_uppercase_input_is_normalised(self) -> None:
        info = parse_uuid("017F22E2-79B0-7CC3-98C4-DC0C0C07398F")
        self.assertEqual(info.value, "017f22e2-79b0-7cc3-98c4-dc0c0c07398f")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.timestamp_ms, 1645557742000)

    def test_mixed_case_input_is_normalised(self) -> None:
        info = parse_uuid("017F22e2-79b0-7Cc3-98c4-DC0c0c07398F")
        self.assertEqual(info.value, "017f22e2-79b0-7cc3-98c4-dc0c0c07398f")

    def test_is_deterministic(self) -> None:
        text = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
        self.assertEqual(parse_uuid(text), parse_uuid(text))

    def test_dataclass_is_frozen(self) -> None:
        info = parse_uuid("00000000-0000-0000-0000-000000000000")
        with self.assertRaises(AttributeError):
            info.version = 9  # type: ignore[misc]

    def test_version_agrees_with_stdlib_for_rfc_uuids(self) -> None:
        samples = [
            uuid.uuid4(),
            uuid.uuid1(),
            uuid.uuid3(uuid.NAMESPACE_DNS, "example.com"),
            uuid.uuid5(uuid.NAMESPACE_DNS, "example.com"),
        ]
        for sample in samples:
            with self.subTest(sample=str(sample)):
                self.assertEqual(sample.variant, uuid.RFC_4122)
                info = parse_uuid(str(sample))
                self.assertEqual(info.version, sample.version)
                self.assertEqual(info.variant, "RFC 9562")


class TestV7Timestamps(unittest.TestCase):
    def test_timestamp_zero(self) -> None:
        info = parse_uuid("00000000-0000-7000-8000-000000000000")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.timestamp_ms, 0)

    def test_timestamp_maximum_48_bits(self) -> None:
        info = parse_uuid("ffffffff-ffff-7fff-bfff-ffffffffffff")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.timestamp_ms, (1 << 48) - 1)

    def test_timestamp_ignores_random_bits(self) -> None:
        a = parse_uuid("00000001-0000-7000-8000-000000000000")
        b = parse_uuid("00000001-0000-7fff-bfff-ffffffffffff")
        self.assertEqual(a.timestamp_ms, 1 << 16)
        self.assertEqual(b.timestamp_ms, 1 << 16)

    def test_timestamp_is_big_endian_millis(self) -> None:
        info = parse_uuid("01234567-89ab-7cde-8f01-234567890abc")
        self.assertEqual(info.timestamp_ms, 0x0123456789AB)

    def test_timestamp_known_value_one_second(self) -> None:
        info = parse_uuid("00000000-03e8-7000-8000-000000000000")
        self.assertEqual(info.timestamp_ms, 1000)

    def test_timestamp_with_microsoft_variant_is_none(self) -> None:
        info = parse_uuid("017f22e2-79b0-7cc3-c8c4-dc0c0c07398f")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.variant, "Microsoft")
        self.assertIsNone(info.timestamp_ms)

    def test_timestamp_with_ncs_variant_is_none(self) -> None:
        info = parse_uuid("017f22e2-79b0-7cc3-18c4-dc0c0c07398f")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.variant, "NCS")
        self.assertIsNone(info.timestamp_ms)

    def test_timestamp_with_future_variant_is_none(self) -> None:
        info = parse_uuid("017f22e2-79b0-7cc3-f8c4-dc0c0c07398f")
        self.assertEqual(info.version, 7)
        self.assertEqual(info.variant, "Future")
        self.assertIsNone(info.timestamp_ms)

    def test_non_v7_version_has_no_timestamp(self) -> None:
        for version in ("1", "3", "4", "5", "6", "8", "a", "f"):
            with self.subTest(version=version):
                text = "017f22e2-79b0-{}cc3-98c4-dc0c0c07398f".format(version)
                info = parse_uuid(text)
                self.assertEqual(info.version, int(version, 16))
                self.assertIsNone(info.timestamp_ms)


class TestVariantBoundaries(unittest.TestCase):
    def test_variant_from_clock_byte(self) -> None:
        cases = {
            "00": "NCS",
            "3f": "NCS",
            "7f": "NCS",
            "80": "RFC 9562",
            "9a": "RFC 9562",
            "bf": "RFC 9562",
            "c0": "Microsoft",
            "d5": "Microsoft",
            "df": "Microsoft",
            "e0": "Future",
            "ff": "Future",
        }
        for clock_hex, expected in cases.items():
            with self.subTest(clock=clock_hex):
                info = parse_uuid(_with_clock_byte(clock_hex, "4"))
                self.assertEqual(info.variant, expected)

    def test_version_nibble_covers_all_values(self) -> None:
        for nibble in "0123456789abcdef":
            with self.subTest(nibble=nibble):
                info = parse_uuid(_with_clock_byte("80", nibble))
                self.assertEqual(info.version, int(nibble, 16))


class TestInvalidInput(unittest.TestCase):
    def assertInvalid(self, text: object) -> None:
        with self.assertRaises(UUIDParseError):
            parse_uuid(text)

    def test_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(UUIDParseError, ValueError))

    def test_empty_string(self) -> None:
        self.assertInvalid("")

    def test_too_short(self) -> None:
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c07398")

    def test_too_long(self) -> None:
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c07398f0")

    def test_missing_hyphens(self) -> None:
        self.assertInvalid("017f22e279b07cc398c4dc0c0c07398f")

    def test_hyphen_in_wrong_position(self) -> None:
        self.assertInvalid("017f22e27-9b0-7cc3-98c4-dc0c0c07398f")

    def test_non_hex_character(self) -> None:
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c07398g")

    def test_non_ascii_digit_rejected(self) -> None:
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c0739\u0664f")

    def test_surrounding_whitespace(self) -> None:
        self.assertInvalid(" 017f22e2-79b0-7cc3-98c4-dc0c0c07398f")
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c07398f ")

    def test_trailing_newline(self) -> None:
        self.assertInvalid("017f22e2-79b0-7cc3-98c4-dc0c0c07398f\n")

    def test_braces_rejected(self) -> None:
        self.assertInvalid("{017f22e2-79b0-7cc3-98c4-dc0c0c07398f}")

    def test_urn_prefix_rejected(self) -> None:
        self.assertInvalid("urn:uuid:017f22e2-79b0-7cc3-98c4-dc0c0c07398f")

    def test_none_rejected(self) -> None:
        self.assertInvalid(None)

    def test_bytes_rejected(self) -> None:
        self.assertInvalid(b"017f22e2-79b0-7cc3-98c4-dc0c0c07398f")

    def test_integer_rejected(self) -> None:
        self.assertInvalid(12345)

    def test_uuid_object_rejected(self) -> None:
        self.assertInvalid(uuid.UUID(int=0))

    def test_error_message_names_input(self) -> None:
        with self.assertRaises(UUIDParseError) as ctx:
            parse_uuid("not-a-uuid")
        self.assertIn("not-a-uuid", str(ctx.exception))

    def test_non_string_error_names_type(self) -> None:
        with self.assertRaises(UUIDParseError) as ctx:
            parse_uuid(42)
        self.assertIn("int", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
