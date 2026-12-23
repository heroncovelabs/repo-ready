import unittest

from repo_ready.iban_mod97_validator_a23p2_d23m2_099 import (
    IBAN_LENGTHS,
    REASONS,
    IbanValidation,
    compute_check_digits,
    format_iban,
    is_valid_iban,
    mod97,
    normalize_iban,
    validate_iban,
)

VALID_IBANS = (
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "NL91ABNA0417164300",
    "BE68539007547034",
    "FR1420041010050500013M02606",
    "NO9386011117947",
    "CH9300762011623852957",
)


class TestValidateIbanHappyPath(unittest.TestCase):
    def test_known_valid_ibans(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                result = validate_iban(iban)
                self.assertTrue(result.valid)
                self.assertIsNone(result.reason)
                self.assertEqual(result.iban, iban)
                self.assertTrue(is_valid_iban(iban))

    def test_normalizes_spaces_and_case(self) -> None:
        result = validate_iban(" gb82 west 1234 5698 7654 32 ")
        self.assertEqual(result, IbanValidation("GB82WEST12345698765432", None))
        self.assertEqual(result.country, "GB")

    def test_deterministic(self) -> None:
        self.assertEqual(validate_iban(VALID_IBANS[0]), validate_iban(VALID_IBANS[0]))


class TestValidateIbanFailures(unittest.TestCase):
    def assertReason(self, value: str, reason: str) -> None:
        result = validate_iban(value)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, reason)
        self.assertIn(reason, REASONS)
        self.assertFalse(is_valid_iban(value))

    def test_empty(self) -> None:
        self.assertReason("", "empty")
        self.assertReason("    ", "empty")

    def test_invalid_characters(self) -> None:
        self.assertReason("GB82-WEST-1234-5698-7654-32", "invalid_characters")
        self.assertReason("GB82WEST1234569876543\t2", "invalid_characters")
        self.assertReason("GB82WÉST12345698765432", "invalid_characters")

    def test_invalid_country_code(self) -> None:
        self.assertReason("1282WEST12345698765432", "invalid_country_code")
        self.assertReason("G", "invalid_country_code")

    def test_invalid_check_digits(self) -> None:
        self.assertReason("GBX2WEST12345698765432", "invalid_check_digits")
        self.assertReason("GB8", "invalid_check_digits")

    def test_unknown_country(self) -> None:
        self.assertReason("ZZ82WEST12345698765432", "unknown_country")

    def test_invalid_length(self) -> None:
        self.assertReason("GB82WEST1234569876543", "invalid_length")
        self.assertReason("GB82WEST123456987654321", "invalid_length")
        self.assertReason("GB82", "invalid_length")

    def test_checksum_mismatch(self) -> None:
        self.assertReason("GB83WEST12345698765432", "checksum_mismatch")
        self.assertReason("GB82WEST12345698765423", "checksum_mismatch")
        self.assertReason("GB00WEST12345698765432", "checksum_mismatch")
        self.assertReason("GB99WEST12345698765432", "checksum_mismatch")

    def test_first_failure_wins(self) -> None:
        # Unknown country is reported before length or checksum problems.
        self.assertReason("ZZ00", "unknown_country")

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 123, b"GB82WEST12345698765432", ["GB"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_iban(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid_iban(value)  # type: ignore[arg-type]


class TestNormalizeIban(unittest.TestCase):
    def test_removes_spaces_and_uppercases(self) -> None:
        self.assertEqual(normalize_iban("de89 3704 0044 0532 0130 00"), "DE89370400440532013000")

    def test_keeps_other_characters(self) -> None:
        self.assertEqual(normalize_iban("gb-82"), "GB-82")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            normalize_iban(42)  # type: ignore[arg-type]


class TestMod97(unittest.TestCase):
    def test_digits(self) -> None:
        self.assertEqual(mod97("97"), 0)
        self.assertEqual(mod97("98"), 1)
        self.assertEqual(mod97("0"), 0)

    def test_letters_expand_to_two_digits(self) -> None:
        self.assertEqual(mod97("A"), 10)
        self.assertEqual(mod97("Z"), 35)
        self.assertEqual(mod97("A0"), 100 % 97)

    def test_matches_integer_arithmetic_for_long_input(self) -> None:
        value = "3214282912345698765432161182"
        self.assertEqual(mod97(value), int(value) % 97)

    def test_rearranged_valid_iban_is_one(self) -> None:
        iban = VALID_IBANS[0]
        self.assertEqual(mod97(iban[4:] + iban[:4]), 1)

    def test_invalid_input(self) -> None:
        for value in ("", "ab", "12 3", "1-2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mod97(value)
        with self.assertRaises(TypeError):
            mod97(97)  # type: ignore[arg-type]


class TestComputeCheckDigits(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(compute_check_digits("GB", "WEST12345698765432"), "82")
        self.assertEqual(compute_check_digits("de", "3704 0044 0532 0130 00"), "89")
        self.assertEqual(compute_check_digits("NO", "86011117947"), "93")

    def test_round_trip_for_all_valid_samples(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(compute_check_digits(iban[:2], iban[4:]), iban[2:4])

    def test_always_two_digits(self) -> None:
        digits = compute_check_digits("BE", "539007547034")
        self.assertEqual(len(digits), 2)
        self.assertEqual(digits, "68")

    def test_invalid_country(self) -> None:
        for country in ("", "G", "GBR", "1B", "ÉÉ"):
            with self.subTest(country=country):
                with self.assertRaises(ValueError):
                    compute_check_digits(country, "WEST12345698765432")

    def test_invalid_bban(self) -> None:
        for bban in ("", "   ", "WEST-1234"):
            with self.subTest(bban=bban):
                with self.assertRaises(ValueError):
                    compute_check_digits("GB", bban)

    def test_non_string_arguments(self) -> None:
        with self.assertRaises(TypeError):
            compute_check_digits(None, "WEST12345698765432")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_check_digits("GB", 12345)  # type: ignore[arg-type]


class TestFormatIban(unittest.TestCase):
    def test_groups_of_four(self) -> None:
        self.assertEqual(format_iban("gb82west12345698765432"), "GB82 WEST 1234 5698 7654 32")
        self.assertEqual(format_iban("BE68539007547034"), "BE68 5390 0754 7034")

    def test_invalid_iban_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "checksum_mismatch"):
            format_iban("GB83WEST12345698765432")
        with self.assertRaisesRegex(ValueError, "empty"):
            format_iban("")


class TestIbanLengths(unittest.TestCase):
    def test_registry_shape(self) -> None:
        for country, length in IBAN_LENGTHS.items():
            with self.subTest(country=country):
                self.assertRegex(country, r"^[A-Z]{2}$")
                self.assertGreaterEqual(length, 15)
                self.assertLessEqual(length, 34)

    def test_known_lengths(self) -> None:
        self.assertEqual(IBAN_LENGTHS["NO"], 15)
        self.assertEqual(IBAN_LENGTHS["DE"], 22)
        self.assertEqual(IBAN_LENGTHS["FR"], 27)


if __name__ == "__main__":
    unittest.main()
