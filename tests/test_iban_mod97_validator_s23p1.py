import unittest

from repo_ready.iban_mod97_validator_s23p1 import (
    COUNTRY_IBAN_LENGTHS,
    IbanError,
    check_iban,
    is_valid_iban,
    mod97,
    normalize_iban,
)

# Widely published example IBANs (checksums verified against Mod-97-10).
VALID_IBANS = [
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "NL91ABNA0417164300",
    "FR1420041010050500013M02606",
    "ES9121000418450200051332",
    "IT60X0542811101000000123456",
]


class TestMod97(unittest.TestCase):
    def test_known_remainders(self) -> None:
        self.assertEqual(mod97("1"), 1)
        self.assertEqual(mod97("97"), 0)
        self.assertEqual(mod97("98"), 1)
        self.assertEqual(mod97("0"), 0)

    def test_leading_zeros_do_not_change_remainder(self) -> None:
        self.assertEqual(mod97("000123"), mod97("123"))

    def test_large_input_is_deterministic(self) -> None:
        digits = "9" * 200
        self.assertEqual(mod97(digits), mod97(digits))
        self.assertEqual(mod97(digits), int(digits) % 97)

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            mod97("")

    def test_non_digit_rejected(self) -> None:
        for bad in ("12a", "1 2", "-1", "1.5", "\u0661"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                mod97(bad)


class TestNormalizeIban(unittest.TestCase):
    def test_strips_spaces_and_uppercases(self) -> None:
        self.assertEqual(
            normalize_iban("gb82 west 1234 5698 7654 32"),
            "GB82WEST12345698765432",
        )

    def test_already_normalized_is_unchanged(self) -> None:
        self.assertEqual(normalize_iban("DE89370400440532013000"), "DE89370400440532013000")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 123, b"DE89370400440532013000", ["DE89"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                normalize_iban(bad)  # type: ignore[arg-type]

    def test_rejects_punctuation_and_hyphens(self) -> None:
        for bad in ("GB82-WEST-1234", "GB82.WEST", "GB82_WEST", "GB82WEST\t1234"):
            with self.subTest(value=bad), self.assertRaises(IbanError):
                normalize_iban(bad)

    def test_rejects_non_ascii_letters(self) -> None:
        with self.assertRaises(IbanError):
            normalize_iban("GB82WÉST12345698765432")


class TestCheckIbanHappyPath(unittest.TestCase):
    def test_valid_examples_pass(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(check_iban(iban), iban)

    def test_grouped_and_lowercase_input_is_accepted(self) -> None:
        self.assertEqual(
            check_iban("de89 3704 0044 0532 0130 00"),
            "DE89370400440532013000",
        )

    def test_is_valid_iban_true_for_examples(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertTrue(is_valid_iban(iban))

    def test_every_registered_country_length_is_reachable(self) -> None:
        # Each country's length must be a plausible IBAN size.
        for country, length in COUNTRY_IBAN_LENGTHS.items():
            with self.subTest(country=country):
                self.assertEqual(len(country), 2)
                self.assertTrue(country.isalpha() and country.isupper())
                self.assertGreaterEqual(length, 15)
                self.assertLessEqual(length, 34)


class TestCheckIbanErrors(unittest.TestCase):
    def test_wrong_checksum_is_rejected(self) -> None:
        # Changing one check digit always breaks Mod-97-10.
        with self.assertRaisesRegex(IbanError, "Mod-97-10"):
            check_iban("GB83WEST12345698765432")

    def test_single_body_digit_change_is_rejected(self) -> None:
        with self.assertRaisesRegex(IbanError, "Mod-97-10"):
            check_iban("GB82WEST12345698765433")

    def test_wrong_length_for_country_is_rejected(self) -> None:
        with self.assertRaisesRegex(IbanError, "must be 22 characters, got 21"):
            check_iban("GB82WEST1234569876543")
        with self.assertRaisesRegex(IbanError, "must be 22 characters, got 23"):
            check_iban("GB82WEST123456987654321")

    def test_unknown_country_is_rejected(self) -> None:
        with self.assertRaisesRegex(IbanError, "unsupported IBAN country code: ZZ"):
            check_iban("ZZ82WEST12345698765432")

    def test_country_code_must_be_letters(self) -> None:
        with self.assertRaisesRegex(IbanError, "two-letter country code"):
            check_iban("G882WEST12345698765432")

    def test_check_digits_must_be_numeric(self) -> None:
        with self.assertRaisesRegex(IbanError, "check digits"):
            check_iban("GBX2WEST12345698765432")

    def test_too_short_is_rejected(self) -> None:
        with self.assertRaisesRegex(IbanError, "too short"):
            check_iban("GB82")
        with self.assertRaisesRegex(IbanError, "too short"):
            check_iban("")

    def test_invalid_characters_are_rejected(self) -> None:
        with self.assertRaises(IbanError):
            check_iban("GB82WEST1234569876543!")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_iban(None)  # type: ignore[arg-type]

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(IbanError, ValueError))


class TestIsValidIban(unittest.TestCase):
    def test_returns_false_for_malformed_strings(self) -> None:
        for bad in ("", "GB82", "ZZ82WEST12345698765432", "GB83WEST12345698765432", "GB82-WEST"):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_iban(bad))

    def test_non_string_still_raises(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_iban(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
