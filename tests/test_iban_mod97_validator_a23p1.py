import unittest
from dataclasses import FrozenInstanceError

from repo_ready import iban_mod97_validator_a23p1 as module
from repo_ready.iban_mod97_validator_a23p1 import (
    COUNTRY_LENGTHS,
    IbanResult,
    is_valid_iban,
    mod97_remainder,
    normalize_iban,
    validate_iban,
)

DE_VALID = "DE89370400440532013000"
GB_VALID = "GB82WEST12345698765432"
FR_VALID = "FR1420041010050500013M02606"
NL_VALID = "NL91ABNA0417164300"
ES_VALID = "ES9121000418450200051332"


def make_iban(country: str, bban: str) -> str:
    """Build an IBAN whose check digits follow the Mod-97-10 rule (test helper)."""
    numeric = "".join(str(int(char, 36)) for char in bban + country + "00")
    check = 98 - int(numeric) % 97
    return f"{country}{check:02d}{bban}"


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_country_lengths_table(self) -> None:
        self.assertEqual(COUNTRY_LENGTHS["DE"], 22)
        self.assertEqual(COUNTRY_LENGTHS["FR"], 27)
        self.assertEqual(COUNTRY_LENGTHS["NO"], 15)
        self.assertEqual(len(COUNTRY_LENGTHS), 20)
        for country, length in COUNTRY_LENGTHS.items():
            with self.subTest(country=country):
                self.assertEqual(len(country), 2)
                self.assertTrue(country.isupper() and country.isalpha())
                self.assertTrue(15 <= length <= 34)


class TestHappyPath(unittest.TestCase):
    def test_registered_examples_are_valid(self) -> None:
        for iban in [DE_VALID, GB_VALID, FR_VALID, NL_VALID, ES_VALID]:
            with self.subTest(iban=iban):
                result = validate_iban(iban)
                self.assertEqual(result.normalized, iban)
                self.assertEqual(result.country, iban[:2])
                self.assertTrue(result.format_ok)
                self.assertTrue(result.length_ok)
                self.assertTrue(result.checksum_ok)
                self.assertTrue(result.valid)
                self.assertTrue(is_valid_iban(iban))

    def test_grouped_and_lower_case_input(self) -> None:
        result = validate_iban("de89 3704 0044 0532 0130 00")
        self.assertEqual(result.normalized, DE_VALID)
        self.assertEqual(result.country, "DE")
        self.assertTrue(result.valid)

    def test_tabs_and_newlines_are_removed(self) -> None:
        self.assertEqual(normalize_iban("\tNL91\nABNA 0417164300 \r\n"), NL_VALID)
        self.assertTrue(is_valid_iban("\tNL91\nABNA 0417164300 \r\n"))

    def test_generated_iban_for_every_supported_country(self) -> None:
        for country, length in COUNTRY_LENGTHS.items():
            with self.subTest(country=country):
                iban = make_iban(country, "1" * (length - 4))
                self.assertEqual(len(iban), length)
                self.assertTrue(validate_iban(iban).valid)

    def test_deterministic(self) -> None:
        self.assertEqual(validate_iban(GB_VALID), validate_iban(GB_VALID))


class TestChecksum(unittest.TestCase):
    def test_wrong_last_digit_fails_checksum_only(self) -> None:
        result = validate_iban("DE89370400440532013001")
        self.assertEqual((result.format_ok, result.length_ok, result.checksum_ok), (True, True, False))
        self.assertFalse(result.valid)

    def test_transposed_check_digits_fail(self) -> None:
        result = validate_iban("ED89370400440532013000")
        self.assertFalse(result.checksum_ok)

    def test_mod97_remainder_of_valid_iban_is_one(self) -> None:
        for iban in [DE_VALID, GB_VALID, FR_VALID, NL_VALID, ES_VALID]:
            with self.subTest(iban=iban):
                self.assertEqual(mod97_remainder(iban), 1)

    def test_mod97_remainder_of_invalid_iban_is_not_one(self) -> None:
        remainder = mod97_remainder("DE89370400440532013001")
        self.assertTrue(0 <= remainder < 97)
        self.assertNotEqual(remainder, 1)

    def test_mod97_input_errors(self) -> None:
        for bad in ["", "ab", "DE-89", "de89370400440532013000"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    mod97_remainder(bad)
        with self.assertRaises(TypeError):
            mod97_remainder(None)  # type: ignore[arg-type]


class TestCountryLength(unittest.TestCase):
    def test_too_short_for_country(self) -> None:
        result = validate_iban("DE8937040044053201300")
        self.assertEqual(result.country, "DE")
        self.assertFalse(result.length_ok)
        self.assertFalse(result.valid)

    def test_too_long_for_country(self) -> None:
        result = validate_iban("DE890370400440532013000")
        self.assertTrue(result.format_ok)
        self.assertFalse(result.length_ok)
        self.assertFalse(result.valid)

    def test_unknown_country_with_valid_checksum(self) -> None:
        iban = make_iban("XX", "1234567890123456")
        result = validate_iban(iban)
        self.assertEqual(result.country, "XX")
        self.assertTrue(result.format_ok)
        self.assertFalse(result.length_ok)
        self.assertTrue(result.checksum_ok)
        self.assertFalse(result.valid)

    def test_maximum_format_length_is_accepted_by_format_only(self) -> None:
        iban = make_iban("XX", "1" * 30)
        self.assertEqual(len(iban), 34)
        result = validate_iban(iban)
        self.assertEqual((result.format_ok, result.length_ok, result.checksum_ok), (True, False, True))

    def test_over_maximum_length_fails_format(self) -> None:
        result = validate_iban("XX" + "00" + "1" * 31)
        self.assertFalse(result.format_ok)
        self.assertFalse(result.valid)

    def test_minimum_format_length_boundary(self) -> None:
        self.assertTrue(validate_iban("XX00" + "1" * 11).format_ok)
        self.assertFalse(validate_iban("XX00" + "1" * 10).format_ok)


class TestFormatErrors(unittest.TestCase):
    def test_empty_and_whitespace_only(self) -> None:
        for value in ["", "   ", "\t\n"]:
            with self.subTest(value=repr(value)):
                result = validate_iban(value)
                self.assertEqual(result, IbanResult("", "", False, False, False))
                self.assertFalse(result.valid)

    def test_digits_in_country_position(self) -> None:
        result = validate_iban("1N89370400440532013000")
        self.assertEqual(result, IbanResult("1N89370400440532013000", "", False, False, False))

    def test_non_alphanumeric_characters(self) -> None:
        for value in ["DE89-3704004405320130 00", "DE89370400440532013000!", "DE89_370400440532013000"]:
            with self.subTest(value=value):
                result = validate_iban(value)
                self.assertFalse(result.format_ok)
                self.assertEqual(result.country, "")
                self.assertFalse(result.valid)

    def test_non_ascii_letters_are_rejected(self) -> None:
        result = validate_iban("DÉ89370400440532013000")
        self.assertFalse(result.format_ok)

    def test_non_text_input_raises(self) -> None:
        for value in [None, 123, b"DE89370400440532013000", ["DE89"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_iban(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    normalize_iban(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid_iban(value)  # type: ignore[arg-type]


class TestNormalize(unittest.TestCase):
    def test_removes_whitespace_and_uppercases(self) -> None:
        self.assertEqual(normalize_iban(" gb82 west 1234 5698 7654 32 "), GB_VALID)

    def test_empty_stays_empty(self) -> None:
        self.assertEqual(normalize_iban(""), "")


class TestResultRecord(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = validate_iban(DE_VALID)
        with self.assertRaises(FrozenInstanceError):
            result.checksum_ok = False  # type: ignore[misc]

    def test_valid_requires_all_checks(self) -> None:
        self.assertFalse(IbanResult("X", "", True, True, False).valid)
        self.assertFalse(IbanResult("X", "", True, False, True).valid)
        self.assertFalse(IbanResult("X", "", False, True, True).valid)
        self.assertTrue(IbanResult("X", "", True, True, True).valid)


if __name__ == "__main__":
    unittest.main()
