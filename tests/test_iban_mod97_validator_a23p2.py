import unittest
from dataclasses import FrozenInstanceError

from repo_ready import iban_mod97_validator_a23p2 as module
from repo_ready.iban_mod97_validator_a23p2 import (
    BAD_CHECKSUM,
    BAD_FORMAT,
    COUNTRY_LENGTHS,
    EMPTY,
    REASONS,
    UNKNOWN_COUNTRY,
    WRONG_LENGTH,
    IbanResult,
    check_iban,
    compute_check_digits,
    is_valid_iban,
    mod97,
    normalise_iban,
    validateIban,
    validate_iban,
)

GB_VALID = "GB82WEST12345698765432"
DE_VALID = "DE89370400440532013000"


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(validateIban, validate_iban)

    def test_reasons_order(self) -> None:
        self.assertEqual(REASONS, ("empty", "bad_format", "unknown_country", "wrong_length", "bad_checksum"))

    def test_registry_shape(self) -> None:
        for country, length in COUNTRY_LENGTHS.items():
            with self.subTest(country=country):
                self.assertEqual(len(country), 2)
                self.assertTrue(country.isalpha() and country.isupper())
                self.assertTrue(15 <= length <= 34)


class TestHappyPath(unittest.TestCase):
    def test_valid_gb(self) -> None:
        result = validate_iban(GB_VALID)
        self.assertEqual(result, IbanResult(True, "", GB_VALID, "GB"))

    def test_valid_de(self) -> None:
        result = validate_iban(DE_VALID)
        self.assertEqual(result, IbanResult(True, "", DE_VALID, "DE"))

    def test_spaces_and_lowercase_are_normalised(self) -> None:
        result = validate_iban("gb82 west 1234 5698 7654 32")
        self.assertEqual(result, IbanResult(True, "", GB_VALID, "GB"))

    def test_is_valid_iban(self) -> None:
        self.assertTrue(is_valid_iban(DE_VALID))
        self.assertFalse(is_valid_iban("DE89370400440532013001"))

    def test_check_iban_matches_validate(self) -> None:
        self.assertEqual(check_iban(GB_VALID), validate_iban(GB_VALID))

    def test_shortest_registered_length_valid(self) -> None:
        # NO: 15 characters; BBAN "86011117947" gives check digits "93".
        self.assertEqual(compute_check_digits("NO", "86011117947"), "93")
        self.assertTrue(is_valid_iban("NO9386011117947"))


class TestCountryLengths(unittest.TestCase):
    def test_registered_lengths(self) -> None:
        self.assertEqual(COUNTRY_LENGTHS["GB"], 22)
        self.assertEqual(COUNTRY_LENGTHS["DE"], 22)
        self.assertEqual(COUNTRY_LENGTHS["NO"], 15)
        self.assertEqual(COUNTRY_LENGTHS["FR"], 27)
        self.assertEqual(COUNTRY_LENGTHS["MT"], 31)

    def test_too_short_is_wrong_length(self) -> None:
        result = validate_iban("GB82WEST1234569876543")  # 21 characters
        self.assertEqual((result.valid, result.reason, result.country), (False, WRONG_LENGTH, "GB"))

    def test_too_long_is_wrong_length(self) -> None:
        result = validate_iban(GB_VALID + "0")
        self.assertEqual(result.reason, WRONG_LENGTH)

    def test_unknown_country(self) -> None:
        result = validate_iban("XX82WEST12345698765432")
        self.assertEqual((result.valid, result.reason, result.country), (False, UNKNOWN_COUNTRY, "XX"))

    def test_length_checked_before_checksum(self) -> None:
        self.assertEqual(validate_iban("GB00WEST1234569876543").reason, WRONG_LENGTH)


class TestChecksum(unittest.TestCase):
    def test_single_digit_change_is_bad_checksum(self) -> None:
        result = validate_iban("DE89370400440532013001")
        self.assertEqual((result.valid, result.reason, result.country), (False, BAD_CHECKSUM, "DE"))

    def test_bad_checksum_keeps_normalised_text(self) -> None:
        result = validate_iban("de89 3704 0044 0532 0130 01")
        self.assertEqual(result.iban, "DE89370400440532013001")
        self.assertEqual(result.reason, BAD_CHECKSUM)

    def test_compute_check_digits(self) -> None:
        self.assertEqual(compute_check_digits("GB", "WEST12345698765432"), "82")
        self.assertEqual(compute_check_digits("DE", "370400440532013000"), "89")
        self.assertEqual(compute_check_digits("gb", "west12345698765432"), "82")

    def test_check_digits_are_zero_padded(self) -> None:
        digits = compute_check_digits("NO", "5001234567")
        self.assertEqual(len(digits), 2)

    def test_computed_digits_make_valid_iban(self) -> None:
        digits = compute_check_digits("DE", "370400440532013000")
        self.assertTrue(is_valid_iban("DE" + digits + "370400440532013000"))

    def test_check_digits_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            compute_check_digits("G1", "WEST")
        with self.assertRaises(ValueError):
            compute_check_digits("GB", "")
        with self.assertRaises(ValueError):
            compute_check_digits("GB", "WEST-1")
        with self.assertRaises(TypeError):
            compute_check_digits(None, "WEST")  # type: ignore[arg-type]


class TestMod97(unittest.TestCase):
    def test_digits(self) -> None:
        self.assertEqual(mod97("0"), 0)
        self.assertEqual(mod97("1"), 1)
        self.assertEqual(mod97("98"), 1)
        self.assertEqual(mod97("97"), 0)

    def test_letters_map_to_ten_to_thirty_five(self) -> None:
        self.assertEqual(mod97("A"), 10)
        self.assertEqual(mod97("Z"), 35)
        self.assertEqual(mod97("a"), 10)

    def test_large_value(self) -> None:
        # "GB82WEST12345698765432" rearranged is a valid Mod-97 number.
        self.assertEqual(mod97("WEST12345698765432GB82"), 1)

    def test_empty_and_non_alnum_rejected(self) -> None:
        for value in ["", "A-1", " 1", "\u00e9", "1\n"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mod97(value)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            mod97(12)  # type: ignore[arg-type]


class TestFormatErrors(unittest.TestCase):
    def test_empty_values(self) -> None:
        for value in ["", "   ", " "]:
            with self.subTest(value=value):
                self.assertEqual(validate_iban(value), IbanResult(False, EMPTY, "", ""))

    def test_bad_format(self) -> None:
        for value in [
            "GB82WEST1234-5698765432",
            "GB82\tWEST12345698765432",
            "1282WEST12345698765432",
            "GBX2WEST12345698765432",
            "GB8",
            "G482WEST12345698765432",
            "GB82WEST12345698765432é",
        ]:
            with self.subTest(value=value):
                result = validate_iban(value)
                self.assertEqual((result.valid, result.reason, result.country), (False, BAD_FORMAT, ""))

    def test_bad_format_keeps_normalised_text(self) -> None:
        result = validate_iban(" gb-82 ")
        self.assertEqual(result.iban, "GB-82")

    def test_non_string_raises_type_error(self) -> None:
        for value in [None, 12, b"GB82", ["GB82"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_iban(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    normalise_iban(value)  # type: ignore[arg-type]

    def test_normalise(self) -> None:
        self.assertEqual(normalise_iban(" de89 37 "), "DE8937")


class TestResultRecord(unittest.TestCase):
    def test_frozen(self) -> None:
        result = validate_iban(GB_VALID)
        with self.assertRaises(FrozenInstanceError):
            result.valid = False  # type: ignore[misc]

    def test_is_valid_iban_false_for_empty(self) -> None:
        self.assertFalse(is_valid_iban(""))


if __name__ == "__main__":
    unittest.main()
