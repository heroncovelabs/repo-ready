import dataclasses
import unittest

from repo_ready.iban_mod97_validator import (
    COUNTRY_LENGTHS,
    MAX_LENGTH,
    MIN_LENGTH,
    IbanError,
    IbanValidation,
    check_country_length,
    check_format,
    check_mod97,
    country_length,
    is_valid_iban,
    mod97,
    normalize_iban,
    validate_iban,
)

VALID_IBANS = (
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
    "NL91ABNA0417164300",
    "NO9386011117947",
    "BE68539007547034",
    "CH9300762011623852957",
    "ES9121000418450200051332",
    "IT60X0542811101000000123456",
    "PL61109010140000071219812874",
)


class TestNormalizeIban(unittest.TestCase):
    def test_removes_spaces_and_uppercases(self) -> None:
        self.assertEqual(
            normalize_iban("gb82 west 1234 5698 7654 32"), "GB82WEST12345698765432"
        )
        self.assertEqual(normalize_iban("  de89\t3704\n0044 0532 0130 00 "),
                         "DE89370400440532013000")

    def test_already_normalized_is_unchanged(self) -> None:
        self.assertEqual(normalize_iban("GB82WEST12345698765432"),
                         "GB82WEST12345698765432")

    def test_empty_string(self) -> None:
        self.assertEqual(normalize_iban(""), "")
        self.assertEqual(normalize_iban("   "), "")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 42, b"GB82WEST12345698765432", ["GB82"]):
            with self.subTest(bad=bad), self.assertRaises(IbanError):
                normalize_iban(bad)  # type: ignore[arg-type]


class TestCountryLength(unittest.TestCase):
    def test_known_countries(self) -> None:
        self.assertEqual(country_length("GB"), 22)
        self.assertEqual(country_length("de"), 22)
        self.assertEqual(country_length(" NO "), 15)
        self.assertEqual(country_length("MT"), 31)

    def test_unknown_country(self) -> None:
        self.assertIsNone(country_length("ZZ"))
        self.assertIsNone(country_length(""))
        self.assertIsNone(country_length("1B"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(IbanError):
            country_length(None)  # type: ignore[arg-type]

    def test_table_bounds_are_sane(self) -> None:
        self.assertTrue(COUNTRY_LENGTHS)
        for code, length in COUNTRY_LENGTHS.items():
            with self.subTest(code=code):
                self.assertEqual(len(code), 2)
                self.assertTrue(code.isalpha() and code.isupper())
                self.assertGreaterEqual(length, MIN_LENGTH)
                self.assertLessEqual(length, MAX_LENGTH)


class TestCheckFormat(unittest.TestCase):
    def test_accepts_well_formed_ibans(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(check_format(iban), ())

    def test_empty(self) -> None:
        self.assertEqual(check_format(""), ("IBAN is empty",))

    def test_length_bounds(self) -> None:
        too_short = "GB82WEST123456"  # 14 characters
        too_long = "GB82" + "A" * (MAX_LENGTH - 3)  # 35 characters
        self.assertEqual(len(too_short), MIN_LENGTH - 1)
        self.assertEqual(len(too_long), MAX_LENGTH + 1)
        self.assertIn(
            f"IBAN length {MIN_LENGTH - 1} is outside {MIN_LENGTH}..{MAX_LENGTH}",
            check_format(too_short),
        )
        self.assertIn(
            f"IBAN length {MAX_LENGTH + 1} is outside {MIN_LENGTH}..{MAX_LENGTH}",
            check_format(too_long),
        )

    def test_boundary_lengths_are_not_length_errors(self) -> None:
        for length in (MIN_LENGTH, MAX_LENGTH):
            iban = "GB82" + "A" * (length - 4)
            with self.subTest(length=length):
                self.assertEqual(check_format(iban), ())

    def test_invalid_characters_are_reported_sorted_and_unique(self) -> None:
        errors = check_format("GB82WEST1234569876543-")
        self.assertIn("IBAN contains invalid characters: -", errors)
        errors = check_format("GB82WEST1234569876543-!")
        self.assertIn("IBAN contains invalid characters: !-", errors)

    def test_country_code_must_be_letters(self) -> None:
        self.assertIn(
            "IBAN country code must be two letters", check_format("1B82WEST12345698765432")
        )
        self.assertIn(
            "IBAN country code must be two letters", check_format("G182WEST12345698765432")
        )

    def test_check_digits_must_be_digits(self) -> None:
        self.assertIn(
            "IBAN check digits must be two digits",
            check_format("GBXXWEST12345698765432"),
        )
        self.assertIn(
            "IBAN check digits must be two digits",
            check_format("GB8AWEST12345698765432"),
        )

    def test_multiple_errors_are_all_reported(self) -> None:
        errors = check_format("1BXXWEST1234569876543-")
        self.assertEqual(len(errors), 3)
        self.assertIn("IBAN country code must be two letters", errors)
        self.assertIn("IBAN check digits must be two digits", errors)

    def test_short_inputs_do_not_raise(self) -> None:
        for raw in ("G", "GB", "GB8"):
            with self.subTest(raw=raw):
                self.assertEqual(
                    check_format(raw),
                    (f"IBAN length {len(raw)} is outside {MIN_LENGTH}..{MAX_LENGTH}",),
                )


class TestCheckCountryLength(unittest.TestCase):
    def test_matching_length(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(check_country_length(iban), ())

    def test_wrong_length_for_country(self) -> None:
        self.assertEqual(
            check_country_length("GB82WEST1234569876543"),
            ("IBAN for GB must be 22 characters, got 21",),
        )
        self.assertEqual(
            check_country_length("NO93860111179470"),
            ("IBAN for NO must be 15 characters, got 16",),
        )

    def test_unknown_country(self) -> None:
        self.assertEqual(
            check_country_length("ZZ82WEST12345698765432"),
            ("unknown IBAN country code: ZZ",),
        )

    def test_too_short_and_non_letter_country(self) -> None:
        self.assertEqual(
            check_country_length("G"),
            ("IBAN is too short to carry a country code",),
        )
        self.assertEqual(
            check_country_length("1B82WEST12345698765432"),
            ("IBAN country code must be two letters",),
        )


class TestMod97(unittest.TestCase):
    def test_valid_ibans_have_remainder_one(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(mod97(iban), 1)

    def test_known_remainders(self) -> None:
        # GB82WEST12345698765432 is valid; swapping the check digits breaks it.
        self.assertNotEqual(mod97("GB28WEST12345698765432"), 1)
        self.assertEqual(mod97("GB00WEST12345698765432"), mod97("GB00WEST12345698765432"))

    def test_letter_expansion(self) -> None:
        # "AA00" -> "00" + "1010" -> 101000 mod 97.
        self.assertEqual(mod97("AA00"), 101000 % 97)
        self.assertEqual(mod97("ZZ00"), (35 * 100 + 35) * 100 % 97)

    def test_deterministic(self) -> None:
        self.assertEqual(mod97("DE89370400440532013000"), mod97("DE89370400440532013000"))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(IbanError):
            mod97("GB8")
        with self.assertRaises(IbanError):
            mod97("GB82WEST1234569876543-")
        with self.assertRaises(IbanError):
            mod97(None)  # type: ignore[arg-type]


class TestCheckMod97(unittest.TestCase):
    def test_valid(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(check_mod97(iban), ())

    def test_invalid_checksum_message(self) -> None:
        errors = check_mod97("GB28WEST12345698765432")
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith("IBAN checksum failed: mod-97 remainder is "))
        self.assertTrue(errors[0].endswith(", expected 1"))

    def test_invalid_characters_are_reported_not_raised(self) -> None:
        self.assertEqual(
            check_mod97("GB82WEST1234569876543-"),
            ("invalid IBAN character: '-'",),
        )
        self.assertEqual(
            check_mod97("GB8"), ("IBAN must have at least 4 characters to compute mod-97",)
        )


class TestValidateIban(unittest.TestCase):
    def test_valid_ibans(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                result = validate_iban(iban)
                self.assertIsInstance(result, IbanValidation)
                self.assertEqual(result.iban, iban)
                self.assertEqual(result.country, iban[:2])
                self.assertEqual(result.errors, ())
                self.assertTrue(result.valid)
                self.assertTrue(is_valid_iban(iban))

    def test_spaced_and_lowercase_input_is_accepted(self) -> None:
        result = validate_iban("gb82 west 1234 5698 7654 32")
        self.assertEqual(result.iban, "GB82WEST12345698765432")
        self.assertTrue(result.valid)

    def test_bad_checksum(self) -> None:
        result = validate_iban("GB28WEST12345698765432")
        self.assertFalse(result.valid)
        self.assertEqual(result.country, "GB")
        self.assertEqual(len(result.errors), 1)
        self.assertIn("checksum failed", result.errors[0])
        self.assertFalse(is_valid_iban("GB28WEST12345698765432"))

    def test_wrong_country_length(self) -> None:
        result = validate_iban("GB82WEST1234569876543")
        self.assertFalse(result.valid)
        self.assertEqual(
            result.errors[0], "IBAN for GB must be 22 characters, got 21"
        )
        self.assertIn("checksum failed", result.errors[1])

    def test_unknown_country(self) -> None:
        result = validate_iban("ZZ82WEST12345698765432")
        self.assertFalse(result.valid)
        self.assertEqual(result.errors[0], "unknown IBAN country code: ZZ")
        self.assertIn("checksum failed", result.errors[1])

    def test_empty_and_whitespace(self) -> None:
        for raw in ("", "   ", "\t\n"):
            with self.subTest(raw=raw):
                result = validate_iban(raw)
                self.assertEqual(result.iban, "")
                self.assertEqual(result.country, "")
                self.assertEqual(result.errors, ("IBAN is empty",))
                self.assertFalse(result.valid)

    def test_format_errors_short_circuit_later_checks(self) -> None:
        result = validate_iban("GB82WEST1234569876543-")
        self.assertEqual(
            result.errors, ("IBAN contains invalid characters: -",)
        )

    def test_short_input_reports_length_only(self) -> None:
        result = validate_iban("GB8")
        self.assertEqual(
            result.errors, (f"IBAN length 3 is outside {MIN_LENGTH}..{MAX_LENGTH}",)
        )
        self.assertEqual(result.country, "GB")

    def test_single_character_has_no_country(self) -> None:
        result = validate_iban("G")
        self.assertEqual(result.country, "")
        self.assertFalse(result.valid)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 123, b"GB82WEST12345698765432"):
            with self.subTest(bad=bad), self.assertRaises(IbanError):
                validate_iban(bad)  # type: ignore[arg-type]

    def test_result_is_frozen_and_deterministic(self) -> None:
        first = validate_iban("DE89370400440532013000")
        second = validate_iban("DE89370400440532013000")
        self.assertEqual(first, second)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.iban = "X"  # type: ignore[misc]

    def test_errors_are_a_tuple(self) -> None:
        result = validate_iban("GB28WEST12345698765432")
        self.assertIsInstance(result.errors, tuple)


if __name__ == "__main__":
    unittest.main()
