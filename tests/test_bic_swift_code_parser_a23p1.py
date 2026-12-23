import dataclasses
import unittest

from repo_ready.bic_swift_code_parser_a23p1 import (
    BicCode,
    BicError,
    is_valid_bic,
    parse_bic,
)


class ParseBicTests(unittest.TestCase):
    def test_eight_character_code(self):
        self.assertEqual(parse_bic("DEUTDEFF"), BicCode("DEUT", "DE", "FF", None))

    def test_eleven_character_code(self):
        self.assertEqual(parse_bic("DEUTDEFF500"), BicCode("DEUT", "DE", "FF", "500"))

    def test_primary_office_branch_is_preserved(self):
        self.assertEqual(parse_bic("NEDSZAJJXXX").branch_code, "XXX")

    def test_alphanumeric_bank_location_and_branch(self):
        self.assertEqual(parse_bic("A1B2US3NA9Z"), BicCode("A1B2", "US", "3N", "A9Z"))

    def test_kosovo_is_accepted(self):
        self.assertEqual(parse_bic("MBKOXKPR").country_code, "XK")

    def test_str_round_trips(self):
        for code in ("DEUTDEFF", "DEUTDEFF500"):
            with self.subTest(code=code):
                self.assertEqual(str(parse_bic(code)), code)

    def test_result_is_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_bic("DEUTDEFF").bank_code = "XXXX"

    def test_wrong_lengths_are_rejected(self):
        for length in (0, 7, 9, 10, 12):
            code = "DEUTDEFF5000"[:length]
            with self.subTest(code=code):
                with self.assertRaisesRegex(BicError, "8 or 11"):
                    parse_bic(code)

    def test_disallowed_characters_are_rejected(self):
        cases = (
            "DEU-DEFF",  # separator in bank code
            "DEUTD3FF",  # digit in country code
            "DEUTDEF_",  # punctuation in location code
            "DEUTDEFF5-0",  # punctuation in branch code
            "deutdeff",  # lowercase
            "DEUTDEff",
            " DEUTDEF",
            "DEUTDEF\n",
            "DEUTDEFF50\n",
            "DÉUTDEFF",  # non-ASCII letter
            "DEUTDEF\uff11",  # fullwidth digit
        )
        for code in cases:
            with self.subTest(code=code):
                with self.assertRaisesRegex(BicError, "not allowed"):
                    parse_bic(code)

    def test_unknown_country_is_rejected(self):
        for code in ("DEUTZZFF", "DEUTUKFF500"):
            with self.subTest(code=code):
                with self.assertRaisesRegex(BicError, "country"):
                    parse_bic(code)

    def test_non_strings_are_rejected(self):
        for value in (None, 12345678, b"DEUTDEFF", ["DEUTDEFF"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(BicError, "must be a string"):
                    parse_bic(value)

    def test_error_is_a_value_error(self):
        with self.assertRaises(ValueError):
            parse_bic("")


class IsValidBicTests(unittest.TestCase):
    def test_valid_codes(self):
        self.assertTrue(is_valid_bic("DEUTDEFF"))
        self.assertTrue(is_valid_bic("DEUTDEFF500"))

    def test_invalid_values(self):
        for value in ("DEUTDEF", "DEUTZZFF", "deutdeff", None):
            with self.subTest(value=value):
                self.assertFalse(is_valid_bic(value))


if __name__ == "__main__":
    unittest.main()
