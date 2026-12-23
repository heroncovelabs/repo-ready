import unittest

from repo_ready.bic_swift_code_parser_a23p2_d23m2_098 import (
    BicCode,
    BicParseError,
    parse_bic,
)


class TestParseBicHappyPath(unittest.TestCase):
    def test_eight_character_code(self) -> None:
        result = parse_bic("DEUTDEFF")
        self.assertEqual(
            result,
            BicCode(
                bic="DEUTDEFF",
                bank_code="DEUT",
                country_code="DE",
                location_code="FF",
                branch_code=None,
            ),
        )

    def test_eleven_character_code(self) -> None:
        result = parse_bic("DEUTDEFF500")
        self.assertEqual(result.bank_code, "DEUT")
        self.assertEqual(result.country_code, "DE")
        self.assertEqual(result.location_code, "FF")
        self.assertEqual(result.branch_code, "500")
        self.assertEqual(result.bic, "DEUTDEFF500")

    def test_primary_office_branch(self) -> None:
        result = parse_bic("BOFAUS3NXXX")
        self.assertEqual(result.branch_code, "XXX")
        self.assertTrue(result.is_primary_office)

    def test_non_primary_branch_is_not_primary(self) -> None:
        result = parse_bic("DEUTDEFF500")
        self.assertFalse(result.is_primary_office)

    def test_eight_character_code_is_not_primary(self) -> None:
        self.assertFalse(parse_bic("DEUTDEFF").is_primary_office)

    def test_test_bic_location_second_char_zero(self) -> None:
        result = parse_bic("BOFAUS30")
        self.assertEqual(result.location_code, "30")
        self.assertTrue(result.is_test)

    def test_live_bic_location_not_test(self) -> None:
        self.assertFalse(parse_bic("DEUTDEFF").is_test)
        self.assertFalse(parse_bic("DEUTDEF1").is_test)

    def test_location_first_char_zero_is_not_test(self) -> None:
        self.assertFalse(parse_bic("DEUTDE0F").is_test)

    def test_digits_allowed_in_location_and_branch(self) -> None:
        result = parse_bic("ABCDUS33123")
        self.assertEqual(result.location_code, "33")
        self.assertEqual(result.branch_code, "123")

    def test_surrounding_whitespace_stripped(self) -> None:
        result = parse_bic("  DEUTDEFF500 \n")
        self.assertEqual(result.bic, "DEUTDEFF500")
        self.assertEqual(result.branch_code, "500")

    def test_lowercase_is_upper_cased(self) -> None:
        result = parse_bic("deutdeff")
        self.assertEqual(result.bic, "DEUTDEFF")
        self.assertEqual(result.bank_code, "DEUT")
        self.assertEqual(result.country_code, "DE")

    def test_result_is_frozen(self) -> None:
        result = parse_bic("DEUTDEFF")
        with self.assertRaises(AttributeError):
            result.bank_code = "XXXX"  # type: ignore[misc]


class TestParseBicErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "must be a string"):
            parse_bic(12345678)

    def test_none_rejected(self) -> None:
        with self.assertRaises(BicParseError):
            parse_bic(None)

    def test_empty_string_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "must not be empty"):
            parse_bic("")

    def test_whitespace_only_rejected_as_empty(self) -> None:
        with self.assertRaisesRegex(BicParseError, "must not be empty"):
            parse_bic("   ")

    def test_seven_characters_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "8 or 11"):
            parse_bic("DEUTDEF")

    def test_nine_characters_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "8 or 11"):
            parse_bic("DEUTDEFF5")

    def test_ten_characters_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "8 or 11"):
            parse_bic("DEUTDEFF50")

    def test_twelve_characters_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "8 or 11"):
            parse_bic("DEUTDEFF5000")

    def test_digit_in_bank_code_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "bank code"):
            parse_bic("DEU1DEFF")

    def test_digit_in_country_code_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "country code"):
            parse_bic("DEUT1EFF")

    def test_symbol_in_location_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "location code"):
            parse_bic("DEUTDE-F")

    def test_symbol_in_branch_rejected(self) -> None:
        with self.assertRaisesRegex(BicParseError, "branch code"):
            parse_bic("DEUTDEFF-00")

    def test_inner_space_rejected(self) -> None:
        with self.assertRaises(BicParseError):
            parse_bic("DEUT DEFF")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_bic("")


if __name__ == "__main__":
    unittest.main()
