import dataclasses
import unittest

from repo_ready.bic_swift_code_parser_c23p1 import (
    BicCode,
    is_valid_bic,
    parse_bic,
)


class TestParseBicHappyPaths(unittest.TestCase):
    def test_eleven_character_branch_code(self) -> None:
        code = parse_bic("DEUTDEFF500")
        self.assertEqual(
            code,
            BicCode(
                bank_code="DEUT",
                country_code="DE",
                location_code="FF",
                branch_code="500",
            ),
        )
        self.assertEqual(code.bic, "DEUTDEFF500")
        self.assertFalse(code.is_primary_office)
        self.assertFalse(code.is_test_bic)

    def test_eight_character_code_has_no_branch(self) -> None:
        code = parse_bic("DEUTDEFF")
        self.assertEqual(code.bank_code, "DEUT")
        self.assertEqual(code.country_code, "DE")
        self.assertEqual(code.location_code, "FF")
        self.assertIsNone(code.branch_code)
        self.assertEqual(code.bic, "DEUTDEFF")
        self.assertTrue(code.is_primary_office)

    def test_branch_xxx_is_primary_office(self) -> None:
        code = parse_bic("BOFAUS3NXXX")
        self.assertEqual(code.branch_code, "XXX")
        self.assertTrue(code.is_primary_office)
        self.assertEqual(code.location_code, "3N")

    def test_test_bic_has_zero_second_location_character(self) -> None:
        code = parse_bic("DEUTDEF0")
        self.assertEqual(code.location_code, "F0")
        self.assertTrue(code.is_test_bic)
        self.assertTrue(parse_bic("DEUTDEF0XXX").is_test_bic)

    def test_zero_first_location_character_is_not_test(self) -> None:
        self.assertFalse(parse_bic("DEUTDE0F").is_test_bic)

    def test_alphanumeric_location_and_branch(self) -> None:
        code = parse_bic("ABCDUS33A1B")
        self.assertEqual(code.location_code, "33")
        self.assertEqual(code.branch_code, "A1B")

    def test_lowercase_and_whitespace_are_normalized(self) -> None:
        code = parse_bic("  deutdeff500\t")
        self.assertEqual(code.bic, "DEUTDEFF500")
        self.assertEqual(code.bank_code, "DEUT")

    def test_result_is_frozen(self) -> None:
        code = parse_bic("DEUTDEFF")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            code.bank_code = "XXXX"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_bic("DEUTDEFF500"), parse_bic("DEUTDEFF500"))


class TestParseBicErrors(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 12345678, b"DEUTDEFF"):
            with self.assertRaises(TypeError):
                parse_bic(value)  # type: ignore[arg-type]

    def test_empty_and_whitespace_only(self) -> None:
        for value in ("", "   ", "\n\t"):
            with self.assertRaisesRegex(ValueError, "empty"):
                parse_bic(value)

    def test_wrong_lengths(self) -> None:
        for value in ("DEUTDE", "DEUTDEF", "DEUTDEFF5", "DEUTDEFF50", "DEUTDEFF5000"):
            with self.assertRaisesRegex(ValueError, "8 or 11 characters"):
                parse_bic(value)

    def test_length_reported_after_stripping(self) -> None:
        with self.assertRaisesRegex(ValueError, "got 10"):
            parse_bic("  DEUTDEF  x")

    def test_bank_code_must_be_letters(self) -> None:
        with self.assertRaisesRegex(ValueError, "bank"):
            parse_bic("DEU1DEFF")

    def test_country_code_must_be_letters(self) -> None:
        with self.assertRaisesRegex(ValueError, "country"):
            parse_bic("DEUT1EFF")

    def test_invalid_characters_in_branch(self) -> None:
        with self.assertRaises(ValueError):
            parse_bic("DEUTDEFF5-0")

    def test_rejected_value_is_not_echoed(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_bic("SECR1ET9")
        self.assertNotIn("SECR1ET9", str(ctx.exception))


class TestIsValidBic(unittest.TestCase):
    def test_valid_codes(self) -> None:
        self.assertTrue(is_valid_bic("DEUTDEFF"))
        self.assertTrue(is_valid_bic("deutdeff500"))

    def test_invalid_codes(self) -> None:
        self.assertFalse(is_valid_bic(""))
        self.assertFalse(is_valid_bic("DEUTDEF"))
        self.assertFalse(is_valid_bic("DEU1DEFF"))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_bic(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
