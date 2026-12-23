import dataclasses
import unittest

from repo_ready.bic_swift_code_parser_a23p2 import BicCode, is_valid_bic, parse_bic


class TestParseBic(unittest.TestCase):
    def test_eleven_character_code_with_branch(self) -> None:
        bic = parse_bic("DEUTDEFF500")
        self.assertEqual(
            bic,
            BicCode(
                bank_code="DEUT",
                country_code="DE",
                location_code="FF",
                branch_code="500",
            ),
        )
        self.assertEqual(bic.code, "DEUTDEFF500")

    def test_eight_character_code_has_no_branch(self) -> None:
        bic = parse_bic("DEUTDEFF")
        self.assertEqual(bic.bank_code, "DEUT")
        self.assertEqual(bic.country_code, "DE")
        self.assertEqual(bic.location_code, "FF")
        self.assertIsNone(bic.branch_code)
        self.assertEqual(bic.code, "DEUTDEFF")

    def test_lowercase_and_surrounding_whitespace_are_normalized(self) -> None:
        self.assertEqual(parse_bic("  deutdeff500\n"), parse_bic("DEUTDEFF500"))
        self.assertEqual(parse_bic("\tbnpafrpp ").code, "BNPAFRPP")

    def test_digits_allowed_in_location_and_branch(self) -> None:
        bic = parse_bic("ABCDUS33X1Y")
        self.assertEqual(bic.location_code, "33")
        self.assertEqual(bic.branch_code, "X1Y")

    def test_digits_allowed_in_location_of_eight_character_code(self) -> None:
        bic = parse_bic("ABCDUS3A")
        self.assertEqual(bic.location_code, "3A")
        self.assertIsNone(bic.branch_code)

    def test_branch_code_xxx_is_kept_verbatim(self) -> None:
        self.assertEqual(parse_bic("BNPAFRPPXXX").branch_code, "XXX")

    def test_boundary_lengths(self) -> None:
        self.assertEqual(len(parse_bic("AAAABBCC").code), 8)
        self.assertEqual(len(parse_bic("AAAABBCCDDD").code), 11)

    def test_result_is_frozen(self) -> None:
        bic = parse_bic("DEUTDEFF")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bic.bank_code = "XXXX"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_bic("DEUTDEFF500"), parse_bic("DEUTDEFF500"))

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 12345, b"DEUTDEFF", ("DEUTDEFF",)):
            with self.assertRaises(TypeError):
                parse_bic(value)  # type: ignore[arg-type]

    def test_empty_and_whitespace_only_raise_value_error(self) -> None:
        for value in ("", "   ", "\n\t"):
            with self.assertRaisesRegex(ValueError, "empty"):
                parse_bic(value)

    def test_wrong_lengths_raise_value_error(self) -> None:
        for value in ("DEUTDEF", "DEUTDEFF5", "DEUTDEFF50", "DEUTDEFF5000", "A" * 12):
            with self.assertRaisesRegex(ValueError, "8 or 11 characters"):
                parse_bic(value)

    def test_bank_code_must_be_letters(self) -> None:
        for value in ("DEU1DEFF", "1EUTDEFF500", "DE-TDEFF"):
            with self.assertRaisesRegex(ValueError, "ISO 9362"):
                parse_bic(value)

    def test_country_code_must_be_letters(self) -> None:
        for value in ("DEUT1EFF", "DEUTD1FF500"):
            with self.assertRaisesRegex(ValueError, "ISO 9362"):
                parse_bic(value)

    def test_location_and_branch_reject_symbols(self) -> None:
        for value in ("DEUTDE#F", "DEUTDEFF5-0", "DEUTDEFF5 0"):
            with self.assertRaisesRegex(ValueError, "ISO 9362"):
                parse_bic(value)

    def test_internal_whitespace_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_bic("DEUT DEFF")

    def test_non_ascii_letters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_bic("DEUTDEFÉ")


class TestIsValidBic(unittest.TestCase):
    def test_valid_codes(self) -> None:
        self.assertTrue(is_valid_bic("DEUTDEFF"))
        self.assertTrue(is_valid_bic("deutdeff500"))

    def test_invalid_codes_return_false(self) -> None:
        for value in ("", "DEUTDEF", "DEUTDEFF5-", "1EUTDEFF", "DEUT DEFF"):
            self.assertFalse(is_valid_bic(value))

    def test_non_string_returns_false(self) -> None:
        for value in (None, 8, b"DEUTDEFF"):
            self.assertFalse(is_valid_bic(value))


if __name__ == "__main__":
    unittest.main()
