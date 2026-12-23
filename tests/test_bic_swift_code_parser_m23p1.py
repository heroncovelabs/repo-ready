"""Tests for the ISO 9362 BIC/SWIFT code parser."""

import dataclasses
import unittest

from repo_ready.bic_swift_code_parser_m23p1 import (
    BIC,
    BICError,
    is_valid_bic,
    parse_bic,
)


class TestParseBic(unittest.TestCase):
    def test_eight_character_code(self) -> None:
        bic = parse_bic("DEUTDEFF")
        self.assertEqual(bic, BIC("DEUT", "DE", "FF", None))
        self.assertEqual(str(bic), "DEUTDEFF")
        self.assertEqual(bic.bic8, "DEUTDEFF")
        self.assertEqual(bic.bic11, "DEUTDEFFXXX")
        self.assertTrue(bic.is_primary_office)

    def test_eleven_character_code(self) -> None:
        bic = parse_bic("DEUTDEFF500")
        self.assertEqual(bic.bank_code, "DEUT")
        self.assertEqual(bic.country_code, "DE")
        self.assertEqual(bic.location_code, "FF")
        self.assertEqual(bic.branch_code, "500")
        self.assertEqual(str(bic), "DEUTDEFF500")
        self.assertEqual(bic.bic8, "DEUTDEFF")
        self.assertEqual(bic.bic11, "DEUTDEFF500")
        self.assertFalse(bic.is_primary_office)

    def test_explicit_primary_office_branch_is_preserved(self) -> None:
        bic = parse_bic("NEDSZAJJXXX")
        self.assertEqual(bic.branch_code, "XXX")
        self.assertEqual(str(bic), "NEDSZAJJXXX")
        self.assertTrue(bic.is_primary_office)

    def test_digits_allowed_outside_country_code(self) -> None:
        bic = parse_bic("A1B2US33A0Z")
        self.assertEqual(bic, BIC("A1B2", "US", "33", "A0Z"))

    def test_kosovo_country_code(self) -> None:
        self.assertEqual(parse_bic("MBKOXKPR").country_code, "XK")

    def test_result_is_immutable(self) -> None:
        bic = parse_bic("DEUTDEFF")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bic.bank_code = "ABCD"  # type: ignore[misc]


class TestInvalidBic(unittest.TestCase):
    def assert_rejected(self, value: object, message: str) -> None:
        with self.subTest(value=value):
            with self.assertRaisesRegex(BICError, message):
                parse_bic(value)
            self.assertFalse(is_valid_bic(value))

    def test_non_strings(self) -> None:
        for value in (None, 12345678, b"DEUTDEFF", ["DEUTDEFF"]):
            self.assert_rejected(value, "must be a string")

    def test_wrong_lengths(self) -> None:
        for value in (
            "",
            "DEUTDEF",
            "DEUTDEFF5",
            "DEUTDEFF50",
            "DEUTDEFF5000",
            "DEUTDEFF\n",
            " DEUTDEFF ",
        ):
            self.assert_rejected(value, "8 or 11 characters")

    def test_bad_characters(self) -> None:
        for value in (
            "deutdeff",
            "DEUTDEff",
            "DEUT-EFF",
            "DE TDEFF",
            "DEUTD3FF",
            "DEUTDEF_",
            "DEUTDEFF5-0",
            "DEUTDEFF50\n",
            "DEUTDEF\u00c9",
            "DEUTDEFF\uff15\uff10\uff10",
        ):
            self.assert_rejected(value, "uppercase ASCII")

    def test_unknown_country_code(self) -> None:
        for value in ("DEUTZZFF", "DEUTUKFF500", "DEUTAAFF"):
            self.assert_rejected(value, "unknown BIC country code")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_bic("BAD")


class TestIsValidBic(unittest.TestCase):
    def test_valid_codes(self) -> None:
        for value in ("DEUTDEFF", "DEUTDEFF500", "CHASUS33", "BNPAFRPPXXX"):
            with self.subTest(value=value):
                self.assertTrue(is_valid_bic(value))


if __name__ == "__main__":
    unittest.main()
