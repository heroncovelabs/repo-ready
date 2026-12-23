import unittest
from dataclasses import FrozenInstanceError

from repo_ready import iban_mod97_validator_m23p1 as module
from repo_ready.iban_mod97_validator_m23p1 import (
    COUNTRY_LENGTHS,
    ERRORS,
    IbanValidationResult,
    is_valid_iban,
    mod97_10,
    validate_iban,
)

VALID_IBANS = (
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
    "NL91ABNA0417164300",
    "BE68539007547034",
    "NO9386011117947",
    "CH9300762011623852957",
    "MT84MALT011000012345MTLCAST001S",
    "LC55HEMM000100010012001200023015",
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_country_lengths_are_read_only(self) -> None:
        with self.assertRaises(TypeError):
            COUNTRY_LENGTHS["ZZ"] = 20  # type: ignore[index]

    def test_result_is_frozen(self) -> None:
        result = validate_iban(VALID_IBANS[0])
        with self.assertRaises(FrozenInstanceError):
            result.valid = False  # type: ignore[misc]


class TestValid(unittest.TestCase):
    def test_known_ibans(self) -> None:
        for iban in VALID_IBANS:
            with self.subTest(iban=iban):
                self.assertEqual(
                    validate_iban(iban), IbanValidationResult(True, iban, None)
                )
                self.assertTrue(is_valid_iban(iban))

    def test_print_format_with_short_last_group(self) -> None:
        result = validate_iban("GB82 WEST 1234 5698 7654 32")
        self.assertEqual(result.iban, "GB82WEST12345698765432")
        self.assertTrue(result.valid)

    def test_print_format_with_full_last_group(self) -> None:
        result = validate_iban("BE68 5390 0754 7034")
        self.assertEqual(result.iban, "BE68539007547034")

    def test_extreme_check_digits(self) -> None:
        for iban in ("BE02000000000063", "BE97000000000002", "BE98000000000081"):
            with self.subTest(iban=iban):
                self.assertTrue(is_valid_iban(iban))

    def test_deterministic(self) -> None:
        self.assertEqual(
            validate_iban(VALID_IBANS[0]), validate_iban(VALID_IBANS[0])
        )


class TestInvalid(unittest.TestCase):
    def assert_error(self, iban: str, error: str) -> None:
        with self.subTest(iban=iban):
            self.assertEqual(
                validate_iban(iban), IbanValidationResult(False, None, error)
            )
            self.assertFalse(is_valid_iban(iban))
            self.assertIn(error, ERRORS)

    def test_invalid_characters(self) -> None:
        for iban in (
            "gb82WEST12345698765432",
            "GB82-WEST-1234-5698-7654-32",
            "BE68539007547034\n",
            "BE68\t5390\t0754\t7034",
            "BE6853900754703\u0664",
        ):
            self.assert_error(iban, "invalid_characters")

    def test_invalid_grouping(self) -> None:
        for iban in (
            " BE68539007547034",
            "BE68539007547034 ",
            "BE68  5390 0754 7034",
            "BE685 390 0754 7034",
            "   ",
        ):
            self.assert_error(iban, "invalid_grouping")

    def test_invalid_format(self) -> None:
        for iban in ("", "GB8", "1282WEST12345698765432", "GBXXWEST12345698765432"):
            self.assert_error(iban, "invalid_format")

    def test_unsupported_country(self) -> None:
        self.assert_error("ZZ68539007547034", "unsupported_country")
        self.assert_error("US68539007547034", "unsupported_country")

    def test_invalid_length(self) -> None:
        self.assert_error("BE6853900754703", "invalid_length")
        self.assert_error("BE685390075470340", "invalid_length")
        self.assert_error("GB82", "invalid_length")
        self.assert_error("BE68" + "0" * 10000, "invalid_length")

    def test_check_digits_never_generated(self) -> None:
        # Each passes the bare remainder test but is not a canonical IBAN.
        for iban in ("BE99000000000063", "BE00000000000002", "BE01000000000081"):
            self.assertEqual(mod97_10(iban[4:] + iban[:4]), 1)
            self.assert_error(iban, "invalid_check_digits")

    def test_checksum_mismatch(self) -> None:
        self.assert_error("BE69539007547034", "checksum_mismatch")
        self.assert_error("GB82WEST12345698765423", "checksum_mismatch")

    def test_non_string_raises(self) -> None:
        for value in (None, 123, b"BE68539007547034"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_iban(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid_iban(value)  # type: ignore[arg-type]


class TestMod97(unittest.TestCase):
    def test_remainders(self) -> None:
        self.assertEqual(mod97_10("0"), 0)
        self.assertEqual(mod97_10("97"), 0)
        self.assertEqual(mod97_10("98"), 1)
        self.assertEqual(mod97_10("A"), 10)
        self.assertEqual(mod97_10("Z"), 35)
        self.assertEqual(mod97_10("1A"), 13)  # 110 % 97

    def test_invalid_text(self) -> None:
        for text in ("", "a", "1 2", "1-2"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    mod97_10(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            mod97_10(97)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
