import unittest

from repo_ready.iban_mod97_validator_n23p1 import (
    IBAN_LENGTHS,
    mod97,
    validate_iban,
)

# Published example IBANs; none refers to a real customer account.
EXAMPLES = (
    "BE68539007547034",
    "CH9300762011623852957",
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
    "GB82WEST12345698765432",
    "LC55HEMM000100010012001200023015",
    "MT84MALT011000012345MTLCAST001S",
    "NL91ABNA0417164300",
    "NO9386011117947",
    "RU0204452560040702810412345678901",
    "SA0380000000608010167519",
)


def with_check_digits(country: str, bban: str) -> str:
    check = 98 - mod97(country + "00" + bban)
    return f"{country}{check:02d}{bban}"


class TestValidateIban(unittest.TestCase):
    def assert_error(self, value: object, error: str) -> None:
        result = validate_iban(value)
        self.assertFalse(result["valid"], value)
        self.assertEqual(result["error"], error, value)

    def test_published_examples_are_valid(self) -> None:
        for iban in EXAMPLES:
            with self.subTest(iban=iban):
                self.assertEqual(
                    validate_iban(iban),
                    {"valid": True, "error": None, "iban": iban, "country": iban[:2]},
                )

    def test_print_form_and_lower_case_are_normalized(self) -> None:
        for value in (
            "GB82 WEST 1234 5698 7654 32",
            "gb82west12345698765432",
            "gb82 West 1234 5698 7654 32",
        ):
            with self.subTest(value=value):
                result = validate_iban(value)
                self.assertTrue(result["valid"])
                self.assertEqual(result["iban"], "GB82WEST12345698765432")

    def test_print_form_with_full_last_group(self) -> None:
        self.assertTrue(validate_iban("BE68 5390 0754 7034")["valid"])

    def test_bad_format(self) -> None:
        for value in (
            "",
            "GB",
            "GB82",
            " GB82WEST12345698765432",
            "GB82WEST12345698765432 ",
            "GB82WEST12345698765432\n",
            "GB82  WEST 1234 5698 7654 32",
            "GB82 WES T1234 5698 7654 32",
            "GB82 WEST12345698765432",
            "GB82-WEST-1234-5698-7654-32",
            "GB82\tWEST\t1234\t5698\t7654\t32",
            "1282WEST12345698765432",
            "GBX2WEST12345698765432",
            "GB82WEST1234569876543!",
        ):
            with self.subTest(value=value):
                self.assert_error(value, "bad_format")

    def test_non_ascii_look_alikes_are_rejected(self) -> None:
        # Long s upper-cases to "S"; the others are non-ASCII digits.
        for value in (
            "GB82WE\u017fT12345698765432",
            "GB\uff18\uff12WEST12345698765432",
            "GB82WEST1234569876543\u0662",
        ):
            with self.subTest(value=value):
                self.assert_error(value, "bad_format")

    def test_non_string(self) -> None:
        for value in (None, 123, b"GB82WEST12345698765432"):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_iban(value),
                    {
                        "valid": False,
                        "error": "not_a_string",
                        "iban": None,
                        "country": None,
                    },
                )

    def test_unknown_country(self) -> None:
        self.assert_error(with_check_digits("ZZ", "12345678901234"), "unknown_country")

    def test_wrong_length_even_with_correct_checksum(self) -> None:
        for bban in ("WEST1234569876543", "WEST123456987654321"):
            with self.subTest(bban=bban):
                iban = with_check_digits("GB", bban)
                self.assertEqual(mod97(iban), 1)
                self.assert_error(iban, "bad_length")

    def test_single_digit_error_fails_checksum(self) -> None:
        self.assert_error("GB82WEST12345698765433", "bad_checksum")

    def test_adjacent_transposition_fails_checksum(self) -> None:
        self.assert_error("GB82WEST12345698765423", "bad_checksum")

    def test_reserved_check_digits_rejected_despite_remainder_one(self) -> None:
        # Check digits that differ by 97 give the same remainder.
        for canonical, reserved in (("97", "00"), ("98", "01"), ("02", "99")):
            with self.subTest(reserved=reserved):
                bban = next(
                    f"{n:012d}"
                    for n in range(1000)
                    if with_check_digits("BE", f"{n:012d}")[2:4] == canonical
                )
                self.assertTrue(validate_iban(f"BE{canonical}{bban}")["valid"])
                self.assertEqual(mod97(f"BE{reserved}{bban}"), 1)
                self.assert_error(f"BE{reserved}{bban}", "bad_check_digits")

    def test_every_country_length_is_enforced(self) -> None:
        for country, length in IBAN_LENGTHS.items():
            with self.subTest(country=country):
                iban = with_check_digits(country, "1" * (length - 4))
                self.assertTrue(validate_iban(iban)["valid"])
                self.assert_error(iban[:-1], "bad_length")
                self.assert_error(iban + "1", "bad_length")

    def test_mod97_matches_whole_integer_arithmetic(self) -> None:
        for iban in EXAMPLES:
            with self.subTest(iban=iban):
                digits = "".join(str(int(c, 36)) for c in iban[4:] + iban[:4])
                self.assertEqual(mod97(iban), int(digits) % 97)


if __name__ == "__main__":
    unittest.main()
