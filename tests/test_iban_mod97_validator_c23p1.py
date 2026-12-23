import unittest

from repo_ready.iban_mod97_validator_c23p1 import (
    COUNTRY_LENGTHS,
    IbanError,
    compute_check_digits,
    is_valid_iban,
    mod97,
    normalize_iban,
    validate_iban,
)

VALID = [
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
    "NL91ABNA0417164300",
    "NO9386011117947",
    "ES9121000418450200051332",
    "CH9300762011623852957",
    "BE68539007547034",
]


class TestIban(unittest.TestCase):
    def test_valid(self) -> None:
        for iban in VALID:
            with self.subTest(iban=iban):
                r = validate_iban(iban)
                self.assertTrue(r.valid, r.reason)
                self.assertEqual(r.reason, "ok")
                self.assertEqual(r.country, iban[:2])

    def test_known_lengths_match_examples(self) -> None:
        for iban in VALID:
            self.assertEqual(COUNTRY_LENGTHS[iban[:2]], len(iban))

    def test_formatting_normalized(self) -> None:
        r = validate_iban("  gb82 west 1234 5698 7654 32 ")
        self.assertTrue(r.valid)
        self.assertEqual(r.iban, "GB82WEST12345698765432")

    def test_deterministic(self) -> None:
        self.assertEqual(validate_iban(VALID[0]), validate_iban(VALID[0]))

    def test_bad_checksum(self) -> None:
        r = validate_iban("GB82WEST12345698765433")
        self.assertFalse(r.valid)
        self.assertEqual(r.reason, "checksum mismatch")

    def test_wrong_length(self) -> None:
        self.assertIn("wrong length", validate_iban("GB82WEST1234569876543").reason)
        self.assertIn("wrong length", validate_iban(VALID[0] + "0").reason)

    def test_unknown_country(self) -> None:
        self.assertEqual(validate_iban("ZZ82WEST12345698765432").reason, "unknown country")

    def test_bad_prefix(self) -> None:
        self.assertFalse(is_valid_iban("1282WEST12345698765432"))
        self.assertFalse(is_valid_iban("GBXXWEST12345698765432"))

    def test_reserved_check_digits(self) -> None:
        self.assertEqual(
            validate_iban("GB00WEST12345698765432").reason, "invalid check digits"
        )

    def test_invalid_characters_and_empty(self) -> None:
        for bad in ["", "   ", "GB82-WEST12345698765432", "GB82WEST1234569876543é"]:
            with self.subTest(bad=bad):
                self.assertFalse(validate_iban(bad).valid)
                self.assertFalse(is_valid_iban(bad))

    def test_non_string_raises(self) -> None:
        for bad in [None, 123, b"GB82", ["GB82"]]:
            with self.subTest(bad=bad):
                with self.assertRaises(IbanError):
                    validate_iban(bad)  # type: ignore[arg-type]
                with self.assertRaises(IbanError):
                    normalize_iban(bad)  # type: ignore[arg-type]

    def test_normalize_errors(self) -> None:
        with self.assertRaises(IbanError):
            normalize_iban("")
        with self.assertRaises(IbanError):
            normalize_iban("GB82_WEST")
        self.assertEqual(normalize_iban(" de89 3704 "), "DE893704")

    def test_mod97(self) -> None:
        self.assertEqual(mod97("WEST12345698765432GB82"), 1)
        self.assertEqual(mod97("A"), 10)
        for bad in ["", "a1", "1-2"]:
            with self.assertRaises(IbanError):
                mod97(bad)
        with self.assertRaises(IbanError):
            mod97(5)  # type: ignore[arg-type]

    def test_compute_check_digits(self) -> None:
        self.assertEqual(compute_check_digits("GB", "WEST12345698765432"), "82")
        self.assertEqual(compute_check_digits("DE", "370400440532013000"), "89")
        self.assertEqual(compute_check_digits("NO", "86011117947"), "93")
        for c, b in [("gb", "X"), ("G", "X"), ("G1", "X"), ("GB", ""), ("GB", "a")]:
            with self.assertRaises(IbanError):
                compute_check_digits(c, b)

    def test_roundtrip_all_countries(self) -> None:
        for country, length in sorted(COUNTRY_LENGTHS.items()):
            bban = ("1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 2)[: length - 4]
            iban = country + compute_check_digits(country, bban) + bban
            with self.subTest(country=country):
                r = validate_iban(iban)
                self.assertTrue(r.valid, r.reason)


if __name__ == "__main__":
    unittest.main()
