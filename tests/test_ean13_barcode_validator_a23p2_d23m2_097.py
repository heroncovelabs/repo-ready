import unittest

from repo_ready.ean13_barcode_validator_a23p2_d23m2_097 import (
    BarcodeError,
    complete_code,
    compute_check_digit,
    is_valid,
    normalize_to_ean13,
)


class TestBarcode(unittest.TestCase):
    def test_check_digit_ean(self) -> None:
        self.assertEqual(compute_check_digit("400638133393"), 1)
        self.assertEqual(compute_check_digit("000000000000"), 0)

    def test_check_digit_upc(self) -> None:
        self.assertEqual(compute_check_digit("03600029145"), 2)

    def test_complete(self) -> None:
        self.assertEqual(complete_code("400638133393"), "4006381333931")
        self.assertEqual(complete_code("03600029145"), "036000291452")

    def test_valid(self) -> None:
        self.assertTrue(is_valid("4006381333931"))
        self.assertTrue(is_valid("036000291452"))

    def test_invalid_checksum(self) -> None:
        self.assertFalse(is_valid("4006381333932"))
        self.assertFalse(is_valid("036000291453"))

    def test_bad_input(self) -> None:
        for bad in ["", "123", "40063813339311", "40063813339a1", "４００６３８１３３３９３１", " 4006381333931"]:
            with self.assertRaises(BarcodeError):
                is_valid(bad)
        for bad in ["1234567890", "4006381333931", "40063813339x"]:
            with self.assertRaises(BarcodeError):
                compute_check_digit(bad)
        with self.assertRaises(BarcodeError):
            is_valid(4006381333931)  # type: ignore[arg-type]

    def test_normalize(self) -> None:
        self.assertEqual(normalize_to_ean13("036000291452"), "0036000291452")
        self.assertEqual(normalize_to_ean13("4006381333931"), "4006381333931")
        with self.assertRaises(BarcodeError):
            normalize_to_ean13("036000291453")

    def test_deterministic(self) -> None:
        self.assertEqual(complete_code("590123412345"), complete_code("590123412345"))
        self.assertEqual(complete_code("590123412345"), "5901234123457")


if __name__ == "__main__":
    unittest.main()
