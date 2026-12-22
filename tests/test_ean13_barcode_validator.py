import unittest

from repo_ready.ean13_barcode_validator import (
    complete_ean13,
    complete_upca,
    ean13_check_digit,
    is_valid_ean13,
    is_valid_upca,
    upca_check_digit,
)


class TestEan13CheckDigit(unittest.TestCase):
    def test_known_bodies(self) -> None:
        self.assertEqual(ean13_check_digit("400638133393"), 1)
        self.assertEqual(ean13_check_digit("978030640615"), 7)
        self.assertEqual(ean13_check_digit("590123412345"), 7)

    def test_all_zeros_gives_zero(self) -> None:
        self.assertEqual(ean13_check_digit("000000000000"), 0)

    def test_check_digit_zero_when_sum_is_multiple_of_ten(self) -> None:
        # weighted sum: 1*1 + 3*3 = 10 -> check digit 0.
        self.assertEqual(ean13_check_digit("100000000003"), 0)
        self.assertEqual(ean13_check_digit("000000000010"), 9)

    def test_deterministic(self) -> None:
        results = {ean13_check_digit("123456789012") for _ in range(5)}
        self.assertEqual(results, {ean13_check_digit("123456789012")})

    def test_result_is_single_digit(self) -> None:
        for body in ("999999999999", "123456789999", "000000000001"):
            self.assertIn(ean13_check_digit(body), range(10))

    def test_rejects_non_string(self) -> None:
        for bad in (400638133393, None, b"400638133393", ["4006"]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    ean13_check_digit(bad)  # type: ignore[arg-type]

    def test_rejects_wrong_length(self) -> None:
        for bad in ("", "4006381333", "4006381333930", "40063813339312"):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    ean13_check_digit(bad)

    def test_rejects_non_digits(self) -> None:
        for bad in ("40063813339a", "4006 81333393", "-00638133393", "4006381333９3"):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    ean13_check_digit(bad)


class TestUpcaCheckDigit(unittest.TestCase):
    def test_known_bodies(self) -> None:
        self.assertEqual(upca_check_digit("03600029145"), 2)
        self.assertEqual(upca_check_digit("01234567890"), 5)

    def test_all_zeros_gives_zero(self) -> None:
        self.assertEqual(upca_check_digit("00000000000"), 0)

    def test_matches_ean13_with_leading_zero(self) -> None:
        body = "07700900123"
        self.assertEqual(upca_check_digit(body), ean13_check_digit("0" + body))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            upca_check_digit(3600029145)  # type: ignore[arg-type]

    def test_rejects_wrong_length(self) -> None:
        for bad in ("", "0360002914", "036000291452"):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    upca_check_digit(bad)

    def test_rejects_non_digits(self) -> None:
        with self.assertRaises(ValueError):
            upca_check_digit("0360002914x")


class TestCompleteCodes(unittest.TestCase):
    def test_complete_ean13(self) -> None:
        self.assertEqual(complete_ean13("400638133393"), "4006381333931")
        self.assertEqual(complete_ean13("978030640615"), "9780306406157")

    def test_complete_upca(self) -> None:
        self.assertEqual(complete_upca("03600029145"), "036000291452")
        self.assertEqual(complete_upca("01234567890"), "012345678905")

    def test_completed_codes_validate(self) -> None:
        for body in ("400638133393", "000000000000", "999999999999"):
            with self.subTest(body=body):
                self.assertTrue(is_valid_ean13(complete_ean13(body)))
        for body in ("03600029145", "00000000000", "99999999999"):
            with self.subTest(body=body):
                self.assertTrue(is_valid_upca(complete_upca(body)))

    def test_complete_rejects_invalid_body(self) -> None:
        with self.assertRaises(ValueError):
            complete_ean13("4006381333")
        with self.assertRaises(TypeError):
            complete_upca(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            complete_upca("0360002914a")


class TestIsValidEan13(unittest.TestCase):
    def test_valid_codes(self) -> None:
        self.assertTrue(is_valid_ean13("4006381333931"))
        self.assertTrue(is_valid_ean13("9780306406157"))
        self.assertTrue(is_valid_ean13("0000000000000"))

    def test_wrong_check_digit_is_invalid(self) -> None:
        self.assertFalse(is_valid_ean13("4006381333932"))
        self.assertFalse(is_valid_ean13("4006381333930"))

    def test_every_wrong_check_digit_is_rejected(self) -> None:
        correct = ean13_check_digit("400638133393")
        for digit in range(10):
            if digit == correct:
                continue
            with self.subTest(digit=digit):
                self.assertFalse(is_valid_ean13("400638133393" + str(digit)))

    def test_wrong_length_is_invalid(self) -> None:
        for bad in ("", "400638133393", "40063813339310", "4006381333931 "):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_ean13(bad))

    def test_non_digit_characters_are_invalid(self) -> None:
        for bad in ("400638133393X", "4006-81333931", " 4006381333931", "４006381333931"):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_ean13(bad))

    def test_non_string_is_invalid(self) -> None:
        for bad in (4006381333931, None, b"4006381333931", ["4006381333931"]):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_ean13(bad))

    def test_upca_is_not_ean13(self) -> None:
        # 12-digit UPC-A codes are never valid as EAN-13.
        self.assertFalse(is_valid_ean13("036000291452"))


class TestIsValidUpca(unittest.TestCase):
    def test_valid_codes(self) -> None:
        self.assertTrue(is_valid_upca("036000291452"))
        self.assertTrue(is_valid_upca("012345678905"))
        self.assertTrue(is_valid_upca("000000000000"))

    def test_wrong_check_digit_is_invalid(self) -> None:
        self.assertFalse(is_valid_upca("036000291453"))
        self.assertFalse(is_valid_upca("012345678900"))

    def test_every_wrong_check_digit_is_rejected(self) -> None:
        correct = upca_check_digit("03600029145")
        for digit in range(10):
            if digit == correct:
                continue
            with self.subTest(digit=digit):
                self.assertFalse(is_valid_upca("03600029145" + str(digit)))

    def test_wrong_length_is_invalid(self) -> None:
        for bad in ("", "03600029145", "0360002914521", "036000291452 "):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_upca(bad))

    def test_non_digit_characters_are_invalid(self) -> None:
        for bad in ("03600029145X", "0360-0291452", "０36000291452"):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_upca(bad))

    def test_non_string_is_invalid(self) -> None:
        for bad in (36000291452, None, b"036000291452", ("036000291452",)):
            with self.subTest(value=bad):
                self.assertFalse(is_valid_upca(bad))

    def test_ean13_with_leading_zero_is_upca_equivalent(self) -> None:
        self.assertTrue(is_valid_ean13("0" + "036000291452"))
        self.assertTrue(is_valid_upca("036000291452"))


if __name__ == "__main__":
    unittest.main()
