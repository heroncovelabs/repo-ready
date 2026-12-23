import unittest

from repo_ready.luhn_digit_codec_c23p1 import (
    append_check_digit,
    compute_check_digit,
    is_valid_luhn,
    verify_luhn,
)


class TestComputeCheckDigit(unittest.TestCase):
    def test_known_check_digits(self) -> None:
        self.assertEqual(compute_check_digit("7992739871"), "3")
        self.assertEqual(compute_check_digit("411111111111111"), "1")
        self.assertEqual(compute_check_digit("1"), "8")
        self.assertEqual(compute_check_digit("0"), "0")

    def test_check_digit_is_single_digit_in_all_cases(self) -> None:
        for payload in ("9", "99", "5555", "1234567890"):
            with self.subTest(payload=payload):
                digit = compute_check_digit(payload)
                self.assertEqual(len(digit), 1)
                self.assertIn(digit, "0123456789")

    def test_deterministic(self) -> None:
        self.assertEqual(compute_check_digit("12345"), compute_check_digit("12345"))

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            compute_check_digit("")

    def test_rejects_non_digits(self) -> None:
        for bad in ("12a4", "1 2", "-123", "12.5", "\u0661\u0662"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_check_digit(bad)

    def test_rejects_non_str(self) -> None:
        for bad in (1234, None, ["1", "2"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                compute_check_digit(bad)  # type: ignore[arg-type]


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends_expected_digit(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")
        self.assertEqual(append_check_digit("411111111111111"), "4111111111111111")
        self.assertEqual(append_check_digit("1"), "18")

    def test_appended_number_is_valid(self) -> None:
        for payload in ("1", "42", "100200300", "9876543210"):
            with self.subTest(payload=payload):
                self.assertTrue(is_valid_luhn(append_check_digit(payload)))

    def test_rejects_malformed_payload(self) -> None:
        with self.assertRaises(ValueError):
            append_check_digit("")
        with self.assertRaises(ValueError):
            append_check_digit("12x")


class TestIsValidLuhn(unittest.TestCase):
    def test_valid_numbers(self) -> None:
        for number in ("79927398713", "4111111111111111", "18", "0", "00"):
            with self.subTest(number=number):
                self.assertTrue(is_valid_luhn(number))

    def test_invalid_numbers(self) -> None:
        for number in ("79927398710", "4111111111111112", "19", "1", "5"):
            with self.subTest(number=number):
                self.assertFalse(is_valid_luhn(number))

    def test_single_digit_change_is_detected(self) -> None:
        base = "79927398713"
        for index in range(len(base)):
            for replacement in "0123456789":
                if replacement == base[index]:
                    continue
                candidate = base[:index] + replacement + base[index + 1 :]
                with self.subTest(candidate=candidate):
                    self.assertFalse(is_valid_luhn(candidate))

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            is_valid_luhn("")

    def test_rejects_non_digits(self) -> None:
        for bad in ("7992739871 3", "7992739871-3", "abc", "7992739871\n", "\uff11\uff12"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                is_valid_luhn(bad)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_luhn(79927398713)  # type: ignore[arg-type]


class TestVerifyLuhn(unittest.TestCase):
    def test_matches_is_valid_luhn(self) -> None:
        for number in ("79927398713", "79927398710", "0", "19"):
            with self.subTest(number=number):
                self.assertEqual(verify_luhn(number), is_valid_luhn(number))

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(ValueError):
            verify_luhn("")
        with self.assertRaises(ValueError):
            verify_luhn("4111-1111")
        with self.assertRaises(TypeError):
            verify_luhn(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
