import unittest

from repo_ready.luhn_digit_codec_s23p1 import (
    append_check_digit,
    is_luhn_valid,
    luhn_check_digit,
)

# Well-known Luhn-valid numbers (test vectors from the Luhn algorithm literature).
VALID_NUMBERS = [
    "0",
    "18",
    "79927398713",
    "4111111111111111",
    "4012888888881881",
    "5555555555554444",
    "378282246310005",
    "6011111111111117",
    "0000000000000000",
    "1234567890123452",
]


class TestLuhnCheckDigit(unittest.TestCase):
    def test_known_check_digits(self) -> None:
        expected = {
            "7992739871": "3",
            "411111111111111": "1",
            "378282246310": "5",
            "1": "8",
            "7": "5",
            "0": "0",
        }
        for payload, check in expected.items():
            with self.subTest(payload=payload):
                self.assertEqual(luhn_check_digit(payload), check)

    def test_empty_payload_gives_zero(self) -> None:
        self.assertEqual(luhn_check_digit(""), "0")

    def test_result_is_single_digit(self) -> None:
        for payload in ("9", "99", "9999999999", "5" * 40):
            with self.subTest(payload=payload):
                result = luhn_check_digit(payload)
                self.assertEqual(len(result), 1)
                self.assertIn(result, "0123456789")

    def test_is_deterministic(self) -> None:
        payload = "40128888888818"
        self.assertEqual(luhn_check_digit(payload), luhn_check_digit(payload))

    def test_appending_check_digit_yields_valid_number(self) -> None:
        for payload in ("1", "18", "7992739871", "411111111111111", "9" * 30):
            with self.subTest(payload=payload):
                self.assertTrue(is_luhn_valid(payload + luhn_check_digit(payload)))

    def test_leading_zeros_do_not_change_check_digit(self) -> None:
        self.assertEqual(luhn_check_digit("0001"), luhn_check_digit("1"))
        self.assertEqual(luhn_check_digit("007"), luhn_check_digit("7"))
        self.assertEqual(luhn_check_digit("0"), "0")

    def test_rejects_non_string(self) -> None:
        for payload in (None, 123, 7.0, b"123", ["1", "2"]):
            with self.subTest(payload=payload):
                with self.assertRaises(TypeError):
                    luhn_check_digit(payload)

    def test_rejects_non_digit_characters(self) -> None:
        for payload in (
            "12a",
            "1 2",
            " 12",
            "12\n",
            "-12",
            "+12",
            "1.2",
            "1,2",
            "1-2",
            "\u0661\u0662",  # Arabic-Indic digits are not ASCII digits
            "\uff11\uff12",  # full-width digits
            "12\x00",
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    luhn_check_digit(payload)


class TestIsLuhnValid(unittest.TestCase):
    def test_known_valid_numbers(self) -> None:
        for number in VALID_NUMBERS:
            with self.subTest(number=number):
                self.assertTrue(is_luhn_valid(number))

    def test_known_invalid_numbers(self) -> None:
        for number in ("1", "2", "79927398710", "4111111111111112", "1234567890123451"):
            with self.subTest(number=number):
                self.assertFalse(is_luhn_valid(number))

    def test_every_single_digit_change_is_detected(self) -> None:
        number = "4111111111111111"
        for index, original in enumerate(number):
            for replacement in "0123456789":
                if replacement == original:
                    continue
                candidate = number[:index] + replacement + number[index + 1 :]
                with self.subTest(candidate=candidate):
                    self.assertFalse(is_luhn_valid(candidate))

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            is_luhn_valid("")

    def test_rejects_non_string(self) -> None:
        for number in (None, 79927398713, 18.0, b"18", ("1", "8")):
            with self.subTest(number=number):
                with self.assertRaises(TypeError):
                    is_luhn_valid(number)

    def test_rejects_non_digit_characters(self) -> None:
        for number in (
            "7992 7398713",
            "7992-7398713",
            "79927398713\n",
            "x79927398713",
            "79927398713.0",
            "\u0661\u0662",
            "\uff11\uff12",
        ):
            with self.subTest(number=number):
                with self.assertRaises(ValueError):
                    is_luhn_valid(number)


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends_expected_digit(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")
        self.assertEqual(append_check_digit("411111111111111"), "4111111111111111")
        self.assertEqual(append_check_digit("0"), "00")
        self.assertEqual(append_check_digit(""), "0")

    def test_result_always_validates(self) -> None:
        for payload in ("", "1", "42", "123456789", "98765432109876"):
            with self.subTest(payload=payload):
                self.assertTrue(is_luhn_valid(append_check_digit(payload)))

    def test_preserves_payload_prefix(self) -> None:
        payload = "0012"
        self.assertTrue(append_check_digit(payload).startswith(payload))
        self.assertEqual(len(append_check_digit(payload)), len(payload) + 1)

    def test_rejects_invalid_payload(self) -> None:
        with self.assertRaises(ValueError):
            append_check_digit("12x")
        with self.assertRaises(TypeError):
            append_check_digit(12)


if __name__ == "__main__":
    unittest.main()
