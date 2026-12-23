import unittest

from repo_ready.luhn_digit_codec_a23p1 import (
    append_check_digit,
    compute_check_digit,
    is_valid,
)


class TestComputeCheckDigit(unittest.TestCase):
    def test_known_vectors(self) -> None:
        cases = {
            "7992739871": "3",
            "411111111111111": "1",
            "37828224631000": "5",
            "0": "0",
            "1": "8",
            "9": "1",
            "00000": "0",
            "12345": "5",
        }
        for payload, expected in cases.items():
            with self.subTest(payload=payload):
                self.assertEqual(compute_check_digit(payload), expected)

    def test_every_single_digit_payload(self) -> None:
        expected = ["0", "8", "6", "4", "2", "9", "7", "5", "3", "1"]
        for digit in range(10):
            with self.subTest(digit=digit):
                self.assertEqual(compute_check_digit(str(digit)), expected[digit])

    def test_leading_zeros_do_not_change_digit(self) -> None:
        self.assertEqual(compute_check_digit("0007992739871"), "3")

    def test_returns_single_digit_string(self) -> None:
        for payload in ("5", "123", "98765432109876543210"):
            with self.subTest(payload=payload):
                result = compute_check_digit(payload)
                self.assertEqual(len(result), 1)
                self.assertIn(result, "0123456789")

    def test_deterministic(self) -> None:
        payload = "31415926535897932384"
        self.assertEqual(compute_check_digit(payload), compute_check_digit(payload))


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends_expected_digit(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")

    def test_round_trip_is_valid(self) -> None:
        for payload in ("0", "42", "123456789", "99999999999999999999"):
            with self.subTest(payload=payload):
                self.assertTrue(is_valid(append_check_digit(payload)))

    def test_only_generated_digit_validates(self) -> None:
        payload = "4992739871"
        check = compute_check_digit(payload)
        for digit in "0123456789":
            with self.subTest(digit=digit):
                self.assertEqual(is_valid(payload + digit), digit == check)


class TestIsValid(unittest.TestCase):
    def test_valid_numbers(self) -> None:
        for number in ("79927398713", "4111111111111111", "378282246310005", "00", "18", "059"):
            with self.subTest(number=number):
                self.assertTrue(is_valid(number))

    def test_invalid_numbers(self) -> None:
        for number in ("79927398710", "4111111111111112", "01", "10", "1234567812345678"):
            with self.subTest(number=number):
                self.assertFalse(is_valid(number))

    def test_detects_single_digit_error(self) -> None:
        number = "79927398713"
        for index in range(len(number)):
            original = int(number[index])
            replacement = str((original + 1) % 10)
            corrupted = number[:index] + replacement + number[index + 1 :]
            with self.subTest(index=index):
                self.assertFalse(is_valid(corrupted))

    def test_detects_adjacent_transposition(self) -> None:
        self.assertTrue(is_valid("79927398713"))
        self.assertFalse(is_valid("97927398713"))


class TestInvalidInput(unittest.TestCase):
    NON_DIGIT_INPUTS = (
        "12a4",
        "1234 5678",
        "1234-5678",
        "-123",
        "+123",
        "12.3",
        " 123",
        "123\n",
        "١٢٣",  # Arabic-Indic digits pass str.isdigit() but are rejected
        "²³",  # superscript digits
        "１２３",  # fullwidth digits
    )

    def test_compute_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    compute_check_digit(value)

    def test_append_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    append_check_digit(value)

    def test_is_valid_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    is_valid(value)

    def test_error_message_reports_character_and_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'x' at index 2"):
            compute_check_digit("12x4")

    def test_empty_payload_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_check_digit("")
        with self.assertRaises(ValueError):
            append_check_digit("")

    def test_too_short_number_rejected(self) -> None:
        for value in ("", "0", "7"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    is_valid(value)

    def test_non_string_rejected(self) -> None:
        for value in (12345, 7.0, None, b"123", ["1", "2"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compute_check_digit(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    append_check_digit(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
