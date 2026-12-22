import unittest

from repo_ready.luhn_digit_codec import (
    LuhnError,
    append_check_digit,
    compute_check_digit,
    is_valid,
)

# Well-known Luhn-valid numbers (Wikipedia example and standard test card numbers).
KNOWN_VALID = [
    "79927398713",
    "4111111111111111",
    "4012888888881881",
    "5555555555554444",
    "378282246310005",
    "6011111111111117",
    "18",
    "00",
    "059",
]


class TestComputeCheckDigit(unittest.TestCase):
    def test_wikipedia_example(self) -> None:
        self.assertEqual(compute_check_digit("7992739871"), "3")

    def test_known_numbers(self) -> None:
        for number in KNOWN_VALID:
            with self.subTest(number=number):
                self.assertEqual(compute_check_digit(number[:-1]), number[-1])

    def test_single_digit_payloads(self) -> None:
        expected = {"0": "0", "1": "8", "2": "6", "3": "4", "4": "2",
                    "5": "9", "6": "7", "7": "5", "8": "3", "9": "1"}
        for payload, check in expected.items():
            with self.subTest(payload=payload):
                self.assertEqual(compute_check_digit(payload), check)

    def test_leading_zeros_do_not_change_check_digit(self) -> None:
        self.assertEqual(compute_check_digit("0007992739871"), "3")

    def test_check_digit_zero(self) -> None:
        self.assertEqual(compute_check_digit("19"), "0")
        self.assertEqual(compute_check_digit("0"), "0")

    def test_long_payload(self) -> None:
        payload = "1234567890" * 20
        check = compute_check_digit(payload)
        self.assertTrue(is_valid(payload + check))

    def test_deterministic(self) -> None:
        self.assertEqual(
            [compute_check_digit("4111111111111111"[:-1]) for _ in range(3)],
            ["1", "1", "1"],
        )


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")

    def test_round_trip_is_valid(self) -> None:
        for payload in ["0", "1", "42", "123456789", "999999999999", "1000000000"]:
            with self.subTest(payload=payload):
                self.assertTrue(is_valid(append_check_digit(payload)))

    def test_rejects_invalid_payload(self) -> None:
        with self.assertRaises(LuhnError):
            append_check_digit("12a4")
        with self.assertRaises(TypeError):
            append_check_digit(1234)  # type: ignore[arg-type]


class TestIsValid(unittest.TestCase):
    def test_known_valid(self) -> None:
        for number in KNOWN_VALID:
            with self.subTest(number=number):
                self.assertTrue(is_valid(number))

    def test_wrong_check_digit(self) -> None:
        for wrong in "012456789":
            with self.subTest(check=wrong):
                self.assertFalse(is_valid("7992739871" + wrong))

    def test_detects_single_digit_error(self) -> None:
        number = "4111111111111111"
        for index in range(len(number)):
            for replacement in "0123456789":
                if replacement == number[index]:
                    continue
                corrupted = number[:index] + replacement + number[index + 1:]
                with self.subTest(corrupted=corrupted):
                    self.assertFalse(is_valid(corrupted))

    def test_detects_adjacent_transposition(self) -> None:
        self.assertFalse(is_valid("97927398713"))

    def test_all_zeros_valid(self) -> None:
        self.assertTrue(is_valid("0000000000"))


class TestInvalidInput(unittest.TestCase):
    BAD_STRINGS = [
        "1234 5678",
        "1234-5678",
        "+123",
        "-123",
        "12.3",
        "abc",
        " 123",
        "123\n",
        "٣٤",  # Arabic-Indic digits
        "12²",  # superscript two
        "１２",  # full-width digits
    ]

    def test_compute_rejects_non_digits(self) -> None:
        for value in self.BAD_STRINGS:
            with self.subTest(value=value), self.assertRaises(LuhnError):
                compute_check_digit(value)

    def test_is_valid_rejects_non_digits(self) -> None:
        for value in self.BAD_STRINGS:
            with self.subTest(value=value), self.assertRaises(LuhnError):
                is_valid(value)

    def test_error_reports_offending_character(self) -> None:
        with self.assertRaises(LuhnError) as ctx:
            is_valid("12x4")
        self.assertIn("'x'", str(ctx.exception))
        self.assertIn("index 2", str(ctx.exception))

    def test_empty_payload_rejected(self) -> None:
        with self.assertRaises(LuhnError):
            compute_check_digit("")

    def test_too_short_number_rejected(self) -> None:
        for value in ["", "0"]:
            with self.subTest(value=value), self.assertRaises(LuhnError):
                is_valid(value)

    def test_non_string_rejected(self) -> None:
        for value in [123, 12.0, None, b"123", ["1", "2"], True]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compute_check_digit(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid(value)  # type: ignore[arg-type]

    def test_luhn_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LuhnError, ValueError))


if __name__ == "__main__":
    unittest.main()
