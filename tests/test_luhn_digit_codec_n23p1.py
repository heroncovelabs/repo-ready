import unittest

from repo_ready.luhn_digit_codec_n23p1 import (
    append_check_digit,
    compute_check_digit,
    is_valid,
)

# Well-known Luhn-valid reference numbers (Wikipedia example and public test PANs).
KNOWN_VALID = (
    "79927398713",
    "4111111111111111",
    "5555555555554444",
    "378282246310005",
    "0000000000",
    "18",
)


class TestComputeCheckDigit(unittest.TestCase):
    def test_reference_example(self) -> None:
        self.assertEqual(compute_check_digit("7992739871"), "3")

    def test_known_numbers(self) -> None:
        for number in KNOWN_VALID:
            with self.subTest(number=number):
                self.assertEqual(compute_check_digit(number[:-1]), number[-1])

    def test_single_digit_payloads(self) -> None:
        expected = {
            "0": "0",
            "1": "8",
            "2": "6",
            "3": "4",
            "4": "2",
            "5": "9",
            "6": "7",
            "7": "5",
            "8": "3",
            "9": "1",
        }
        for payload, check in expected.items():
            with self.subTest(payload=payload):
                self.assertEqual(compute_check_digit(payload), check)

    def test_leading_zeros_do_not_change_check_digit(self) -> None:
        self.assertEqual(compute_check_digit("0007992739871"), compute_check_digit("7992739871"))

    def test_returns_single_ascii_digit(self) -> None:
        for payload in ("1", "12", "123456789", "9" * 50):
            with self.subTest(payload=payload):
                check = compute_check_digit(payload)
                self.assertEqual(len(check), 1)
                self.assertIn(check, "0123456789")

    def test_deterministic(self) -> None:
        results = {compute_check_digit("123456789012345") for _ in range(5)}
        self.assertEqual(results, {"2"})


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends_digit(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")

    def test_round_trip_is_valid(self) -> None:
        for payload in ("0", "1", "42", "1234567890", "9" * 30, "100000000000000000000"):
            with self.subTest(payload=payload):
                number = append_check_digit(payload)
                self.assertTrue(number.startswith(payload))
                self.assertEqual(len(number), len(payload) + 1)
                self.assertTrue(is_valid(number))

    def test_only_one_check_digit_validates(self) -> None:
        payload = "7992739871"
        valid = [d for d in "0123456789" if is_valid(payload + d)]
        self.assertEqual(valid, [compute_check_digit(payload)])


class TestIsValid(unittest.TestCase):
    def test_known_valid(self) -> None:
        for number in KNOWN_VALID:
            with self.subTest(number=number):
                self.assertTrue(is_valid(number))

    def test_wrong_check_digit(self) -> None:
        for number in ("79927398710", "79927398719", "4111111111111112", "19"):
            with self.subTest(number=number):
                self.assertFalse(is_valid(number))

    def test_detects_every_single_digit_error(self) -> None:
        number = "79927398713"
        for index, original in enumerate(number):
            for replacement in "0123456789":
                if replacement == original:
                    continue
                mutated = number[:index] + replacement + number[index + 1 :]
                with self.subTest(mutated=mutated):
                    self.assertFalse(is_valid(mutated))

    def test_detects_adjacent_transposition(self) -> None:
        self.assertTrue(is_valid("79927398713"))
        self.assertFalse(is_valid("97927398713"))
        self.assertFalse(is_valid("79927398731"))

    def test_minimum_length_number(self) -> None:
        self.assertTrue(is_valid("00"))
        self.assertTrue(is_valid("26"))
        self.assertFalse(is_valid("27"))

    def test_long_number(self) -> None:
        payload = "1234567890" * 20
        self.assertTrue(is_valid(append_check_digit(payload)))


class TestInvalidInput(unittest.TestCase):
    NON_DIGIT_INPUTS = (
        "12 34",
        " 1234",
        "1234\n",
        "1234-5678",
        "+1234",
        "-1234",
        "12.34",
        "12a4",
        "0x1F",
        "٣٤",  # Arabic-Indic digits
        "12²",  # superscript two
        "１２",  # fullwidth digits
    )

    def test_compute_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-digit character"):
                    compute_check_digit(value)

    def test_append_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    append_check_digit(value)

    def test_is_valid_rejects_non_digits(self) -> None:
        for value in self.NON_DIGIT_INPUTS:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-digit character"):
                    is_valid(value)

    def test_error_reports_offending_character_and_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'a' at index 2"):
            is_valid("12a4")

    def test_empty_payload_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1 digit"):
            compute_check_digit("")
        with self.assertRaises(ValueError):
            append_check_digit("")

    def test_too_short_number_rejected(self) -> None:
        for value in ("", "0", "7"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "at least 2 digit"):
                    is_valid(value)

    def test_non_string_rejected(self) -> None:
        for value in (79927398713, 1.5, None, b"123", ["1", "2"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compute_check_digit(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    append_check_digit(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    is_valid(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
