import unittest

from repo_ready.luhn_digit_codec_a23p2 import (
    append_check_digit,
    compute_check_digit,
    is_luhn_valid,
    luhn_checksum,
)


class TestLuhnChecksum(unittest.TestCase):
    def test_known_sums(self) -> None:
        # 7 9 9 2 7 3 9 8 7 1 3: doubled digits 3,4,7,8,9 plus undoubled others.
        self.assertEqual(luhn_checksum("79927398713"), 70)
        self.assertEqual(luhn_checksum("0"), 0)
        self.assertEqual(luhn_checksum("18"), 10)
        self.assertEqual(luhn_checksum("19"), 11)

    def test_doubling_above_nine_subtracts_nine(self) -> None:
        # "59": 9 undoubled, 5 doubled -> 10 -> 1; total 10.
        self.assertEqual(luhn_checksum("59"), 10)
        # "89": 9 + (8*2=16 -> 7) = 16
        self.assertEqual(luhn_checksum("89"), 16)

    def test_leading_zeros_count(self) -> None:
        self.assertEqual(luhn_checksum("0018"), luhn_checksum("18"))


class TestIsLuhnValid(unittest.TestCase):
    def test_valid_numbers(self) -> None:
        for number in (
            "0",
            "00",
            "18",
            "79927398713",
            "1234567812345670",
            "4111111111111111",
            "378282246310005",
        ):
            with self.subTest(number=number):
                self.assertTrue(is_luhn_valid(number))

    def test_invalid_numbers(self) -> None:
        for number in ("1", "19", "79927398710", "1234567812345678", "4111111111111112"):
            with self.subTest(number=number):
                self.assertFalse(is_luhn_valid(number))

    def test_single_digit_boundaries(self) -> None:
        self.assertTrue(is_luhn_valid("0"))
        for digit in "123456789":
            with self.subTest(digit=digit):
                self.assertFalse(is_luhn_valid(digit))


class TestComputeCheckDigit(unittest.TestCase):
    def test_known_check_digits(self) -> None:
        self.assertEqual(compute_check_digit("7992739871"), "3")
        self.assertEqual(compute_check_digit("123456781234567"), "0")
        self.assertEqual(compute_check_digit("7"), "5")
        self.assertEqual(compute_check_digit("1"), "8")

    def test_zero_payload_gives_zero(self) -> None:
        self.assertEqual(compute_check_digit("0"), "0")
        self.assertEqual(compute_check_digit("000"), "0")

    def test_check_digit_is_single_digit_in_range(self) -> None:
        for payload in ("9", "99", "12345", "5555555555"):
            with self.subTest(payload=payload):
                digit = compute_check_digit(payload)
                self.assertEqual(len(digit), 1)
                self.assertIn(digit, "0123456789")


class TestAppendCheckDigit(unittest.TestCase):
    def test_appends_expected_digit(self) -> None:
        self.assertEqual(append_check_digit("7992739871"), "79927398713")
        self.assertEqual(append_check_digit("123456781234567"), "1234567812345670")
        self.assertEqual(append_check_digit("7"), "75")

    def test_generated_numbers_verify(self) -> None:
        for payload in ("1", "42", "100", "4111111111111111"[:-1], "9" * 25):
            with self.subTest(payload=payload):
                full = append_check_digit(payload)
                self.assertTrue(is_luhn_valid(full))
                self.assertEqual(full[:-1], payload)

    def test_changing_any_single_digit_breaks_validity(self) -> None:
        full = append_check_digit("79927398")
        for index, ch in enumerate(full):
            for replacement in "0123456789":
                if replacement == ch:
                    continue
                mutated = full[:index] + replacement + full[index + 1 :]
                with self.subTest(mutated=mutated):
                    self.assertFalse(is_luhn_valid(mutated))


class TestInvalidInput(unittest.TestCase):
    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            luhn_checksum("")
        with self.assertRaises(ValueError):
            is_luhn_valid("")
        with self.assertRaises(ValueError):
            compute_check_digit("")
        with self.assertRaises(ValueError):
            append_check_digit("")

    def test_non_digit_characters_rejected(self) -> None:
        for bad in ("12a4", " 18", "18 ", "1-8", "+18", "1.8", "٣٣", "١٢"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    is_luhn_valid(bad)
                with self.assertRaises(ValueError):
                    luhn_checksum(bad)
                with self.assertRaises(ValueError):
                    compute_check_digit(bad)
                with self.assertRaises(ValueError):
                    append_check_digit(bad)

    def test_non_string_rejected(self) -> None:
        for bad in (18, None, ["1", "8"], b"18"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    is_luhn_valid(bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    compute_check_digit(bad)  # type: ignore[arg-type]

    def test_error_message_names_field(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload"):
            compute_check_digit("x")
        with self.assertRaisesRegex(ValueError, "number"):
            is_luhn_valid("")


if __name__ == "__main__":
    unittest.main()
