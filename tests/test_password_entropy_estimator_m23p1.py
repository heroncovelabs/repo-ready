import dataclasses
import json
import math
import string
import unittest

from repo_ready.password_entropy_estimator_m23p1 import EntropyEstimate, estimate_entropy


class TestCharacterClassPool(unittest.TestCase):
    def test_single_classes(self) -> None:
        cases = {
            "abc": ("lowercase", 26),
            "ABC": ("uppercase", 26),
            "123": ("digits", 10),
            "!?#": ("symbols", 33),
            "éü€": ("other", 100),
        }
        for text, (name, size) in cases.items():
            with self.subTest(text=text):
                result = estimate_entropy(text)
                self.assertEqual(result.character_classes, (name,))
                self.assertEqual(result.pool_size, size)

    def test_all_classes_in_stable_order(self) -> None:
        result = estimate_entropy("é!1Aa")
        self.assertEqual(
            result.character_classes,
            ("lowercase", "uppercase", "digits", "symbols", "other"),
        )
        self.assertEqual(result.pool_size, 26 + 26 + 10 + 33 + 100)

    def test_printable_ascii_without_controls_is_95(self) -> None:
        text = string.ascii_letters + string.digits + string.punctuation + " "
        self.assertEqual(estimate_entropy(text).pool_size, 95)

    def test_interior_space_is_a_symbol(self) -> None:
        result = estimate_entropy("a b")
        self.assertEqual(result.character_classes, ("lowercase", "symbols"))
        self.assertEqual(result.length, 3)

    def test_controls_and_non_ascii_look_alikes_are_other(self) -> None:
        # NUL, interior tab, Arabic-Indic digit, fullwidth letter.
        for char in ("\x00", "\t", "\u0663", "\uff21"):
            with self.subTest(char=ascii(char)):
                result = estimate_entropy(f"a{char}b")
                self.assertEqual(result.character_classes, ("lowercase", "other"))
                self.assertEqual(result.pool_size, 126)


class TestEntropyBits(unittest.TestCase):
    def test_repeated_character_has_zero_shannon_entropy(self) -> None:
        result = estimate_entropy("aaaaaaaa")
        self.assertEqual(result.unique_characters, 1)
        self.assertEqual(result.shannon_bits_per_character, 0.0)
        self.assertEqual(math.copysign(1.0, result.shannon_bits_per_character), 1.0)
        self.assertEqual(result.shannon_entropy_bits, 0.0)
        self.assertAlmostEqual(result.pool_entropy_bits, 8 * math.log2(26))

    def test_uniform_distribution(self) -> None:
        result = estimate_entropy("abcdabcd")
        self.assertEqual(result.length, 8)
        self.assertEqual(result.unique_characters, 4)
        self.assertEqual(result.shannon_bits_per_character, 2.0)
        self.assertEqual(result.shannon_entropy_bits, 16.0)

    def test_skewed_distribution(self) -> None:
        result = estimate_entropy("aaab")
        expected = 0.75 * math.log2(4 / 3) + 0.25 * 2
        self.assertAlmostEqual(result.shannon_bits_per_character, expected)
        self.assertAlmostEqual(result.shannon_entropy_bits, 4 * expected)

    def test_character_order_does_not_change_result(self) -> None:
        self.assertEqual(estimate_entropy("aaaBB1!é"), estimate_entropy("é!1BaBaa"))

    def test_surrounding_whitespace_is_counted(self) -> None:
        self.assertEqual(estimate_entropy("  ab  ").length, 6)

    def test_length_counts_code_points_without_normalizing(self) -> None:
        self.assertEqual(estimate_entropy("\u00e9").length, 1)
        self.assertEqual(estimate_entropy("e\u0301").length, 2)


class TestInputValidation(unittest.TestCase):
    def test_rejects_empty_and_whitespace_only(self) -> None:
        for text in ("", " ", "    ", "\t\n\r", "\u00a0\u2003"):
            with self.subTest(text=ascii(text)), self.assertRaises(ValueError):
                estimate_entropy(text)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1234, b"secret", ["a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                estimate_entropy(value)


class TestEntropyEstimate(unittest.TestCase):
    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(estimate_entropy("ab12").to_dict()))
        self.assertEqual(
            data,
            {
                "length": 4,
                "unique_characters": 4,
                "character_classes": ["lowercase", "digits"],
                "pool_size": 36,
                "shannon_bits_per_character": 2.0,
                "shannon_entropy_bits": 8.0,
                "pool_entropy_bits": 4 * math.log2(36),
            },
        )

    def test_result_is_frozen_and_does_not_retain_input(self) -> None:
        result = estimate_entropy("Zq9!Zq9!")
        self.assertIsInstance(result, EntropyEstimate)
        self.assertNotIn("Zq9!", repr(result))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.pool_size = 0


if __name__ == "__main__":
    unittest.main()
