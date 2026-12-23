import unittest

from repo_ready.porter_suffix_trimmer_lite_c23p1 import trim_suffix, trim_words


class TestTrimSuffix(unittest.TestCase):
    def test_plurals(self) -> None:
        cases = {
            "caresses": "caress",
            "ponies": "poni",
            "ties": "ti",
            "caress": "caress",
            "cats": "cat",
            "gas": "ga",
            "sss": "sss",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(trim_suffix(word), expected)

    def test_inflections(self) -> None:
        cases = {
            "feed": "feed",
            "agreed": "agree",
            "plastered": "plaster",
            "bled": "bled",
            "motoring": "motor",
            "sing": "sing",
            "conflated": "conflate",
            "troubled": "trouble",
            "sized": "size",
            "hopping": "hop",
            "falling": "fall",
            "hissing": "hiss",
            "fizzed": "fizz",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(trim_suffix(word), expected)

    def test_short_and_case(self) -> None:
        self.assertEqual(trim_suffix("Is"), "is")
        self.assertEqual(trim_suffix("a"), "a")
        self.assertEqual(trim_suffix("CATS"), "cat")

    def test_deterministic(self) -> None:
        self.assertEqual(trim_suffix("running"), trim_suffix("running"))

    def test_trim_words(self) -> None:
        self.assertEqual(trim_words(["cats", "ponies"]), ["cat", "poni"])
        self.assertEqual(trim_words([]), [])

    def test_errors(self) -> None:
        for bad in ("", "two words", "abc1", "caf\u00e9", "a-b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trim_suffix(bad)
        for bad in (None, 3, b"cats"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                trim_suffix(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            trim_words("cats")
        with self.assertRaises(ValueError):
            trim_words(["cats", ""])


if __name__ == "__main__":
    unittest.main()
