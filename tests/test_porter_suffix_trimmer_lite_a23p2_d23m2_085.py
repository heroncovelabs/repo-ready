import unittest

from repo_ready.porter_suffix_trimmer_lite_a23p2_d23m2_085 import (
    measure,
    trim_suffix,
    trim_words,
)


class TestTrim(unittest.TestCase):
    def test_plurals(self) -> None:
        for src, want in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("caress", "caress"),
            ("cats", "cat"),
        ]:
            self.assertEqual(trim_suffix(src), want)

    def test_ed_ing(self) -> None:
        for src, want in [
            ("feed", "feed"),
            ("agreed", "agree"),
            ("plastered", "plaster"),
            ("bled", "bled"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflate"),
            ("troubled", "trouble"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("falling", "fall"),
            ("hissing", "hiss"),
            ("filing", "file"),
        ]:
            self.assertEqual(trim_suffix(src), want, src)

    def test_case_and_plain(self) -> None:
        self.assertEqual(trim_suffix("CATS"), "cat")
        self.assertEqual(trim_suffix("dog"), "dog")

    def test_measure(self) -> None:
        self.assertEqual(measure("tr"), 0)
        self.assertEqual(measure("trouble"), 1)
        self.assertEqual(measure("oaten"), 2)

    def test_deterministic(self) -> None:
        self.assertEqual(trim_suffix("running"), trim_suffix("running"))

    def test_trim_words(self) -> None:
        self.assertEqual(trim_words(["cats", "ponies"]), ["cat", "poni"])
        self.assertEqual(trim_words([]), [])

    def test_errors(self) -> None:
        for bad in (None, 3, b"cats"):
            with self.assertRaises(TypeError):
                trim_suffix(bad)  # type: ignore[arg-type]
        for bad in ("", "a b", "cat1", "café"):
            with self.assertRaises(ValueError):
                trim_suffix(bad)
        with self.assertRaises(TypeError):
            trim_words("cats")
        with self.assertRaises(ValueError):
            trim_words(["cats", ""])


if __name__ == "__main__":
    unittest.main()
