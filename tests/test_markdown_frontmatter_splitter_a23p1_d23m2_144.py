import unittest

from repo_ready.markdown_frontmatter_splitter_a23p1_d23m2_144 import (
    FrontmatterError,
    UnclosedFrontmatterError,
    has_frontmatter,
    split_frontmatter,
)


class TestSplit(unittest.TestCase):
    def test_basic(self) -> None:
        r = split_frontmatter("---\ntitle: x\n---\n# Hi\n")
        self.assertTrue(r.has_frontmatter)
        self.assertEqual(r.frontmatter, "title: x\n")
        self.assertEqual(r.body, "# Hi\n")

    def test_missing(self) -> None:
        r = split_frontmatter("# Hi\n---\na\n---\n")
        self.assertFalse(r.has_frontmatter)
        self.assertEqual(r.body, "# Hi\n---\na\n---\n")

    def test_empty_text(self) -> None:
        r = split_frontmatter("")
        self.assertFalse(r.has_frontmatter)
        self.assertEqual(r.body, "")

    def test_empty_block(self) -> None:
        r = split_frontmatter("---\n---\nbody")
        self.assertTrue(r.has_frontmatter)
        self.assertEqual(r.frontmatter, "")
        self.assertEqual(r.body, "body")

    def test_unclosed(self) -> None:
        with self.assertRaises(UnclosedFrontmatterError):
            split_frontmatter("---\na: 1\n")
        with self.assertRaises(FrontmatterError):
            split_frontmatter("---")

    def test_crlf_and_bom(self) -> None:
        r = split_frontmatter("\ufeff---\r\na: 1\r\n---\r\nbody\r\n")
        self.assertEqual(r.frontmatter, "a: 1\r\n")
        self.assertEqual(r.body, "body\r\n")

    def test_near_miss_fences(self) -> None:
        self.assertFalse(split_frontmatter("----\na\n---\n").has_frontmatter)
        self.assertFalse(split_frontmatter("\n---\na\n---\n").has_frontmatter)
        r = split_frontmatter("---\na: ---\n----\n---\n")
        self.assertEqual(r.frontmatter, "a: ---\n----\n")

    def test_only_first_close_used(self) -> None:
        r = split_frontmatter("---\na\n---\nb\n---\nc\n")
        self.assertEqual(r.body, "b\n---\nc\n")

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            split_frontmatter(None)  # type: ignore[arg-type]

    def test_has_frontmatter(self) -> None:
        self.assertTrue(has_frontmatter("---\n---\n"))
        self.assertFalse(has_frontmatter("x"))
        with self.assertRaises(UnclosedFrontmatterError):
            has_frontmatter("---\nx")

    def test_deterministic(self) -> None:
        t = "---\na: 1\n---\nb"
        self.assertEqual(split_frontmatter(t), split_frontmatter(t))


if __name__ == "__main__":
    unittest.main()
