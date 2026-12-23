import unittest

from repo_ready.url_query_canonicalizer_a23p1_d23m2_067 import (
    CanonicalizeError,
    canonicalize_query,
    canonicalize_url,
)


class TestQuery(unittest.TestCase):
    def test_sorts(self) -> None:
        self.assertEqual(canonicalize_query("b=2&a=1&a=0"), "a=0&a=1&b=2")

    def test_leading_question_and_empty_items(self) -> None:
        self.assertEqual(canonicalize_query("?b=1&&a=2&"), "a=2&b=1")
        self.assertEqual(canonicalize_query(""), "")

    def test_percent_normalization(self) -> None:
        self.assertEqual(canonicalize_query("a=%7euser%2f"), "a=~user%2F")
        self.assertEqual(canonicalize_query("a=%41"), "a=A")
        self.assertEqual(canonicalize_query("a=%26"), "a=%26")

    def test_plus_and_unicode(self) -> None:
        self.assertEqual(canonicalize_query("q=a+b"), "q=a%20b")
        self.assertEqual(canonicalize_query("q=é"), "q=%C3%A9")

    def test_no_value_vs_empty_value(self) -> None:
        self.assertEqual(canonicalize_query("a=&a"), "a&a=")
        self.assertEqual(canonicalize_query("k=v=w"), "k=v%3Dw")

    def test_idempotent(self) -> None:
        once = canonicalize_query("z=%2f&y=a+b&y")
        self.assertEqual(canonicalize_query(once), once)

    def test_errors(self) -> None:
        for bad in ("a=%", "a=%G1", "a=%1", "a= b", "a=\n"):
            with self.assertRaises(CanonicalizeError):
                canonicalize_query(bad)
        with self.assertRaises(CanonicalizeError):
            canonicalize_query(None)  # type: ignore[arg-type]


class TestUrl(unittest.TestCase):
    def test_full(self) -> None:
        self.assertEqual(
            canonicalize_url("http://x.io/p?b=2&a=%7e#"), "http://x.io/p?a=~&b=2"
        )

    def test_keeps_fragment(self) -> None:
        self.assertEqual(canonicalize_url("http://x.io/?b=1&a=1#top"), "http://x.io/?a=1&b=1#top")

    def test_empty_query_removed(self) -> None:
        self.assertEqual(canonicalize_url("http://x.io/?#"), "http://x.io/")
        self.assertEqual(canonicalize_url("http://x.io/?&"), "http://x.io/")

    def test_no_query(self) -> None:
        self.assertEqual(canonicalize_url("/path"), "/path")

    def test_errors(self) -> None:
        for bad in ("", "http://x/?a=%zz", "http://x/ ?a=1"):
            with self.assertRaises(CanonicalizeError):
                canonicalize_url(bad)
        with self.assertRaises(CanonicalizeError):
            canonicalize_url(5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
