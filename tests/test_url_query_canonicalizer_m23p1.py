import unittest

from repo_ready.url_query_canonicalizer_m23p1 import canonicalize_query, canonicalize_url


class TestSorting(unittest.TestCase):
    def test_sorts_by_name_then_value(self) -> None:
        self.assertEqual(canonicalize_query("b=2&a=2&c=0&a=1"), "a=1&a=2&b=2&c=0")

    def test_name_sorts_before_longer_name(self) -> None:
        self.assertEqual(canonicalize_query("a1=x&a=y"), "a=y&a1=x")

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(canonicalize_query("x=1&y=2&x=0"), canonicalize_query("y=2&x=0&x=1"))

    def test_repeated_parameters_are_kept(self) -> None:
        self.assertEqual(canonicalize_query("a=1&a=1"), "a=1&a=1")

    def test_missing_and_empty_values_stay_distinct(self) -> None:
        self.assertEqual(canonicalize_query("a=1&a=&a"), "a&a=&a=1")

    def test_only_first_equals_splits(self) -> None:
        self.assertEqual(canonicalize_query("b=x=y&=v&="), "=&=v&b=x=y")

    def test_empty_parameters_are_dropped(self) -> None:
        self.assertEqual(canonicalize_query("&&b&&a&"), "a&b")
        self.assertEqual(canonicalize_query("&&"), "")

    def test_sorts_after_normalizing(self) -> None:
        self.assertEqual(canonicalize_query("b=1&%61=2"), "a=2&b=1")


class TestPercentEncoding(unittest.TestCase):
    def test_unreserved_escapes_are_decoded(self) -> None:
        self.assertEqual(canonicalize_query("%41%7a=%30%2D%2e%5F%7E"), "Az=0-._~")

    def test_other_escapes_are_uppercased(self) -> None:
        self.assertEqual(canonicalize_query("a=%2f%c3%a9%00"), "a=%2F%C3%A9%00")

    def test_reserved_escapes_are_not_decoded(self) -> None:
        self.assertEqual(canonicalize_query("a=%26%3d%23%2B"), "a=%26%3D%23%2B")

    def test_plus_and_encoded_space_stay_distinct(self) -> None:
        self.assertEqual(canonicalize_query("a=x+y&b=x%20y"), "a=x+y&b=x%20y")

    def test_allowed_literals_are_kept(self) -> None:
        self.assertEqual(canonicalize_query("a=!$'()*+,;:@/?"), "a=!$'()*+,;:@/?")

    def test_disallowed_characters_are_encoded(self) -> None:
        self.assertEqual(
            canonicalize_query('a= "<>[]#\n'),
            "a=%20%22%3C%3E%5B%5D%23%0A",
        )

    def test_non_ascii_is_encoded_as_utf8(self) -> None:
        self.assertEqual(canonicalize_query("é=€😀"), "%C3%A9=%E2%82%AC%F0%9F%98%80")

    def test_invalid_escapes_encode_the_percent_sign(self) -> None:
        self.assertEqual(canonicalize_query("a=%&b=%4&c=%zz"), "a=%25&b=%254&c=%25zz")

    def test_no_double_decoding(self) -> None:
        self.assertEqual(canonicalize_query("a=%2541&b=%%41"), "a=%2541&b=%25A")

    def test_lone_surrogate_is_rejected(self) -> None:
        with self.assertRaises(UnicodeEncodeError):
            canonicalize_query("a=\ud800")


class TestCanonicalizeUrl(unittest.TestCase):
    def assert_cases(self, cases: dict[str, str]) -> None:
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(canonicalize_url(url), expected)

    def test_query_is_canonicalized(self) -> None:
        self.assert_cases(
            {
                "https://example.com/p?b=2&a=1": "https://example.com/p?a=1&b=2",
                "/p?b&a#top": "/p?a&b#top",
                "?b&a": "?a&b",
            }
        )

    def test_empty_query_and_fragment_are_stripped(self) -> None:
        self.assert_cases(
            {
                "https://example.com/p#": "https://example.com/p",
                "https://example.com/p?": "https://example.com/p",
                "https://example.com/p?&#": "https://example.com/p",
                "https://example.com/p?a=1#": "https://example.com/p?a=1",
                "#": "",
                "": "",
            }
        )

    def test_non_empty_fragment_is_verbatim(self) -> None:
        self.assert_cases(
            {
                "/p#b?d=1&c=%7e": "/p#b?d=1&c=%7e",
                "/p?b&a##": "/p?a&b##",
            }
        )

    def test_rest_of_url_is_verbatim(self) -> None:
        url = "HTTP://User@EXAMPLE.com:80/a/../%7ex y;v=1"
        self.assert_cases({url: url, f"{url}?b&a": f"{url}?a&b"})

    def test_is_idempotent(self) -> None:
        url = "https://example.com/?z=%%41&é=a b&&%2f=%7E&q#frag"
        once = canonicalize_url(url)
        self.assertEqual(once, "https://example.com/?%2F=~&%C3%A9=a%20b&q&z=%25A#frag")
        self.assertEqual(canonicalize_url(once), once)


class TestInputTypes(unittest.TestCase):
    def test_non_string_input_is_rejected(self) -> None:
        for function in (canonicalize_query, canonicalize_url):
            for value in (None, b"a=1", 1):
                with self.subTest(function=function.__name__, value=value):
                    with self.assertRaises(TypeError):
                        function(value)


if __name__ == "__main__":
    unittest.main()
