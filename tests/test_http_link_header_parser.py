import dataclasses
import unittest

from repo_ready.http_link_header_parser import (
    LinkHeaderError,
    LinkRelation,
    PaginationLink,
    PaginationLinks,
    parse_link_header,
    parse_pagination_links,
)

GITHUB_HEADER = (
    '<https://api.example.com/repos?page=3&per_page=50>; rel="next", '
    '<https://api.example.com/repos?page=1&per_page=50>; rel="prev", '
    '<https://api.example.com/repos?page=9&per_page=50>; rel="last", '
    '<https://api.example.com/repos?page=1&per_page=50>; rel="first"'
)


class TestParseLinkHeader(unittest.TestCase):
    def test_single_link(self) -> None:
        self.assertEqual(
            parse_link_header('<https://example.com/a>; rel="next"'),
            (
                LinkRelation(
                    url="https://example.com/a",
                    rels=("next",),
                    params=(("rel", "next"),),
                ),
            ),
        )

    def test_multiple_links_keep_header_order(self) -> None:
        links = parse_link_header(GITHUB_HEADER)
        self.assertEqual(
            [link.rels for link in links],
            [("next",), ("prev",), ("last",), ("first",)],
        )

    def test_empty_and_blank_headers(self) -> None:
        self.assertEqual(parse_link_header(""), ())
        self.assertEqual(parse_link_header(" \t "), ())
        self.assertEqual(parse_link_header(" , ,"), ())

    def test_empty_list_elements_are_skipped(self) -> None:
        links = parse_link_header(',<a>; rel=next, , <b>; rel=last,')
        self.assertEqual([link.url for link in links], ["a", "b"])

    def test_token_and_quoted_values(self) -> None:
        (link,) = parse_link_header('<a>; rel=next; title="Page, two; \\"x\\""')
        self.assertEqual(link.param("rel"), "next")
        self.assertEqual(link.param("title"), 'Page, two; "x"')

    def test_url_may_contain_commas_and_semicolons(self) -> None:
        (link,) = parse_link_header("<https://e.com/a,b;c?q=1,2>; rel=next")
        self.assertEqual(link.url, "https://e.com/a,b;c?q=1,2")

    def test_whitespace_around_separators(self) -> None:
        (link,) = parse_link_header('  <a>\t ;  rel = "next" ;\ttype =\t"text/html"  ')
        self.assertEqual(link.params, (("rel", "next"), ("type", "text/html")))

    def test_multiple_rel_types(self) -> None:
        (link,) = parse_link_header('<a>; rel="  next   last "')
        self.assertEqual(link.rels, ("next", "last"))

    def test_registered_rels_lowercased_extension_rels_verbatim(self) -> None:
        (link,) = parse_link_header('<a>; rel="NEXT https://e.com/Rel/Custom"')
        self.assertEqual(link.rels, ("next", "https://e.com/Rel/Custom"))

    def test_param_names_case_insensitive(self) -> None:
        (link,) = parse_link_header("<a>; REL=next; Title=x")
        self.assertEqual(link.params, (("rel", "next"), ("title", "x")))
        self.assertEqual(link.param("TITLE"), "x")
        self.assertIsNone(link.param("missing"))

    def test_first_occurrence_of_param_wins(self) -> None:
        (link,) = parse_link_header("<a>; rel=next; rel=last; title=a; title=b")
        self.assertEqual(link.rels, ("next",))
        self.assertEqual(link.params, (("rel", "next"), ("title", "a")))

    def test_valueless_param_and_missing_rel(self) -> None:
        (link,) = parse_link_header("<a>; crossorigin; title*=UTF-8'de'n%c3%a4chstes")
        self.assertEqual(link.rels, ())
        self.assertEqual(
            link.params,
            (("crossorigin", ""), ("title*", "UTF-8'de'n%c3%a4chstes")),
        )

    def test_empty_quoted_value_and_empty_uri(self) -> None:
        (link,) = parse_link_header('<>; rel=""')
        self.assertEqual(link.url, "")
        self.assertEqual(link.rels, ())

    def test_records_are_frozen(self) -> None:
        (link,) = parse_link_header("<a>; rel=next")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            link.url = "b"  # type: ignore[misc]

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_link_header(GITHUB_HEADER), parse_link_header(GITHUB_HEADER))


class TestParseLinkHeaderErrors(unittest.TestCase):
    def assert_error(self, header: str, message: str) -> None:
        with self.assertRaises(LinkHeaderError) as ctx:
            parse_link_header(header)
        self.assertIn(message, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (None, b"<a>; rel=next", 3, ["<a>"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_link_header(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LinkHeaderError, ValueError))

    def test_missing_angle_brackets(self) -> None:
        self.assert_error("https://e.com; rel=next", "expected '<' at position 0")

    def test_unterminated_uri(self) -> None:
        self.assert_error("<https://e.com; rel=next", "unterminated URI reference")

    def test_invalid_uri_characters(self) -> None:
        for header in ("<a b>; rel=next", "<a\tb>", "<a<b>", "<a\x00>"):
            with self.subTest(header=header):
                self.assert_error(header, "invalid character in URI reference")

    def test_missing_semicolon_between_params(self) -> None:
        self.assert_error("<a> rel=next", "expected ';' at position 4")

    def test_missing_comma_between_links(self) -> None:
        self.assert_error('<a>; rel="next" <b>; rel=last', "expected ';'")

    def test_garbage_after_link(self) -> None:
        self.assert_error('<a>; rel="next"x', "expected ';' at position 15")

    def test_missing_param_name(self) -> None:
        for header in ("<a>;", "<a>; ; rel=next", "<a>; =next", "<a>;, <b>"):
            with self.subTest(header=header):
                self.assert_error(header, "expected parameter name")

    def test_missing_param_value(self) -> None:
        for header in ("<a>; rel=", "<a>; rel= ; title=x", "<a>; rel=,"):
            with self.subTest(header=header):
                self.assert_error(header, "expected value for parameter 'rel'")

    def test_unterminated_quoted_string(self) -> None:
        for header in ('<a>; rel="next', '<a>; rel="next\\"', '<a>; rel="next\\'):
            with self.subTest(header=header):
                self.assert_error(header, "unterminated quoted string at position 9")


class TestParsePaginationLinks(unittest.TestCase):
    def test_github_style_header(self) -> None:
        self.assertEqual(
            parse_pagination_links(GITHUB_HEADER),
            PaginationLinks(
                next=PaginationLink(
                    rel="next",
                    url="https://api.example.com/repos?page=3&per_page=50",
                    page=3,
                ),
                prev=PaginationLink(
                    rel="prev",
                    url="https://api.example.com/repos?page=1&per_page=50",
                    page=1,
                ),
                last=PaginationLink(
                    rel="last",
                    url="https://api.example.com/repos?page=9&per_page=50",
                    page=9,
                ),
            ),
        )

    def test_empty_header_has_no_links(self) -> None:
        self.assertEqual(parse_pagination_links(""), PaginationLinks())

    def test_partial_links(self) -> None:
        links = parse_pagination_links("<https://e.com/?page=2>; rel=next")
        self.assertEqual(links.next, PaginationLink("next", "https://e.com/?page=2", 2))
        self.assertIsNone(links.prev)
        self.assertIsNone(links.last)

    def test_previous_is_synonym_for_prev(self) -> None:
        links = parse_pagination_links("<p?page=1>; rel=previous")
        self.assertEqual(links.prev, PaginationLink("prev", "p?page=1", 1))

    def test_one_link_with_several_rels(self) -> None:
        links = parse_pagination_links('<x?page=5>; rel="next last"')
        self.assertEqual(links.next, PaginationLink("next", "x?page=5", 5))
        self.assertEqual(links.last, PaginationLink("last", "x?page=5", 5))

    def test_case_insensitive_rels(self) -> None:
        links = parse_pagination_links("<x>; rel=Next, <y>; rel=LAST")
        self.assertEqual(links.next, PaginationLink("next", "x", None))
        self.assertEqual(links.last, PaginationLink("last", "y", None))

    def test_unrelated_rels_are_ignored(self) -> None:
        links = parse_pagination_links(
            '<a>; rel=first, <b>; rel="stylesheet", <c>; title=x, '
            '<https://e.com/rels/next>; rel="https://e.com/rels/next"'
        )
        self.assertEqual(links, PaginationLinks())

    def test_unquoted_uri_value_is_rejected(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links("<a>; rel=https://e.com/rels/next")

    def test_duplicate_identical_rel_is_accepted(self) -> None:
        links = parse_pagination_links("<a?page=2>; rel=next, <a?page=2>; rel=next")
        self.assertEqual(links.next, PaginationLink("next", "a?page=2", 2))

    def test_conflicting_rel_urls_raise(self) -> None:
        for header in (
            "<a?page=2>; rel=next, <a?page=3>; rel=next",
            "<a>; rel=prev, <b>; rel=previous",
        ):
            with self.subTest(header=header):
                with self.assertRaises(LinkHeaderError):
                    parse_pagination_links(header)

    def test_page_number_extraction(self) -> None:
        cases = {
            "https://e.com/items?page=12": 12,
            "https://e.com/items?per_page=5&page=007": 7,
            "/items?page=0": 0,
            "/items?page=2&page=3": 2,
            "/items?page=": None,
            "/items?page=-1": None,
            "/items?page=two": None,
            "/items?page=\N{ARABIC-INDIC DIGIT ONE}": None,
            "/items?pages=4": None,
            "/items/page=4": None,
            "/items?cursor=abc": None,
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                links = parse_pagination_links(f"<{url}>; rel=last")
                self.assertEqual(links.last, PaginationLink("last", url, expected))

    def test_malformed_header_raises(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links("next=https://e.com")

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_pagination_links(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
