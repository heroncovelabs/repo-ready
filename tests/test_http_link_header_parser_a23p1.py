import dataclasses
import unittest

from repo_ready.http_link_header_parser_a23p1 import (
    LinkRelation,
    PaginationLinks,
    parse_link_header,
    parse_pagination_links,
)

GITHUB_STYLE = (
    '<https://api.example.com/items?page=2>; rel="next", '
    '<https://api.example.com/items?page=1>; rel="prev", '
    '<https://api.example.com/items?page=9>; rel="last"'
)


class TestDataclasses(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        link = LinkRelation("/a", ("next",), ())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            link.target = "/b"  # type: ignore[misc]
        links = PaginationLinks()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            links.next_url = "/x"  # type: ignore[misc]

    def test_pagination_defaults_are_none(self) -> None:
        self.assertEqual(PaginationLinks(), PaginationLinks(None, None, None))


class TestParseLinkHeader(unittest.TestCase):
    def test_github_style_header(self) -> None:
        links = parse_link_header(GITHUB_STYLE)
        self.assertEqual(
            links,
            (
                LinkRelation("https://api.example.com/items?page=2", ("next",), ()),
                LinkRelation("https://api.example.com/items?page=1", ("prev",), ()),
                LinkRelation("https://api.example.com/items?page=9", ("last",), ()),
            ),
        )

    def test_empty_and_blank_input(self) -> None:
        for text in ("", "   ", "\t \t"):
            self.assertEqual(parse_link_header(text), ())

    def test_empty_list_elements_are_skipped(self) -> None:
        links = parse_link_header(" , <a>; rel=next,, <b>; rel=last , ,")
        self.assertEqual(
            [link.target for link in links],
            ["a", "b"],
        )

    def test_rel_types_are_split_and_lower_cased(self) -> None:
        (link,) = parse_link_header('<x>; rel="Next  LAST"')
        self.assertEqual(link.rels, ("next", "last"))

    def test_unquoted_rel_value(self) -> None:
        (link,) = parse_link_header("<x>; rel=prev")
        self.assertEqual(link.rels, ("prev",))

    def test_rel_name_is_case_insensitive(self) -> None:
        (link,) = parse_link_header('<x>; REL="next"')
        self.assertEqual(link.rels, ("next",))

    def test_missing_rel_gives_no_relations(self) -> None:
        (link,) = parse_link_header("<x>; title=\"Docs\"")
        self.assertEqual(link.rels, ())
        self.assertEqual(link.params, (("title", "Docs"),))

    def test_empty_rel_value_gives_no_relations(self) -> None:
        (link,) = parse_link_header('<x>; rel=""')
        self.assertEqual(link.rels, ())

    def test_other_params_kept_in_order_with_lower_cased_names(self) -> None:
        (link,) = parse_link_header(
            '<x>; rel="next"; Type="text/html"; title="a \\"b\\""; hreflang'
        )
        self.assertEqual(
            link.params,
            (("type", "text/html"), ("title", 'a "b"'), ("hreflang", "")),
        )

    def test_quoted_string_escapes_and_tab(self) -> None:
        (link,) = parse_link_header('<x>; title="a\tb\\\\c"')
        self.assertEqual(link.params, (("title", "a\tb\\c"),))

    def test_whitespace_around_separators(self) -> None:
        (link,) = parse_link_header('  <x>  ;  rel  =  "next"  ')
        self.assertEqual(link, LinkRelation("x", ("next",), ()))

    def test_target_keeps_inner_characters(self) -> None:
        (link,) = parse_link_header("<https://h/p?q=a,b;c&d=%20>; rel=next")
        self.assertEqual(link.target, "https://h/p?q=a,b;c&d=%20")

    def test_link_without_params(self) -> None:
        (link,) = parse_link_header("</only>")
        self.assertEqual(link, LinkRelation("/only", (), ()))

    def test_deterministic(self) -> None:
        self.assertEqual(parse_link_header(GITHUB_STYLE), parse_link_header(GITHUB_STYLE))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_link_header(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_link_header(b"<x>")  # type: ignore[arg-type]

    def test_malformed_headers_raise_value_error(self) -> None:
        bad = [
            "next",  # no target
            "<x",  # unterminated target
            "<>; rel=next",  # empty target
            "<a b>; rel=next",  # whitespace inside target
            "<a\x01>",  # control character in target
            "<a>; rel=next <b>",  # missing comma
            "<a>;",  # parameter missing name
            "<a>; =next",  # parameter missing name
            '<a>; rel="next',  # unterminated quoted string
            '<a>; title="a\\',  # unterminated quoted pair
            '<a>; title="a\x7fb"',  # control character in quoted string
            "<a>; rel=next; rel=prev",  # duplicate rel
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_link_header(text)

    def test_error_message_has_position_and_no_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_link_header("<secret-token>; rel=next <tail>")
        message = str(ctx.exception)
        self.assertIn("position", message)
        self.assertNotIn("secret-token", message)
        self.assertNotIn("tail", message)


class TestParsePaginationLinks(unittest.TestCase):
    def test_all_three_relations(self) -> None:
        links = parse_pagination_links(GITHUB_STYLE)
        self.assertEqual(
            links,
            PaginationLinks(
                next_url="https://api.example.com/items?page=2",
                prev_url="https://api.example.com/items?page=1",
                last_url="https://api.example.com/items?page=9",
            ),
        )

    def test_missing_relations_are_none(self) -> None:
        links = parse_pagination_links('<https://h/p3>; rel="next"')
        self.assertEqual(links, PaginationLinks("https://h/p3", None, None))

    def test_empty_input_gives_all_none(self) -> None:
        self.assertEqual(parse_pagination_links(""), PaginationLinks())

    def test_unrelated_relations_are_ignored(self) -> None:
        links = parse_pagination_links('<a>; rel="first", <b>; rel="stylesheet"')
        self.assertEqual(links, PaginationLinks())

    def test_first_occurrence_wins(self) -> None:
        links = parse_pagination_links('<a>; rel="next", <b>; rel="next"')
        self.assertEqual(links.next_url, "a")

    def test_multi_relation_link_counts_for_each_type(self) -> None:
        links = parse_pagination_links('<a>; rel="next last"')
        self.assertEqual(links, PaginationLinks("a", None, "a"))

    def test_relation_case_is_ignored(self) -> None:
        links = parse_pagination_links('<a>; rel="PREV"')
        self.assertEqual(links, PaginationLinks(None, "a", None))

    def test_link_without_rel_is_not_pagination(self) -> None:
        self.assertEqual(parse_pagination_links("<a>"), PaginationLinks())

    def test_malformed_header_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_pagination_links('<a>; rel="next')

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pagination_links(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
