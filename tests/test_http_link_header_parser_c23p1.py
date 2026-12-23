"""Tests for the RFC 8288 Link header pagination parser."""

import dataclasses
import unittest

from repo_ready.http_link_header_parser_c23p1 import (
    LinkHeaderError,
    LinkRelation,
    PaginationLinks,
    parse_link_header,
    parse_pagination_links,
)

GITHUB_STYLE = (
    '<https://api.example.com/items?page=3&per_page=50>; rel="next", '
    '<https://api.example.com/items?page=1&per_page=50>; rel="prev", '
    '<https://api.example.com/items?page=9&per_page=50>; rel="last", '
    '<https://api.example.com/items?page=1&per_page=50>; rel="first"'
)


class TestParseLinkHeader(unittest.TestCase):
    def test_single_link(self) -> None:
        self.assertEqual(
            parse_link_header('<https://example.com/?page=2>; rel="next"'),
            (LinkRelation("next", "https://example.com/?page=2"),),
        )

    def test_multiple_links_keep_header_order(self) -> None:
        records = parse_link_header(GITHUB_STYLE)
        self.assertEqual([r.rel for r in records], ["next", "prev", "last", "first"])
        self.assertEqual(records[2].target, "https://api.example.com/items?page=9&per_page=50")

    def test_unquoted_rel_token(self) -> None:
        self.assertEqual(parse_link_header("</p/2>;rel=next"), (LinkRelation("next", "/p/2"),))

    def test_multiple_rel_types_share_target(self) -> None:
        self.assertEqual(
            parse_link_header('</p/9>; rel="next  last"'),
            (LinkRelation("next", "/p/9"), LinkRelation("last", "/p/9")),
        )

    def test_rel_is_case_insensitive_but_extension_uri_kept(self) -> None:
        records = parse_link_header('</a>; rel="NEXT https://Example.com/Rel/Page"')
        self.assertEqual([r.rel for r in records], ["next", "https://Example.com/Rel/Page"])

    def test_only_first_rel_parameter_counts(self) -> None:
        self.assertEqual(parse_link_header("</a>; rel=next; rel=last"), (LinkRelation("next", "/a"),))

    def test_other_params_preserved_in_order_with_lowercase_names(self) -> None:
        (record,) = parse_link_header('</a>; Title="Page \\"2\\", ok"; rel=next; hreflang=en; crossorigin')
        self.assertEqual(record.params, (("title", 'Page "2", ok'), ("hreflang", "en"), ("crossorigin", "")))
        self.assertEqual(record.param("TITLE"), 'Page "2", ok')
        self.assertEqual(record.param("crossorigin"), "")
        self.assertIsNone(record.param("type"))

    def test_param_returns_first_of_duplicates(self) -> None:
        (record,) = parse_link_header("</a>; rel=next; x=1; x=2")
        self.assertEqual(record.param("x"), "1")

    def test_whitespace_around_separators(self) -> None:
        records = parse_link_header(' \t</a> ; rel = "next" ,\t</b>;rel=last \t')
        self.assertEqual(records, (LinkRelation("next", "/a"), LinkRelation("last", "/b")))

    def test_commas_and_semicolons_inside_target_and_quotes(self) -> None:
        records = parse_link_header('</a?x=1,2;3>; rel=next; title="a, b; c", </b>; rel=last')
        self.assertEqual(records[0].target, "/a?x=1,2;3")
        self.assertEqual(records[0].param("title"), "a, b; c")
        self.assertEqual(records[1], LinkRelation("last", "/b"))

    def test_empty_list_elements_skipped(self) -> None:
        records = parse_link_header(", </a>; rel=next, , ,</b>; rel=last,")
        self.assertEqual([r.rel for r in records], ["next", "last"])

    def test_blank_header_yields_nothing(self) -> None:
        self.assertEqual(parse_link_header(""), ())
        self.assertEqual(parse_link_header(" \t "), ())
        self.assertEqual(parse_link_header(" , "), ())

    def test_deterministic(self) -> None:
        self.assertEqual(parse_link_header(GITHUB_STYLE), parse_link_header(GITHUB_STYLE))

    def test_records_are_immutable(self) -> None:
        (record,) = parse_link_header("</a>; rel=next")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.rel = "prev"  # type: ignore[misc]


class TestParseLinkHeaderErrors(unittest.TestCase):
    def assert_invalid(self, header: str, fragment: str) -> None:
        with self.assertRaises(LinkHeaderError) as ctx:
            parse_link_header(header)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LinkHeaderError, ValueError))

    def test_non_string_rejected(self) -> None:
        for value in (None, b"</a>; rel=next", 42, ["</a>; rel=next"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_link_header(value)  # type: ignore[arg-type]

    def test_missing_angle_brackets(self) -> None:
        self.assert_invalid("https://example.com; rel=next", "expected '<'")

    def test_unterminated_target(self) -> None:
        self.assert_invalid("<https://example.com; rel=next", "unterminated URI reference")

    def test_empty_target(self) -> None:
        self.assert_invalid("<>; rel=next", "empty URI reference")

    def test_whitespace_in_target(self) -> None:
        self.assert_invalid("</a b>; rel=next", "invalid character")

    def test_control_character_in_target(self) -> None:
        self.assert_invalid("</a\x00>; rel=next", "invalid character")

    def test_missing_rel(self) -> None:
        self.assert_invalid('</a>; title="x"', "no rel parameter")

    def test_empty_rel(self) -> None:
        self.assert_invalid('</a>; rel=""', "empty rel parameter")
        self.assert_invalid('</a>; rel="  "', "empty rel parameter")

    def test_rel_without_value_is_empty(self) -> None:
        self.assert_invalid("</a>; rel", "empty rel parameter")

    def test_missing_parameter_name(self) -> None:
        self.assert_invalid("</a>; =next", "expected parameter name")
        self.assert_invalid("</a>; rel=next;", "expected parameter name")

    def test_missing_parameter_value(self) -> None:
        self.assert_invalid("</a>; rel=", "expected parameter value")

    def test_unterminated_quoted_string(self) -> None:
        self.assert_invalid('</a>; rel="next', "unterminated quoted-string")
        self.assert_invalid('</a>; rel="next\\', "unterminated quoted-string")

    def test_control_character_in_quoted_string(self) -> None:
        self.assert_invalid('</a>; rel="ne\nxt"', "control character")

    def test_missing_comma_between_links(self) -> None:
        self.assert_invalid("</a>; rel=next </b>; rel=last", "expected ','")

    def test_garbage_after_parameter(self) -> None:
        self.assert_invalid('</a>; rel="next"x', "expected ','")

    def test_error_reports_position(self) -> None:
        self.assert_invalid("</a>; rel=next, oops", "at position 16")


class TestParsePaginationLinks(unittest.TestCase):
    def test_github_style_header(self) -> None:
        links = parse_pagination_links(GITHUB_STYLE)
        self.assertIsInstance(links, PaginationLinks)
        self.assertEqual(links.next, LinkRelation("next", "https://api.example.com/items?page=3&per_page=50"))
        self.assertEqual(links.prev, LinkRelation("prev", "https://api.example.com/items?page=1&per_page=50"))
        self.assertEqual(links.last, LinkRelation("last", "https://api.example.com/items?page=9&per_page=50"))

    def test_missing_relations_are_none(self) -> None:
        self.assertEqual(parse_pagination_links("</p/2>; rel=next"), PaginationLinks(next=LinkRelation("next", "/p/2")))
        self.assertEqual(parse_pagination_links(""), PaginationLinks())

    def test_unrelated_relations_ignored(self) -> None:
        links = parse_pagination_links('</s>; rel=stylesheet, </f>; rel="first", </p/2>; rel=next')
        self.assertEqual(links, PaginationLinks(next=LinkRelation("next", "/p/2")))

    def test_previous_alias(self) -> None:
        links = parse_pagination_links("</p/1>; rel=Previous")
        self.assertEqual(links.prev, LinkRelation("previous", "/p/1"))

    def test_combined_rel_fills_several_fields(self) -> None:
        links = parse_pagination_links('</p/2>; rel="prev"; title="x", </p/3>; rel="next last"')
        self.assertEqual(links.prev, LinkRelation("prev", "/p/2", (("title", "x"),)))
        self.assertEqual(links.next.target if links.next else None, "/p/3")
        self.assertEqual(links.last.target if links.last else None, "/p/3")

    def test_duplicate_with_same_target_keeps_first(self) -> None:
        links = parse_pagination_links('</p/2>; rel=next; title=a, </p/2>; rel=next; title=b')
        self.assertEqual(links.next, LinkRelation("next", "/p/2", (("title", "a"),)))

    def test_conflicting_duplicate_rejected(self) -> None:
        with self.assertRaises(LinkHeaderError) as ctx:
            parse_pagination_links("</p/2>; rel=next, </p/3>; rel=next")
        self.assertIn("conflicting targets for rel='next'", str(ctx.exception))

    def test_prev_and_previous_conflict(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links("</p/1>; rel=prev, </p/0>; rel=previous")

    def test_malformed_header_propagates(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links("</p/2> rel=next")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pagination_links(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
