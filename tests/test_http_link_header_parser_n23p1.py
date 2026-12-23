import dataclasses
import unittest

from repo_ready.http_link_header_parser_n23p1 import (
    LinkHeaderError,
    LinkRelation,
    PaginationLinks,
    parse_link_header,
    parse_pagination_links,
)

GITHUB_STYLE = (
    '<https://api.example.com/items?page=2&per_page=30>; rel="next", '
    '<https://api.example.com/items?page=1&per_page=30>; rel="prev", '
    '<https://api.example.com/items?page=9&per_page=30>; rel="last"'
)


class TestParseLinkHeaderHappyPath(unittest.TestCase):
    def test_github_style_pagination_header(self) -> None:
        self.assertEqual(
            parse_link_header(GITHUB_STYLE),
            (
                LinkRelation("next", "https://api.example.com/items?page=2&per_page=30"),
                LinkRelation("prev", "https://api.example.com/items?page=1&per_page=30"),
                LinkRelation("last", "https://api.example.com/items?page=9&per_page=30"),
            ),
        )

    def test_unquoted_rel_value_is_accepted(self) -> None:
        self.assertEqual(
            parse_link_header("<https://x.test/p2>; rel=next"),
            (LinkRelation("next", "https://x.test/p2"),),
        )

    def test_single_link_without_spaces(self) -> None:
        self.assertEqual(
            parse_link_header("<https://x.test/p2>;rel=next"),
            (LinkRelation("next", "https://x.test/p2"),),
        )

    def test_relation_types_are_lowercased(self) -> None:
        relations = parse_link_header('<https://x.test/a>; rel="NeXt"')
        self.assertEqual(relations[0].rel, "next")

    def test_parameter_names_are_lowercased(self) -> None:
        relations = parse_link_header('<https://x.test/a>; REL="next"; Title="Page"')
        self.assertEqual(relations[0].params, (("title", "Page"),))

    def test_rel_parameter_name_is_case_insensitive(self) -> None:
        relations = parse_link_header("<https://x.test/a>; Rel=last")
        self.assertEqual(relations, (LinkRelation("last", "https://x.test/a"),))

    def test_multiple_rel_types_in_one_value_expand_to_records(self) -> None:
        relations = parse_link_header('<https://x.test/a>; rel="next last"')
        self.assertEqual(
            relations,
            (
                LinkRelation("next", "https://x.test/a"),
                LinkRelation("last", "https://x.test/a"),
            ),
        )

    def test_extra_whitespace_around_separators_is_ignored(self) -> None:
        header = '  <https://x.test/a>  ;   rel = "next"  ,\t<https://x.test/b>\t;rel=last  '
        self.assertEqual(
            parse_link_header(header),
            (
                LinkRelation("next", "https://x.test/a"),
                LinkRelation("last", "https://x.test/b"),
            ),
        )

    def test_other_parameters_are_preserved_in_order(self) -> None:
        relations = parse_link_header(
            '<https://x.test/a>; rel="next"; type="application/json"; title=page'
        )
        self.assertEqual(
            relations[0].params,
            (("type", "application/json"), ("title", "page")),
        )

    def test_parameter_without_value_becomes_empty_string(self) -> None:
        relations = parse_link_header('<https://x.test/a>; rel="next"; anchor')
        self.assertEqual(relations[0].params, (("anchor", ""),))

    def test_quoted_string_escapes_are_unescaped(self) -> None:
        relations = parse_link_header(
            r'<https://x.test/a>; rel="next"; title="say \"hi\" \\ bye"'
        )
        self.assertEqual(relations[0].params, (("title", 'say "hi" \\ bye'),))

    def test_quoted_string_may_contain_commas_and_semicolons(self) -> None:
        relations = parse_link_header(
            '<https://x.test/a>; rel="next"; title="a, b; c"'
        )
        self.assertEqual(relations[0].params, (("title", "a, b; c"),))
        self.assertEqual(len(relations), 1)

    def test_uri_is_returned_exactly_as_written(self) -> None:
        raw = "/relative/path?q=a%20b&x=%2F#frag"
        relations = parse_link_header(f"<{raw}>; rel=next")
        self.assertEqual(relations[0].uri, raw)

    def test_link_target_may_contain_semicolons_and_commas(self) -> None:
        relations = parse_link_header("<https://x.test/a;b,c>; rel=next")
        self.assertEqual(relations[0].uri, "https://x.test/a;b,c")

    def test_empty_list_elements_are_ignored(self) -> None:
        self.assertEqual(
            parse_link_header(',, <https://x.test/a>; rel=next ,,'),
            (LinkRelation("next", "https://x.test/a"),),
        )

    def test_order_of_records_follows_header(self) -> None:
        relations = parse_link_header(
            '<https://x.test/c>; rel=last, <https://x.test/a>; rel=next'
        )
        self.assertEqual([r.rel for r in relations], ["last", "next"])

    def test_unregistered_relation_types_are_kept(self) -> None:
        relations = parse_link_header('<https://x.test/a>; rel="first"')
        self.assertEqual(relations, (LinkRelation("first", "https://x.test/a"),))

    def test_empty_string_yields_no_relations(self) -> None:
        self.assertEqual(parse_link_header(""), ())

    def test_whitespace_only_yields_no_relations(self) -> None:
        self.assertEqual(parse_link_header("  \t "), ())

    def test_commas_only_yields_no_relations(self) -> None:
        self.assertEqual(parse_link_header(", ,"), ())

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_link_header(GITHUB_STYLE), parse_link_header(GITHUB_STYLE))

    def test_records_are_immutable(self) -> None:
        relation = parse_link_header("<https://x.test/a>; rel=next")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            relation.rel = "prev"  # type: ignore[misc]

    def test_params_default_is_empty(self) -> None:
        self.assertEqual(LinkRelation("next", "https://x.test/a").params, ())


class TestParseLinkHeaderErrors(unittest.TestCase):
    def assertRejects(self, header: object) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_link_header(header)  # type: ignore[arg-type]

    def test_non_string_input_is_rejected(self) -> None:
        self.assertRejects(None)
        self.assertRejects(b"<https://x.test/a>; rel=next")
        self.assertRejects(["<https://x.test/a>; rel=next"])

    def test_missing_angle_bracket_is_rejected(self) -> None:
        self.assertRejects("https://x.test/a; rel=next")

    def test_unterminated_target_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a; rel=next")

    def test_empty_target_is_rejected(self) -> None:
        self.assertRejects("<>; rel=next")

    def test_whitespace_inside_target_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a b>; rel=next")

    def test_control_character_inside_target_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a\x01>; rel=next")

    def test_missing_rel_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a>; title=page")

    def test_link_without_parameters_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a>")

    def test_empty_rel_value_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel=""')

    def test_whitespace_only_rel_value_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel="   "')

    def test_duplicate_rel_parameter_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel=next; rel=last')

    def test_missing_parameter_name_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; ; rel=next')

    def test_parameter_name_with_invalid_character_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; re@l=next')

    def test_missing_value_after_equals_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a>; rel=")

    def test_unquoted_value_with_invalid_character_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a>; rel=next value")

    def test_unterminated_quoted_string_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel="next')

    def test_trailing_backslash_in_quoted_string_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel="next\\')

    def test_control_character_in_quoted_string_is_rejected(self) -> None:
        self.assertRejects('<https://x.test/a>; rel="next\x07"')

    def test_garbage_between_link_values_is_rejected(self) -> None:
        self.assertRejects("<https://x.test/a>; rel=next junk <https://x.test/b>; rel=last")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LinkHeaderError, ValueError))


class TestParsePaginationLinks(unittest.TestCase):
    def test_full_set_of_pagination_links(self) -> None:
        self.assertEqual(
            parse_pagination_links(GITHUB_STYLE),
            PaginationLinks(
                next_uri="https://api.example.com/items?page=2&per_page=30",
                prev_uri="https://api.example.com/items?page=1&per_page=30",
                last_uri="https://api.example.com/items?page=9&per_page=30",
            ),
        )

    def test_missing_relations_are_none(self) -> None:
        self.assertEqual(
            parse_pagination_links('<https://x.test/p2>; rel="next"'),
            PaginationLinks(next_uri="https://x.test/p2"),
        )

    def test_empty_header_gives_all_none(self) -> None:
        self.assertEqual(parse_pagination_links(""), PaginationLinks())

    def test_unrelated_relations_are_ignored(self) -> None:
        self.assertEqual(
            parse_pagination_links('<https://x.test/a>; rel="first"'),
            PaginationLinks(),
        )

    def test_previous_is_an_alias_of_prev(self) -> None:
        self.assertEqual(
            parse_pagination_links('<https://x.test/p1>; rel="previous"').prev_uri,
            "https://x.test/p1",
        )

    def test_prev_and_previous_with_same_target_agree(self) -> None:
        result = parse_pagination_links(
            '<https://x.test/p1>; rel="prev", <https://x.test/p1>; rel="previous"'
        )
        self.assertEqual(result.prev_uri, "https://x.test/p1")

    def test_prev_and_previous_with_different_targets_are_ambiguous(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links(
                '<https://x.test/p1>; rel="prev", <https://x.test/p0>; rel="previous"'
            )

    def test_repeated_identical_relation_is_allowed(self) -> None:
        result = parse_pagination_links(
            '<https://x.test/p2>; rel="next", <https://x.test/p2>; rel="next"'
        )
        self.assertEqual(result.next_uri, "https://x.test/p2")

    def test_conflicting_next_relations_are_ambiguous(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links(
                '<https://x.test/p2>; rel="next", <https://x.test/p3>; rel="next"'
            )

    def test_multi_valued_rel_contributes_to_pagination(self) -> None:
        result = parse_pagination_links('<https://x.test/z>; rel="next last"')
        self.assertEqual(result.next_uri, "https://x.test/z")
        self.assertEqual(result.last_uri, "https://x.test/z")

    def test_relation_names_are_case_insensitive(self) -> None:
        result = parse_pagination_links('<https://x.test/z>; REL="LAST"')
        self.assertEqual(result.last_uri, "https://x.test/z")

    def test_malformed_header_is_rejected(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links('<https://x.test/z>; rel="next')

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links(None)  # type: ignore[arg-type]

    def test_result_is_deterministic_and_immutable(self) -> None:
        first = parse_pagination_links(GITHUB_STYLE)
        self.assertEqual(first, parse_pagination_links(GITHUB_STYLE))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.next_uri = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
