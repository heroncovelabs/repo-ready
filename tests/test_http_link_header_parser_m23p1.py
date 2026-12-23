import unittest

from repo_ready.http_link_header_parser_m23p1 import (
    LinkHeaderError,
    LinkRelation,
    PaginationLinks,
    parse_link_header,
    parse_pagination_links,
)

FULL = (
    '<https://api.x/items?page=2>; rel="next", '
    '<https://api.x/items?page=1>; rel="prev", '
    '<https://api.x/items?page=9>; rel="last"'
)


class TestParse(unittest.TestCase):
    def test_full(self) -> None:
        recs = parse_link_header(FULL)
        self.assertEqual([r.rel for r in recs], ["next", "prev", "last"])
        self.assertEqual(recs[0].url, "https://api.x/items?page=2")

    def test_deterministic(self) -> None:
        self.assertEqual(parse_link_header(FULL), parse_link_header(FULL))

    def test_unquoted_rel_and_case(self) -> None:
        recs = parse_link_header("<a>; REL=Next")
        self.assertEqual(recs, (LinkRelation("next", "a"),))

    def test_multiple_rels(self) -> None:
        recs = parse_link_header('<a>; rel="next last next"')
        self.assertEqual([r.rel for r in recs], ["next", "last"])

    def test_params_and_quoted_comma(self) -> None:
        recs = parse_link_header('<a,b>; title="x, \\"y\\""; rel=next; Type=t')
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].url, "a,b")
        self.assertEqual(recs[0].params, (("title", 'x, "y"'), ("type", "t")))

    def test_whitespace_tolerated(self) -> None:
        recs = parse_link_header('  <a> ; rel = "next" ,\t<b>;rel=prev ')
        self.assertEqual([r.url for r in recs], ["a", "b"])


class TestPagination(unittest.TestCase):
    def test_full(self) -> None:
        p = parse_pagination_links(FULL)
        assert p.next and p.prev and p.last
        self.assertEqual(p.next.url, "https://api.x/items?page=2")
        self.assertEqual(p.prev.url, "https://api.x/items?page=1")
        self.assertEqual(p.last.url, "https://api.x/items?page=9")

    def test_partial_and_other_rels_ignored(self) -> None:
        p = parse_pagination_links('<f>; rel="first", <n>; rel="next"')
        self.assertEqual(p.next, LinkRelation("next", "n"))
        self.assertIsNone(p.prev)
        self.assertIsNone(p.last)

    def test_first_wins(self) -> None:
        p = parse_pagination_links("<a>; rel=next, <b>; rel=next")
        assert p.next
        self.assertEqual(p.next.url, "a")

    def test_missing_header(self) -> None:
        self.assertEqual(parse_pagination_links(None), PaginationLinks())
        self.assertEqual(parse_pagination_links("  "), PaginationLinks())

    def test_lookalike_rel_not_matched(self) -> None:
        p = parse_pagination_links("<a>; rel=next-page, <b>; rel=previous")
        self.assertEqual(p, PaginationLinks())


class TestErrors(unittest.TestCase):
    def test_invalid(self) -> None:
        bad = [
            "",
            "   ",
            "a; rel=next",
            "<a>",
            "<a>; title=x",
            "<a>; rel",
            "<a>; rel=",
            '<a>; rel="next',
            "<a>; rel=next; rel=prev",
            '<a>; rel=""',
            "<a>; rel=next,",
            ",<a>; rel=next",
            "<a>; rel=next,,<b>; rel=prev",
            "<a>; rel=next garbage",
            "<a; rel=next",
            "<>; rel=next",
            "<a b>; rel=next",
            "<a>; ; rel=next",
        ]
        for header in bad:
            with self.subTest(header=header):
                with self.assertRaises(LinkHeaderError):
                    parse_link_header(header)

    def test_non_string(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_link_header(None)  # type: ignore[arg-type]
        with self.assertRaises(LinkHeaderError):
            parse_link_header(b"<a>; rel=next")  # type: ignore[arg-type]

    def test_pagination_propagates_errors(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_pagination_links("<a>; rel=next,")

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(LinkHeaderError, ValueError))


if __name__ == "__main__":
    unittest.main()
