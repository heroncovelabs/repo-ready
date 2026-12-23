import unittest

from repo_ready.http_link_header_parser_a23p1_d23m2_054 import (
    LinkHeaderError,
    LinkRelation,
    get_relation,
    parse_link_header,
)


class TestParse(unittest.TestCase):
    def test_basic(self) -> None:
        h = '<https://x/?p=2>; rel="next", <https://x/?p=9>; rel="last"'
        r = parse_link_header(h)
        self.assertEqual(
            r,
            (
                LinkRelation("next", "https://x/?p=2"),
                LinkRelation("last", "https://x/?p=9"),
            ),
        )

    def test_prev_unquoted_and_params(self) -> None:
        r = parse_link_header("<a>; rel=prev; title=\"x, y;z\"")
        self.assertEqual(r[0].rel, "prev")
        self.assertEqual(r[0].params, (("title", "x, y;z"),))

    def test_multiple_rels_and_case(self) -> None:
        r = parse_link_header('<a>; REL="Next LAST next"')
        self.assertEqual([x.rel for x in r], ["next", "last"])

    def test_other_rels_dropped(self) -> None:
        self.assertEqual(parse_link_header('<a>; rel="self"'), ())

    def test_comma_in_url(self) -> None:
        r = parse_link_header('<a?x=1,2>; rel="next"')
        self.assertEqual(r[0].url, "a?x=1,2")

    def test_escaped_quote(self) -> None:
        r = parse_link_header(r'<a>; rel=next; title="a\"b"')
        self.assertEqual(r[0].params, (("title", 'a"b'),))

    def test_get_relation(self) -> None:
        r = parse_link_header('<a>; rel="next"')
        self.assertEqual(get_relation(r, "next"), r[0])
        self.assertIsNone(get_relation(r, "prev"))

    def test_deterministic(self) -> None:
        h = '<a>; rel="next", <b>; rel="prev"'
        self.assertEqual(parse_link_header(h), parse_link_header(h))


class TestErrors(unittest.TestCase):
    def test_invalid(self) -> None:
        bad = [
            "",
            "   ",
            "a; rel=next",
            "<a>",
            "<>; rel=next",
            "<a>; rel=next,",
            ", <a>; rel=next",
            "<a; rel=next",
            '<a>; rel="next',
            "<a>; rel=",
            "<a>; rel=\"\"",
            "<a>; rel=next;",
            "<a>; =x; rel=next",
            "<a> junk; rel=next",
            "<a>; rel=ne xt=",
            '<a>; rel=next; t="a"b"',
            '<a>; rel=next; t="a\\',
        ]
        for h in bad:
            with self.subTest(h=h):
                with self.assertRaises(LinkHeaderError):
                    parse_link_header(h)

    def test_non_string(self) -> None:
        with self.assertRaises(LinkHeaderError):
            parse_link_header(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
