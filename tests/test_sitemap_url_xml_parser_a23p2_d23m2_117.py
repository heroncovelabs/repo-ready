import unittest

from repo_ready.sitemap_url_xml_parser_a23p2_d23m2_117 import (
    SitemapParseError,
    SitemapUrl,
    parse_sitemap,
)

NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'


def doc(body: str, ns: str = NS) -> str:
    return f"<?xml version='1.0'?><urlset {ns}>{body}</urlset>"


class TestParse(unittest.TestCase):
    def test_full_entry(self) -> None:
        xml = doc(
            "<url><loc> http://a.com/ </loc><lastmod>2024-01-02</lastmod>"
            "<changefreq>daily</changefreq><priority>0.8</priority></url>"
        )
        self.assertEqual(
            parse_sitemap(xml), [SitemapUrl("http://a.com/", "2024-01-02", 0.8)]
        )

    def test_order_and_optional(self) -> None:
        xml = doc("<url><loc>b</loc></url><url><loc>a</loc></url>")
        self.assertEqual(
            parse_sitemap(xml), [SitemapUrl("b"), SitemapUrl("a")]
        )

    def test_bytes_and_no_namespace(self) -> None:
        xml = "<urlset><url><loc>x</loc></url></urlset>".encode()
        self.assertEqual(parse_sitemap(xml), [SitemapUrl("x")])

    def test_empty_urlset(self) -> None:
        self.assertEqual(parse_sitemap(doc("")), [])

    def test_datetime_lastmod(self) -> None:
        xml = doc("<url><loc>x</loc><lastmod>2024-01-02T03:04:05Z</lastmod></url>")
        self.assertEqual(parse_sitemap(xml)[0].lastmod, "2024-01-02T03:04:05Z")

    def test_priority_bounds(self) -> None:
        for p, v in (("0", 0.0), ("1.0", 1.0)):
            xml = doc(f"<url><loc>x</loc><priority>{p}</priority></url>")
            self.assertEqual(parse_sitemap(xml)[0].priority, v)

    def test_deterministic(self) -> None:
        xml = doc("<url><loc>x</loc></url>")
        self.assertEqual(parse_sitemap(xml), parse_sitemap(xml))


class TestErrors(unittest.TestCase):
    def check(self, xml: object) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap(xml)  # type: ignore[arg-type]

    def test_bad_types_and_empty(self) -> None:
        self.check(None)
        self.check("")
        self.check("   ")

    def test_malformed(self) -> None:
        self.check("<urlset><url></urlset>")

    def test_wrong_root(self) -> None:
        self.check("<sitemapindex/>")

    def test_wrong_namespace(self) -> None:
        self.check(doc("", ns='xmlns="http://evil.example/"'))

    def test_doctype_entity(self) -> None:
        self.check(
            '<!DOCTYPE urlset [<!ENTITY a "b">]><urlset><url><loc>&a;</loc></url></urlset>'
        )

    def test_missing_or_empty_loc(self) -> None:
        self.check(doc("<url></url>"))
        self.check(doc("<url><loc>  </loc></url>"))

    def test_unexpected_and_duplicate(self) -> None:
        self.check(doc("<foo/>"))
        self.check(doc("<url><loc>x</loc><bogus/></url>"))
        self.check(doc("<url><loc>x</loc><loc>y</loc></url>"))

    def test_bad_lastmod(self) -> None:
        self.check(doc("<url><loc>x</loc><lastmod>yesterday</lastmod></url>"))
        self.check(doc("<url><loc>x</loc><lastmod></lastmod></url>"))

    def test_bad_priority(self) -> None:
        for p in ("high", "1.5", "-0.1", "nan", ""):
            self.check(doc(f"<url><loc>x</loc><priority>{p}</priority></url>"))


if __name__ == "__main__":
    unittest.main()
