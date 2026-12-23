import unittest

from repo_ready.sitemap_url_xml_parser_a23p1_d23m2_128 import (
    SITEMAP_NS,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap,
)


def wrap(body: str) -> str:
    return f'<?xml version="1.0"?><urlset xmlns="{SITEMAP_NS}">{body}</urlset>'


class TestParse(unittest.TestCase):
    def test_full_entry(self) -> None:
        doc = wrap(
            "<url><loc> https://a.example/x </loc><lastmod>2024-01-02</lastmod>"
            "<changefreq>daily</changefreq><priority>0.8</priority></url>"
        )
        self.assertEqual(
            parse_sitemap(doc), (SitemapUrl("https://a.example/x", "2024-01-02", 0.8),)
        )

    def test_minimal_and_order(self) -> None:
        doc = wrap(
            "<url><loc>https://b/</loc></url><url><loc>https://a/</loc></url>"
        )
        self.assertEqual(
            parse_sitemap(doc),
            (SitemapUrl("https://b/"), SitemapUrl("https://a/")),
        )

    def test_empty_urlset(self) -> None:
        self.assertEqual(parse_sitemap(wrap("")), ())

    def test_bytes_input(self) -> None:
        doc = wrap("<url><loc>https://a/</loc></url>").encode()
        self.assertEqual(parse_sitemap(doc)[0].loc, "https://a/")

    def test_lastmod_datetime_and_priority_bounds(self) -> None:
        doc = wrap(
            "<url><loc>https://a/</loc><lastmod>2024-01-02T03:04:05+01:00</lastmod>"
            "<priority>0</priority></url>"
            "<url><loc>https://b/</loc><priority>1.0</priority></url>"
        )
        result = parse_sitemap(doc)
        self.assertEqual(result[0].priority, 0.0)
        self.assertEqual(result[1].priority, 1.0)
        self.assertEqual(result[0].lastmod, "2024-01-02T03:04:05+01:00")

    def test_foreign_elements_ignored(self) -> None:
        doc = wrap(
            '<url><loc>https://a/</loc><x:loc xmlns:x="urn:x">bad</x:loc></url>'
        )
        self.assertEqual(parse_sitemap(doc), (SitemapUrl("https://a/"),))


class TestErrors(unittest.TestCase):
    def assert_bad(self, doc: object) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap(doc)  # type: ignore[arg-type]

    def test_bad_documents(self) -> None:
        for doc in ("", "   ", "<urlset", None, 5, b"\xff\xfe"):
            with self.subTest(doc=doc):
                self.assert_bad(doc)

    def test_wrong_root_or_namespace(self) -> None:
        self.assert_bad(f'<sitemapindex xmlns="{SITEMAP_NS}"/>')
        self.assert_bad("<urlset><url><loc>https://a/</loc></url></urlset>")

    def test_doctype_and_entities_rejected(self) -> None:
        self.assert_bad(
            '<!DOCTYPE urlset [<!ENTITY e "x">]>' + wrap("<url><loc>https://a/</loc></url>")
        )

    def test_bad_entries(self) -> None:
        bodies = [
            "<url></url>",
            "<url><loc>  </loc></url>",
            "<url><loc>not a url</loc></url>",
            "<url><loc>https://a/</loc><loc>https://b/</loc></url>",
            "<url><loc>https://a/</loc><lastmod>yesterday</lastmod></url>",
            "<url><loc>https://a/</loc><priority>abc</priority></url>",
            "<url><loc>https://a/</loc><priority>1.5</priority></url>",
            "<url><loc>https://a/</loc><priority>-0.1</priority></url>",
            "<url><loc>https://a/</loc><priority>nan</priority></url>",
            "<url><loc>https://a/</loc><priority></priority></url>",
            "<url><loc><b>https://a/</b></loc></url>",
        ]
        for body in bodies:
            with self.subTest(body=body):
                self.assert_bad(wrap(body))


if __name__ == "__main__":
    unittest.main()
