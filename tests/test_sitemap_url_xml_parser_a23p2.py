import dataclasses
import textwrap
import unittest

from repo_ready.sitemap_url_xml_parser_a23p2 import (
    SitemapUrlEntry,
    parse_sitemap_urlset,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

SITEMAP = """\
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://example.com/</loc>
    <lastmod>2024-01-15</lastmod>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>  https://example.com/about  </loc>
    <lastmod>2024-02-01T10:30:00+02:00</lastmod>
  </url>
  <url>
    <loc>http://example.org/docs</loc>
    <priority>0.5</priority>
  </url>
  <url>
    <loc>https://example.org/bare</loc>
  </url>
</urlset>
"""


class TestDataclass(unittest.TestCase):
    def test_entry_is_frozen(self) -> None:
        entry = SitemapUrlEntry("https://a.test/", None, None)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.loc = "x"  # type: ignore[misc]


class TestParseSitemapUrlset(unittest.TestCase):
    def test_extracts_entries_in_document_order(self) -> None:
        entries = parse_sitemap_urlset(SITEMAP)
        self.assertEqual(
            entries,
            (
                SitemapUrlEntry("https://example.com/", "2024-01-15", 1.0),
                SitemapUrlEntry("https://example.com/about", "2024-02-01T10:30:00+02:00", None),
                SitemapUrlEntry("http://example.org/docs", None, 0.5),
                SitemapUrlEntry("https://example.org/bare", None, None),
            ),
        )

    def test_namespaced_and_bare_documents_match(self) -> None:
        bare = "<urlset><url><loc>https://a.test/x</loc></url></urlset>"
        ns = (
            '<s:urlset xmlns:s="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<s:url><s:loc>https://a.test/x</s:loc></s:url></s:urlset>"
        )
        self.assertEqual(parse_sitemap_urlset(bare), parse_sitemap_urlset(ns))
        self.assertEqual(
            parse_sitemap_urlset(bare),
            (SitemapUrlEntry("https://a.test/x", None, None),),
        )

    def test_empty_urlset_yields_no_entries(self) -> None:
        self.assertEqual(parse_sitemap_urlset("<urlset/>"), ())

    def test_unknown_children_are_ignored(self) -> None:
        xml = (
            "<urlset><note>hi</note><url><loc>https://a.test/</loc>"
            "<changefreq>daily</changefreq></url></urlset>"
        )
        self.assertEqual(
            parse_sitemap_urlset(xml),
            (SitemapUrlEntry("https://a.test/", None, None),),
        )

    def test_lastmod_formats(self) -> None:
        forms = [
            "2024-01-15",
            "2024-01-15T00:00Z",
            "2024-12-31T23:59:59Z",
            "2024-02-29T12:00-05:30",
            "2024-06-01T08:15:30+14:00",
        ]
        for form in forms:
            xml = f"<urlset><url><loc>https://a.test/</loc><lastmod>{form}</lastmod></url></urlset>"
            with self.subTest(form=form):
                self.assertEqual(parse_sitemap_urlset(xml)[0].lastmod, form)

    def test_priority_boundaries_and_forms(self) -> None:
        cases = {"0": 0.0, "0.0": 0.0, "1": 1.0, "1.0": 1.0, "0.25": 0.25, " 0.7 ": 0.7}
        for text, expected in cases.items():
            xml = f"<urlset><url><loc>https://a.test/</loc><priority>{text}</priority></url></urlset>"
            with self.subTest(text=text):
                self.assertEqual(parse_sitemap_urlset(xml)[0].priority, expected)

    def test_empty_priority_and_lastmod_elements_are_rejected(self) -> None:
        xml = "<urlset><url><loc>https://a.test/</loc><priority/></url></urlset>"
        with self.assertRaisesRegex(ValueError, "invalid <priority>"):
            parse_sitemap_urlset(xml)
        xml = "<urlset><url><loc>https://a.test/</loc><lastmod/></url></urlset>"
        with self.assertRaisesRegex(ValueError, "invalid <lastmod>"):
            parse_sitemap_urlset(xml)

    def test_byte_order_mark_is_tolerated(self) -> None:
        xml = BOM + "<urlset><url><loc>https://a.test/</loc></url></urlset>"
        self.assertEqual(len(parse_sitemap_urlset(xml)), 1)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_sitemap_urlset(SITEMAP), parse_sitemap_urlset(SITEMAP))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sitemap_urlset(b"<urlset/>")  # type: ignore[arg-type]

    def test_empty_input_raises_value_error(self) -> None:
        for text in ("", "   \n\t", BOM):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_sitemap_urlset(text)

    def test_wrong_root_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "<urlset>"):
            parse_sitemap_urlset("<sitemapindex/>")

    def test_malformed_xml_raises_without_content(self) -> None:
        for text in ("<urlset>", "plain text here", "<urlset><url></urlset>"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_sitemap_urlset(text)
                self.assertIsNone(ctx.exception.__cause__)
                self.assertNotIn("plain", str(ctx.exception))

    def test_doctype_is_rejected(self) -> None:
        xml = textwrap.dedent(
            """\
            <?xml version="1.0"?>
            <!DOCTYPE urlset [<!ENTITY e SYSTEM "file:///etc/passwd">]>
            <urlset><url><loc>&e;</loc></url></urlset>
            """
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_sitemap_urlset(xml)

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        xml = (
            "<urlset><url><loc>https://a.test/</loc>"
            "<changefreq><![CDATA[<!DOCTYPE html>]]></changefreq></url></urlset>"
        )
        self.assertEqual(len(parse_sitemap_urlset(xml)), 1)

    def test_missing_loc_is_rejected(self) -> None:
        xml = "<urlset><url><lastmod>2024-01-01</lastmod></url></urlset>"
        with self.assertRaisesRegex(ValueError, "missing <loc>"):
            parse_sitemap_urlset(xml)

    def test_empty_loc_is_rejected(self) -> None:
        for body in ("<loc/>", "<loc>   </loc>"):
            with self.subTest(body=body):
                xml = f"<urlset><url>{body}</url></urlset>"
                with self.assertRaisesRegex(ValueError, "empty <loc>"):
                    parse_sitemap_urlset(xml)

    def test_invalid_loc_urls_are_rejected(self) -> None:
        bad = [
            "example.com/page",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "https://",
            "https://exa mple.com/",
            "https://example.com/a\tb",
        ]
        for value in bad:
            with self.subTest(value=value):
                xml = f"<urlset><url><loc>{value}</loc></url></urlset>"
                with self.assertRaises(ValueError):
                    parse_sitemap_urlset(xml)

    def test_duplicate_children_are_rejected(self) -> None:
        cases = {
            "loc": "<loc>https://a.test/</loc><loc>https://b.test/</loc>",
            "lastmod": "<loc>https://a.test/</loc><lastmod>2024-01-01</lastmod><lastmod>2024-01-02</lastmod>",
            "priority": "<loc>https://a.test/</loc><priority>0.1</priority><priority>0.2</priority>",
        }
        for name, body in cases.items():
            with self.subTest(name=name):
                xml = f"<urlset><url>{body}</url></urlset>"
                with self.assertRaisesRegex(ValueError, f"more than one <{name}>"):
                    parse_sitemap_urlset(xml)

    def test_invalid_lastmod_values_are_rejected(self) -> None:
        bad = [
            "2024-1-5",
            "2024/01/05",
            "2024-13-01",
            "2024-02-30",
            "2024-01-15T24:00Z",
            "2024-01-15T10:60Z",
            "2024-01-15T10:30:60Z",
            "2024-01-15T10:30+25:00",
            "2024-01-15T10:30+02:60",
            "2024-01-15T10:30+0200",
            "2024-01-15 10:30",
            "yesterday",
        ]
        for value in bad:
            with self.subTest(value=value):
                xml = f"<urlset><url><loc>https://a.test/</loc><lastmod>{value}</lastmod></url></urlset>"
                with self.assertRaisesRegex(ValueError, "invalid <lastmod>"):
                    parse_sitemap_urlset(xml)

    def test_invalid_priority_values_are_rejected(self) -> None:
        bad = ["1.5", "-0.1", "-1", "high", "0.5.1", "1e-1", ".5", "1.", "NaN", "inf"]
        for value in bad:
            with self.subTest(value=value):
                xml = f"<urlset><url><loc>https://a.test/</loc><priority>{value}</priority></url></urlset>"
                with self.assertRaisesRegex(ValueError, "invalid <priority>"):
                    parse_sitemap_urlset(xml)

    def test_error_message_names_entry_position(self) -> None:
        xml = (
            "<urlset><url><loc>https://a.test/</loc></url>"
            "<url><loc>https://b.test/</loc><priority>2</priority></url></urlset>"
        )
        with self.assertRaisesRegex(ValueError, "entry 2 "):
            parse_sitemap_urlset(xml)


if __name__ == "__main__":
    unittest.main()
