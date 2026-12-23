import dataclasses
import unittest

from repo_ready.sitemap_url_xml_parser_a23p1 import (
    SITEMAP_NAMESPACE,
    SitemapUrl,
    parse_sitemap_xml,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

NS_OPEN = f'<urlset xmlns="{SITEMAP_NAMESPACE}">'

SITEMAP = """\
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://example.com/</loc>
    <lastmod>2024-05-01</lastmod>
    <changefreq>daily</changefreq>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>  https://example.com/about  </loc>
    <priority>0.5</priority>
  </url>
  <url>
    <loc>https://example.com/blog/post?id=3&amp;x=1</loc>
    <lastmod>2024-05-02T08:15:00+02:00</lastmod>
  </url>
</urlset>
"""


def url_doc(entry: str) -> str:
    return f"{NS_OPEN}<url>{entry}</url></urlset>"


def only_entry(entry: str) -> SitemapUrl:
    entries = parse_sitemap_xml(url_doc(entry))
    assert len(entries) == 1
    return entries[0]


class TestDataclass(unittest.TestCase):
    def test_sitemap_url_is_frozen(self) -> None:
        entry = SitemapUrl("https://a.test/", None, None)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.loc = "https://b.test/"  # type: ignore[misc]


class TestParseSitemapHappyPath(unittest.TestCase):
    def test_full_document_in_document_order(self) -> None:
        self.assertEqual(
            parse_sitemap_xml(SITEMAP),
            (
                SitemapUrl("https://example.com/", "2024-05-01", 1.0),
                SitemapUrl("https://example.com/about", None, 0.5),
                SitemapUrl(
                    "https://example.com/blog/post?id=3&x=1",
                    "2024-05-02T08:15:00+02:00",
                    None,
                ),
            ),
        )

    def test_document_without_namespace_is_accepted(self) -> None:
        xml = "<urlset><url><loc>http://plain.test/x</loc><priority>0.3</priority></url></urlset>"
        self.assertEqual(
            parse_sitemap_xml(xml),
            (SitemapUrl("http://plain.test/x", None, 0.3),),
        )

    def test_prefixed_namespace_is_accepted(self) -> None:
        xml = (
            f'<s:urlset xmlns:s="{SITEMAP_NAMESPACE}">'
            "<s:url><s:loc>https://p.test/</s:loc></s:url></s:urlset>"
        )
        self.assertEqual(parse_sitemap_xml(xml), (SitemapUrl("https://p.test/", None, None),))

    def test_empty_urlset_yields_no_entries(self) -> None:
        self.assertEqual(parse_sitemap_xml(f"{NS_OPEN}</urlset>"), ())
        self.assertEqual(parse_sitemap_xml("<urlset/>"), ())

    def test_non_url_children_and_unknown_fields_are_ignored(self) -> None:
        xml = (
            f"{NS_OPEN}"
            "<sitemap><loc>ftp://not-a-url</loc></sitemap>"
            "<url><loc>https://a.test/</loc><changefreq>weekly</changefreq>"
            "<image:image xmlns:image='urn:i'/></url>"
            "</urlset>"
        )
        self.assertEqual(
            parse_sitemap_xml(xml), (SitemapUrl("https://a.test/", None, None),)
        )

    def test_byte_order_mark_is_tolerated(self) -> None:
        self.assertEqual(
            parse_sitemap_xml(BOM + url_doc("<loc>https://b.test/</loc>")),
            (SitemapUrl("https://b.test/", None, None),),
        )

    def test_entries_keep_repeated_locs(self) -> None:
        xml = f"{NS_OPEN}<url><loc>https://d.test/</loc></url><url><loc>https://d.test/</loc></url></urlset>"
        self.assertEqual(len(parse_sitemap_xml(xml)), 2)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_sitemap_xml(SITEMAP), parse_sitemap_xml(SITEMAP))


class TestLocValidation(unittest.TestCase):
    def test_loc_is_stripped(self) -> None:
        self.assertEqual(only_entry("<loc>\n  https://s.test/p  \n</loc>").loc, "https://s.test/p")

    def test_http_and_https_are_accepted(self) -> None:
        self.assertEqual(only_entry("<loc>http://h.test</loc>").loc, "http://h.test")

    def test_non_http_or_relative_loc_is_rejected(self) -> None:
        for loc in ("ftp://x.test/", "example.com/a", "/relative", "mailto:a@b.test", "https://", ""):
            with self.subTest(loc=loc):
                with self.assertRaisesRegex(ValueError, "<loc>"):
                    parse_sitemap_xml(url_doc(f"<loc>{loc}</loc>"))

    def test_missing_loc_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing <loc>"):
            parse_sitemap_xml(url_doc("<priority>0.5</priority>"))

    def test_empty_loc_element_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "<loc>"):
            parse_sitemap_xml(url_doc("<loc/>"))

    def test_repeated_loc_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than one <loc>"):
            parse_sitemap_xml(url_doc("<loc>https://a.test/</loc><loc>https://b.test/</loc>"))


class TestLastmodValidation(unittest.TestCase):
    def test_valid_forms_are_kept_as_written(self) -> None:
        for value in (
            "2024-02-29",
            "2024-02-29T12:30",
            "2024-02-29T12:30:00Z",
            "2024-02-29T12:30:00.123+05:30",
            "2024-12-31T23:59:59-00:00",
        ):
            with self.subTest(value=value):
                self.assertEqual(only_entry(f"<loc>https://a.test/</loc><lastmod>{value}</lastmod>").lastmod, value)

    def test_invalid_calendar_dates_are_rejected(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-00-10", "2024-04-31"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "calendar date"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><lastmod>{value}</lastmod>"))

    def test_invalid_clock_values_are_rejected(self) -> None:
        for value in ("2024-01-01T24:00:00", "2024-01-01T10:60", "2024-01-01T10:00:60"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "time of day"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><lastmod>{value}</lastmod>"))

    def test_invalid_timezone_offset_is_rejected(self) -> None:
        for value in ("2024-01-01T10:00:00+24:00", "2024-01-01T10:00:00-01:60"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "timezone"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><lastmod>{value}</lastmod>"))

    def test_malformed_lastmod_is_rejected(self) -> None:
        for value in ("yesterday", "2024-01-01Z", "2024/01/01", "2024-1-1", "2024-01-01T10", ""):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "W3C datetime"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><lastmod>{value}</lastmod>"))

    def test_empty_lastmod_element_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "W3C datetime"):
            parse_sitemap_xml(url_doc("<loc>https://a.test/</loc><lastmod/>"))


class TestPriorityValidation(unittest.TestCase):
    def test_boundaries_are_accepted(self) -> None:
        for text, expected in (("0", 0.0), ("0.0", 0.0), ("1", 1.0), ("1.0", 1.0), ("0.8", 0.8), (" 0.25 ", 0.25)):
            with self.subTest(text=text):
                entry = only_entry(f"<loc>https://a.test/</loc><priority>{text}</priority>")
                self.assertEqual(entry.priority, expected)

    def test_out_of_range_values_are_rejected(self) -> None:
        for text in ("1.01", "1.5", "2", "10.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "<priority>"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><priority>{text}</priority>"))

    def test_non_decimal_values_are_rejected(self) -> None:
        for text in ("-0.1", "+0.5", "nan", "inf", "1e-1", "high", "", ".5", "0.5.1"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "<priority>"):
                    parse_sitemap_xml(url_doc(f"<loc>https://a.test/</loc><priority>{text}</priority>"))

    def test_absent_priority_is_none(self) -> None:
        self.assertIsNone(only_entry("<loc>https://a.test/</loc>").priority)


class TestDocumentErrors(unittest.TestCase):
    def test_empty_input_is_rejected(self) -> None:
        for text in ("", "   \n\t", BOM):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_sitemap_xml(text)

    def test_wrong_root_is_rejected(self) -> None:
        xml = (
            f'<sitemapindex xmlns="{SITEMAP_NAMESPACE}">'
            "<sitemap><loc>https://a.test/s.xml</loc></sitemap></sitemapindex>"
        )
        with self.assertRaisesRegex(ValueError, "<urlset>"):
            parse_sitemap_xml(xml)

    def test_wrong_namespace_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "namespace"):
            parse_sitemap_xml('<urlset xmlns="urn:other"><url><loc>https://a.test/</loc></url></urlset>')

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        for text in ("<urlset>", "secret=hunter2", "<urlset><url></urlset>"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_sitemap_xml(text)
                self.assertIn("malformed", str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))
                self.assertIsNone(ctx.exception.__cause__)

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE urlset [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n'
            "<urlset><url><loc>https://a.test/&xxe;</loc></url></urlset>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_sitemap_xml(xml)

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        xml = (
            "<urlset><url><loc>https://a.test/</loc>"
            "<changefreq><![CDATA[<!DOCTYPE html>]]></changefreq></url></urlset>"
        )
        self.assertEqual(parse_sitemap_xml(xml), (SitemapUrl("https://a.test/", None, None),))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sitemap_xml(b"<urlset/>")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
