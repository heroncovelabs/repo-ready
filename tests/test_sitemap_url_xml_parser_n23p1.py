import dataclasses
import unittest

from repo_ready.sitemap_url_xml_parser_n23p1 import (
    MAX_LOC_LENGTH,
    SITEMAP_NAMESPACE,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap,
)

SITEMAP = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="{SITEMAP_NAMESPACE}"
        xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
  <url>
    <loc>https://example.com/</loc>
    <lastmod>2024-01-15</lastmod>
    <changefreq>daily</changefreq>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>
      https://example.com/catalog?item=12&amp;desc=vacation
    </loc>
    <lastmod>2024-02-01T10:30:00+00:00</lastmod>
    <priority>0.5</priority>
    <image:image><image:loc>https://example.com/a.png</image:loc></image:image>
  </url>
  <url>
    <loc>http://example.com/about</loc>
  </url>
</urlset>
"""


def urlset(*entries: str, namespace: str = SITEMAP_NAMESPACE) -> str:
    xmlns = f' xmlns="{namespace}"' if namespace else ""
    return f"<urlset{xmlns}>{''.join(entries)}</urlset>"


def url(loc: str = "https://example.com/", **fields: str) -> str:
    extra = "".join(f"<{name}>{value}</{name}>" for name, value in fields.items())
    return f"<url><loc>{loc}</loc>{extra}</url>"


class TestParseSitemapHappyPath(unittest.TestCase):
    def test_extracts_loc_lastmod_priority_in_order(self) -> None:
        self.assertEqual(
            parse_sitemap(SITEMAP),
            [
                SitemapUrl("https://example.com/", "2024-01-15", 1.0),
                SitemapUrl(
                    "https://example.com/catalog?item=12&desc=vacation",
                    "2024-02-01T10:30:00+00:00",
                    0.5,
                ),
                SitemapUrl("http://example.com/about", None, None),
            ],
        )

    def test_bytes_input_matches_str_input(self) -> None:
        self.assertEqual(parse_sitemap(SITEMAP.encode("utf-8")), parse_sitemap(SITEMAP))

    def test_bytes_with_utf8_bom(self) -> None:
        document = b"\xef\xbb\xbf" + urlset(url()).encode("utf-8")
        self.assertEqual(parse_sitemap(document), [SitemapUrl("https://example.com/")])

    def test_bytearray_input(self) -> None:
        document = bytearray(urlset(url()).encode("utf-8"))
        self.assertEqual(parse_sitemap(document), [SitemapUrl("https://example.com/")])

    def test_non_ascii_loc(self) -> None:
        document = urlset(url("https://example.com/café")).encode("utf-8")
        self.assertEqual(parse_sitemap(document)[0].loc, "https://example.com/café")

    def test_unnamespaced_urlset_is_accepted(self) -> None:
        document = urlset(url(priority="0.3"), namespace="")
        self.assertEqual(
            parse_sitemap(document), [SitemapUrl("https://example.com/", None, 0.3)]
        )

    def test_empty_urlset_returns_empty_list(self) -> None:
        self.assertEqual(parse_sitemap(urlset()), [])

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_sitemap(SITEMAP), parse_sitemap(SITEMAP))

    def test_entries_are_frozen(self) -> None:
        entry = parse_sitemap(urlset(url()))[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.loc = "https://other.example/"  # type: ignore[misc]

    def test_unknown_children_are_ignored(self) -> None:
        document = urlset(
            "<url><loc>https://example.com/</loc><changefreq>weekly</changefreq></url>",
            "<other>ignored</other>",
        )
        self.assertEqual(parse_sitemap(document), [SitemapUrl("https://example.com/")])

    def test_url_elements_in_other_namespace_are_ignored(self) -> None:
        document = urlset(
            url(),
            '<x:url xmlns:x="urn:other"><x:loc>not-a-url</x:loc></x:url>',
        )
        self.assertEqual(len(parse_sitemap(document)), 1)


class TestLastmod(unittest.TestCase):
    def test_valid_w3c_datetimes(self) -> None:
        for value in (
            "2024",
            "2024-02",
            "2024-02-29",
            "2024-02-29T23:59Z",
            "2024-02-29T23:59:59Z",
            "2024-02-29T23:59:59.123-05:00",
        ):
            with self.subTest(value=value):
                entry = parse_sitemap(urlset(url(lastmod=value)))[0]
                self.assertEqual(entry.lastmod, value)

    def test_whitespace_is_stripped(self) -> None:
        entry = parse_sitemap(urlset(url(lastmod="  2024-01-01\n")))[0]
        self.assertEqual(entry.lastmod, "2024-01-01")

    def test_invalid_w3c_datetimes(self) -> None:
        for value in (
            "yesterday",
            "2024/01/01",
            "24-01-01",
            "2024-01-01T10:00",
            "2024-01-01 10:00:00Z",
            "2023-02-29",
            "2024-13",
            "2024-01-01T25:00Z",
            "2024-01-01T10:00+24:00",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SitemapParseError, "lastmod"):
                    parse_sitemap(urlset(url(lastmod=value)))


class TestPriority(unittest.TestCase):
    def test_valid_priorities(self) -> None:
        for value, expected in (("0", 0.0), ("0.0", 0.0), (".8", 0.8), ("1", 1.0)):
            with self.subTest(value=value):
                entry = parse_sitemap(urlset(url(priority=value)))[0]
                self.assertEqual(entry.priority, expected)

    def test_invalid_priorities(self) -> None:
        for value in ("high", "-0.1", "1.1", "nan", "inf", "1e-1", "0.5.1", "+0.5"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SitemapParseError, "priority"):
                    parse_sitemap(urlset(url(priority=value)))


class TestLoc(unittest.TestCase):
    def test_missing_loc(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, r"#2 is missing <loc>"):
            parse_sitemap(urlset(url(), "<url><priority>0.5</priority></url>"))

    def test_empty_loc(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, "empty <loc>"):
            parse_sitemap(urlset(url("   ")))

    def test_duplicate_loc(self) -> None:
        document = urlset(
            "<url><loc>https://a.example/</loc><loc>https://b.example/</loc></url>"
        )
        with self.assertRaisesRegex(SitemapParseError, "more than one <loc>"):
            parse_sitemap(document)

    def test_rejects_non_http_or_relative_urls(self) -> None:
        for value in (
            "/relative/path",
            "example.com/page",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "https://",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SitemapParseError, "absolute http"):
                    parse_sitemap(urlset(url(value)))

    def test_rejects_inner_whitespace(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, "whitespace"):
            parse_sitemap(urlset(url("https://example.com/a b")))

    def test_length_limit(self) -> None:
        base = "https://example.com/"
        at_limit = base + "a" * (MAX_LOC_LENGTH - len(base))
        self.assertEqual(parse_sitemap(urlset(url(at_limit)))[0].loc, at_limit)
        with self.assertRaisesRegex(SitemapParseError, "exceeds 2048"):
            parse_sitemap(urlset(url(at_limit + "a")))

    def test_duplicate_optional_fields(self) -> None:
        for name, value in (("lastmod", "2024-01-01"), ("priority", "0.5")):
            with self.subTest(name=name):
                field = f"<{name}>{value}</{name}>"
                document = urlset(
                    f"<url><loc>https://example.com/</loc>{field}{field}</url>"
                )
                with self.assertRaisesRegex(SitemapParseError, f"more than one <{name}>"):
                    parse_sitemap(document)

    def test_empty_optional_field(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, "empty <priority>"):
            parse_sitemap(urlset(url(priority="")))


class TestDocumentErrors(unittest.TestCase):
    def test_rejects_doctype_with_entity_expansion(self) -> None:
        document = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            + urlset(url("https://example.com/&lol2;"))
        )
        with self.assertRaisesRegex(SitemapParseError, "DOCTYPE"):
            parse_sitemap(document)

    def test_rejects_external_entity(self) -> None:
        document = (
            '<!DOCTYPE urlset [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            + urlset(url("https://example.com/&xxe;"))
        )
        with self.assertRaisesRegex(SitemapParseError, "DOCTYPE"):
            parse_sitemap(document.encode("utf-8"))

    def test_rejects_lowercase_doctype(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap("<!doctype urlset>" + urlset(url()))

    def test_rejects_non_utf8_bytes(self) -> None:
        document = urlset(url()).encode("utf-16")
        with self.assertRaisesRegex(SitemapParseError, "UTF-8"):
            parse_sitemap(document)

    def test_malformed_xml(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, "malformed XML"):
            parse_sitemap(f'<urlset xmlns="{SITEMAP_NAMESPACE}"><url>')

    def test_empty_document(self) -> None:
        for document in ("", "   \n", b""):
            with self.subTest(document=document):
                with self.assertRaisesRegex(SitemapParseError, "empty"):
                    parse_sitemap(document)

    def test_rejects_sitemap_index_root(self) -> None:
        document = (
            f'<sitemapindex xmlns="{SITEMAP_NAMESPACE}">'
            "<sitemap><loc>https://example.com/s.xml</loc></sitemap></sitemapindex>"
        )
        with self.assertRaisesRegex(SitemapParseError, "root element must be <urlset>"):
            parse_sitemap(document)

    def test_rejects_urlset_in_foreign_namespace(self) -> None:
        with self.assertRaisesRegex(SitemapParseError, "root element"):
            parse_sitemap(urlset(url(), namespace="urn:not-sitemaps"))

    def test_max_urls_limit(self) -> None:
        document = urlset(url(), url(), url())
        self.assertEqual(len(parse_sitemap(document, max_urls=3)), 3)
        with self.assertRaisesRegex(SitemapParseError, "exceeds 2 URL entries"):
            parse_sitemap(document, max_urls=2)

    def test_invalid_max_urls(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap(urlset(), max_urls=0)
        for value in (True, 1.5, "10"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_sitemap(urlset(), max_urls=value)  # type: ignore[arg-type]

    def test_rejects_non_text_input(self) -> None:
        for value in (None, 42, ["<urlset/>"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "str or bytes"):
                    parse_sitemap(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SitemapParseError, ValueError))


if __name__ == "__main__":
    unittest.main()
