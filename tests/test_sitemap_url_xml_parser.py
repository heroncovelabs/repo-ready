import dataclasses
import unittest

from repo_ready.sitemap_url_xml_parser import (
    MAX_URL_LENGTH,
    MAX_URLS,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap_urlset,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'

FULL_SITEMAP = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<urlset {NS}>
  <url>
    <loc>https://example.com/</loc>
    <lastmod>2026-01-15</lastmod>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>https://example.com/about</loc>
    <lastmod>2026-02-01T10:30:00+00:00</lastmod>
    <priority>0.8</priority>
  </url>
  <url>
    <loc>http://example.org/plain</loc>
  </url>
</urlset>
"""


def sitemap(body: str, root_attrs: str = NS) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset {root_attrs}>{body}</urlset>'


def url(body: str) -> str:
    return f"<url>{body}</url>"


class TestDataclass(unittest.TestCase):
    def test_defaults_are_none(self) -> None:
        entry = SitemapUrl(loc="https://example.com/")
        self.assertIsNone(entry.lastmod)
        self.assertIsNone(entry.priority)

    def test_is_frozen(self) -> None:
        entry = SitemapUrl(loc="https://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.loc = "https://example.com/other"  # type: ignore[misc]

    def test_equality_is_by_value(self) -> None:
        self.assertEqual(
            SitemapUrl("https://a.example/", "2026-01-01", 0.5),
            SitemapUrl("https://a.example/", "2026-01-01", 0.5),
        )


class TestHappyPath(unittest.TestCase):
    def test_full_document_extracts_all_fields_in_order(self) -> None:
        self.assertEqual(
            parse_sitemap_urlset(FULL_SITEMAP),
            [
                SitemapUrl("https://example.com/", "2026-01-15", 1.0),
                SitemapUrl(
                    "https://example.com/about",
                    "2026-02-01T10:30:00+00:00",
                    0.8,
                ),
                SitemapUrl("http://example.org/plain", None, None),
            ],
        )

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(
            parse_sitemap_urlset(FULL_SITEMAP),
            parse_sitemap_urlset(FULL_SITEMAP),
        )

    def test_empty_urlset_yields_empty_list(self) -> None:
        self.assertEqual(parse_sitemap_urlset(sitemap("")), [])

    def test_self_closing_urlset_yields_empty_list(self) -> None:
        self.assertEqual(
            parse_sitemap_urlset(f'<urlset {NS}/>'),
            [],
        )

    def test_document_order_is_preserved(self) -> None:
        body = "".join(
            url(f"<loc>https://example.com/{name}</loc>")
            for name in ("z", "a", "m")
        )
        self.assertEqual(
            [entry.loc for entry in parse_sitemap_urlset(sitemap(body))],
            [
                "https://example.com/z",
                "https://example.com/a",
                "https://example.com/m",
            ],
        )

    def test_namespace_prefix_is_accepted(self) -> None:
        doc = (
            '<sm:urlset xmlns:sm="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sm:url><sm:loc>https://example.com/p</sm:loc>"
            "<sm:priority>0.3</sm:priority></sm:url>"
            "</sm:urlset>"
        )
        self.assertEqual(
            parse_sitemap_urlset(doc),
            [SitemapUrl("https://example.com/p", None, 0.3)],
        )

    def test_unknown_child_elements_are_ignored(self) -> None:
        body = url(
            "<loc>https://example.com/x</loc>"
            "<changefreq>daily</changefreq>"
            "<image:image xmlns:image='urn:img'><image:loc>https://img/x.png"
            "</image:loc></image:image>"
        )
        self.assertEqual(
            parse_sitemap_urlset(sitemap(body)),
            [SitemapUrl("https://example.com/x")],
        )

    def test_loc_and_fields_are_whitespace_stripped(self) -> None:
        body = url(
            "<loc>\n   https://example.com/ws  \n</loc>"
            "<lastmod> 2026-03-04 </lastmod>"
            "<priority>\t0.5\n</priority>"
        )
        self.assertEqual(
            parse_sitemap_urlset(sitemap(body)),
            [SitemapUrl("https://example.com/ws", "2026-03-04", 0.5)],
        )

    def test_utf8_bom_is_tolerated(self) -> None:
        self.assertEqual(
            parse_sitemap_urlset(BOM + FULL_SITEMAP),
            parse_sitemap_urlset(FULL_SITEMAP),
        )

    def test_declaration_free_document_is_accepted(self) -> None:
        doc = f"<urlset {NS}><url><loc>https://example.com/</loc></url></urlset>"
        self.assertEqual(
            parse_sitemap_urlset(doc),
            [SitemapUrl("https://example.com/")],
        )

    def test_percent_encoded_and_query_urls_are_kept_verbatim(self) -> None:
        loc = "https://example.com/search?q=a%20b&lang=en#top"
        self.assertEqual(
            parse_sitemap_urlset(sitemap(url("<loc>https://example.com/search?q=a%20b&amp;lang=en#top</loc>"))),
            [SitemapUrl(loc)],
        )

    def test_uppercase_scheme_is_accepted(self) -> None:
        self.assertEqual(
            parse_sitemap_urlset(sitemap(url("<loc>HTTPS://Example.com/</loc>"))),
            [SitemapUrl("HTTPS://Example.com/")],
        )


class TestLastmodEdgeCases(unittest.TestCase):
    def _lastmod(self, value: str) -> str | None:
        entries = parse_sitemap_urlset(
            sitemap(url(f"<loc>https://example.com/</loc><lastmod>{value}</lastmod>"))
        )
        return entries[0].lastmod

    def test_accepted_w3c_datetime_forms(self) -> None:
        accepted = [
            "2026-01-01",
            "2026-12-31T23:59",
            "2026-12-31T23:59:59",
            "2026-12-31T23:59:59.123456",
            "2026-12-31T23:59:59Z",
            "2026-12-31T23:59:59-05:00",
            "2026-02-28T00:00+14:00",
        ]
        for value in accepted:
            with self.subTest(value=value):
                self.assertEqual(self._lastmod(value), value)

    def test_rejects_non_w3c_shapes(self) -> None:
        for value in (
            "2026",
            "2026-1-1",
            "01/15/2026",
            "2026-01-15 10:00",
            "20260115",
            "2026-01-15T10",
            "2026-01-15T10:00:00+0500",
            "2026-01-15T10:00:00 UTC",
        ):
            with self.subTest(value=value):
                with self.assertRaises(SitemapParseError):
                    self._lastmod(value)

    def test_rejects_impossible_calendar_dates_and_times(self) -> None:
        for value in (
            "2026-02-30",
            "2026-13-01",
            "2026-01-32",
            "2026-01-15T24:00",
            "2026-01-15T10:60",
            "2026-01-15T10:00:61",
        ):
            with self.subTest(value=value):
                with self.assertRaises(SitemapParseError):
                    self._lastmod(value)

    def test_absent_lastmod_is_none(self) -> None:
        entries = parse_sitemap_urlset(sitemap(url("<loc>https://example.com/</loc>")))
        self.assertIsNone(entries[0].lastmod)


class TestPriorityEdgeCases(unittest.TestCase):
    def _priority(self, value: str) -> float | None:
        entries = parse_sitemap_urlset(
            sitemap(url(f"<loc>https://example.com/</loc><priority>{value}</priority>"))
        )
        return entries[0].priority

    def test_boundaries_and_decimals_are_accepted(self) -> None:
        cases = {
            "0": 0.0,
            "0.0": 0.0,
            "0.0000": 0.0,
            "0.5": 0.5,
            "0.25": 0.25,
            "1": 1.0,
            "1.0": 1.0,
            "1.00": 1.0,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(self._priority(value), expected)

    def test_out_of_range_is_rejected(self) -> None:
        for value in ("-0.1", "1.1", "2", "10", "1.0000001", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(SitemapParseError):
                    self._priority(value)

    def test_non_numeric_is_rejected(self) -> None:
        for value in ("high", "nan", "inf", "1e-1", "0,5", "0.5.1", "+0.5"):
            with self.subTest(value=value):
                with self.assertRaises(SitemapParseError):
                    self._priority(value)

    def test_absent_priority_is_none(self) -> None:
        entries = parse_sitemap_urlset(sitemap(url("<loc>https://example.com/</loc>")))
        self.assertIsNone(entries[0].priority)


class TestLocValidation(unittest.TestCase):
    def _parse_loc(self, loc: str) -> list[SitemapUrl]:
        return parse_sitemap_urlset(sitemap(url(f"<loc>{loc}</loc>")))

    def test_missing_loc_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(sitemap(url("<priority>0.5</priority>")))

    def test_empty_loc_is_rejected(self) -> None:
        for body in ("<loc></loc>", "<loc>   </loc>", "<loc/>"):
            with self.subTest(body=body):
                with self.assertRaises(SitemapParseError):
                    parse_sitemap_urlset(sitemap(url(body)))

    def test_duplicate_loc_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                sitemap(url("<loc>https://a.example/</loc><loc>https://b.example/</loc>"))
            )

    def test_duplicate_lastmod_and_priority_are_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                sitemap(url("<loc>https://a.example/</loc><lastmod>2026-01-01</lastmod>"
                            "<lastmod>2026-01-02</lastmod>"))
            )
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                sitemap(url("<loc>https://a.example/</loc><priority>0.1</priority>"
                            "<priority>0.2</priority>"))
            )

    def test_empty_lastmod_and_priority_are_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                sitemap(url("<loc>https://a.example/</loc><lastmod></lastmod>"))
            )
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                sitemap(url("<loc>https://a.example/</loc><priority> </priority>"))
            )

    def test_non_http_schemes_are_rejected(self) -> None:
        for loc in (
            "ftp://example.com/file",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "mailto:someone@example.com",
            "data:text/plain,hello",
        ):
            with self.subTest(loc=loc):
                with self.assertRaises(SitemapParseError):
                    self._parse_loc(loc)

    def test_relative_and_schemeless_urls_are_rejected(self) -> None:
        for loc in ("/relative/path", "example.com/page", "//example.com/x"):
            with self.subTest(loc=loc):
                with self.assertRaises(SitemapParseError):
                    self._parse_loc(loc)

    def test_http_without_host_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            self._parse_loc("https:///path-only")

    def test_length_limit_is_inclusive(self) -> None:
        prefix = "https://example.com/"
        at_limit = prefix + "a" * (MAX_URL_LENGTH - len(prefix))
        self.assertEqual(len(at_limit), MAX_URL_LENGTH)
        self.assertEqual(self._parse_loc(at_limit), [SitemapUrl(at_limit)])

        over = at_limit + "a"
        with self.assertRaises(SitemapParseError):
            self._parse_loc(over)


class TestRootAndStructure(unittest.TestCase):
    def test_empty_or_whitespace_input_is_rejected(self) -> None:
        for text in ("", "   \n\t ", BOM):
            with self.subTest(text=text):
                with self.assertRaises(SitemapParseError):
                    parse_sitemap_urlset(text)

    def test_malformed_xml_is_rejected_without_echoing_content(self) -> None:
        secret = "hunter2-secret-token"
        with self.assertRaises(SitemapParseError) as ctx:
            parse_sitemap_urlset(f"<urlset {NS}><url><loc>{secret}</url>")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn(secret, str(ctx.exception))

    def test_wrong_root_element_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                f'<sitemapindex {NS}><sitemap><loc>https://a/</loc></sitemap>'
                "</sitemapindex>"
            )

    def test_urlset_without_namespace_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                "<urlset><url><loc>https://example.com/</loc></url></urlset>"
            )

    def test_urlset_in_wrong_namespace_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(
                '<urlset xmlns="urn:other"><url><loc>https://example.com/</loc>'
                "</url></urlset>"
            )

    def test_url_without_namespace_inside_urlset_is_not_an_entry(self) -> None:
        doc = (
            f"<urlset {NS}><url><loc>https://example.com/a</loc></url>"
            "<wrapper><url><loc>https://example.com/b</loc></url></wrapper>"
            "</urlset>"
        )
        self.assertEqual(
            parse_sitemap_urlset(doc),
            [SitemapUrl("https://example.com/a")],
        )

    def test_error_names_the_offending_entry_position(self) -> None:
        body = url("<loc>https://ok.example/</loc>") + url("<priority>0.5</priority>")
        with self.assertRaises(SitemapParseError) as ctx:
            parse_sitemap_urlset(sitemap(body))
        self.assertIn("entry 2", str(ctx.exception))

    def test_entry_limit_is_enforced(self) -> None:
        body = "".join(url("<loc>https://example.com/</loc>") for _ in range(MAX_URLS))
        self.assertEqual(len(parse_sitemap_urlset(sitemap(body))), MAX_URLS)

        over = body + url("<loc>https://example.com/</loc>")
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(sitemap(over))


class TestSecurity(unittest.TestCase):
    def test_doctype_is_rejected(self) -> None:
        doc = (
            '<?xml version="1.0"?>\n<!DOCTYPE urlset [<!ENTITY a "x">]>\n'
            f"<urlset {NS}><url><loc>https://example.com/&a;</loc></url></urlset>"
        )
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(doc)

    def test_doctype_after_comment_is_rejected(self) -> None:
        doc = f"<!-- hi --><!DOCTYPE urlset><urlset {NS}/>"
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(doc)

    def test_billion_laughs_payload_is_rejected_before_expansion(self) -> None:
        doc = (
            '<?xml version="1.0"?>\n'
            "<!DOCTYPE lolz [\n"
            '  <!ENTITY lol "lol">\n'
            '  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">\n'
            "]>\n"
            f"<urlset {NS}><url><loc>https://example.com/&lol2;</loc></url></urlset>"
        )
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(doc)

    def test_undeclared_entity_reference_is_rejected(self) -> None:
        with self.assertRaises(SitemapParseError):
            parse_sitemap_urlset(sitemap(url("<loc>https://example.com/&xxe;</loc>")))


class TestInvalidInputTypes(unittest.TestCase):
    def test_bytes_are_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sitemap_urlset(FULL_SITEMAP.encode("utf-8"))  # type: ignore[arg-type]

    def test_none_is_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sitemap_urlset(None)  # type: ignore[arg-type]

    def test_parse_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SitemapParseError, ValueError))


if __name__ == "__main__":
    unittest.main()
