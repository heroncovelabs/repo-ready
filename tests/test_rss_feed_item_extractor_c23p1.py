import unittest

from repo_ready.rss_feed_item_extractor_c23p1 import (
    FeedDocument,
    FeedItem,
    RssFeedError,
    parse_rss_feed,
)

HEADER = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example Feed</title>
"""
FOOTER = """  </channel>
</rss>
"""


def feed(body: str) -> str:
    return HEADER + body + FOOTER


class TestHappyPath(unittest.TestCase):
    def test_channel_title_and_items_in_order(self) -> None:
        doc = parse_rss_feed(
            feed(
                """
    <item>
      <title>First</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Second</title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2024 00:00:00 GMT</pubDate>
    </item>
"""
            )
        )
        self.assertIsInstance(doc, FeedDocument)
        self.assertEqual(doc.channel_title, "Example Feed")
        self.assertEqual(
            doc.items,
            (
                FeedItem("First", "https://example.com/1",
                         "Mon, 01 Jan 2024 00:00:00 GMT"),
                FeedItem("Second", "https://example.com/2",
                         "Tue, 02 Jan 2024 00:00:00 GMT"),
            ),
        )

    def test_channel_without_items(self) -> None:
        doc = parse_rss_feed(feed(""))
        self.assertEqual(doc.channel_title, "Example Feed")
        self.assertEqual(doc.items, ())

    def test_item_order_is_document_order(self) -> None:
        items = "".join(
            f"<item><title>T{i}</title></item>\n" for i in range(20)
        )
        doc = parse_rss_feed(feed(items))
        self.assertEqual(
            [item.title for item in doc.items],
            [f"T{i}" for i in range(20)],
        )

    def test_deterministic_repeated_parses(self) -> None:
        text = feed("<item><title>A</title><link>x</link></item>")
        self.assertEqual(parse_rss_feed(text), parse_rss_feed(text))

    def test_bytes_input_matches_str_input(self) -> None:
        text = feed("<item><title>Bytes</title></item>")
        self.assertEqual(
            parse_rss_feed(text.encode("utf-8")), parse_rss_feed(text)
        )

    def test_bytearray_input_is_accepted(self) -> None:
        text = feed("<item><title>Bytes</title></item>")
        self.assertEqual(
            parse_rss_feed(bytearray(text.encode("utf-8"))),
            parse_rss_feed(text),
        )

    def test_non_ascii_text_is_preserved(self) -> None:
        doc = parse_rss_feed(
            feed("<item><title>Café — 日本語</title></item>")
        )
        self.assertEqual(doc.items[0].title, "Café — 日本語")

    def test_cdata_content_is_extracted(self) -> None:
        doc = parse_rss_feed(
            feed("<item><title><![CDATA[a < b & c]]></title></item>")
        )
        self.assertEqual(doc.items[0].title, "a < b & c")

    def test_standard_entity_references_are_decoded(self) -> None:
        doc = parse_rss_feed(
            feed("<item><title>Tom &amp; Jerry &lt;3&gt;</title></item>")
        )
        self.assertEqual(doc.items[0].title, "Tom & Jerry <3>")

    def test_character_references_are_decoded(self) -> None:
        doc = parse_rss_feed(feed("<item><title>&#65;&#x42;</title></item>"))
        self.assertEqual(doc.items[0].title, "AB")

    def test_text_is_stripped_of_surrounding_whitespace(self) -> None:
        doc = parse_rss_feed(
            feed("<item><title>\n   padded title \t</title></item>")
        )
        self.assertEqual(doc.items[0].title, "padded title")

    def test_mixed_content_keeps_document_order(self) -> None:
        doc = parse_rss_feed(
            feed("<item><title>one <b>two</b> three</title></item>")
        )
        self.assertEqual(doc.items[0].title, "one two three")

    def test_unknown_elements_are_ignored(self) -> None:
        doc = parse_rss_feed(
            feed(
                "<item><guid>g</guid><description>d</description>"
                "<title>Kept</title></item>"
            )
        )
        self.assertEqual(doc.items, (FeedItem("Kept", None, None),))

    def test_namespaced_elements_do_not_match_plain_names(self) -> None:
        doc = parse_rss_feed(
            feed(
                "<item><dc:date xmlns:dc='http://purl.org/dc/elements/1.1/'>"
                "2024</dc:date><title>T</title></item>"
            )
        )
        self.assertEqual(doc.items, (FeedItem("T", None, None),))

    def test_items_nested_in_other_elements_are_not_extracted(self) -> None:
        doc = parse_rss_feed(
            feed("<extra><item><title>Hidden</title></item></extra>")
        )
        self.assertEqual(doc.items, ())

    def test_channel_title_ignores_item_titles(self) -> None:
        text = """<rss version="2.0"><channel>
            <item><title>Item only</title></item>
        </channel></rss>"""
        doc = parse_rss_feed(text)
        self.assertIsNone(doc.channel_title)
        self.assertEqual(doc.items[0].title, "Item only")


class TestMissingFields(unittest.TestCase):
    def test_missing_fields_are_none(self) -> None:
        doc = parse_rss_feed(feed("<item></item>"))
        self.assertEqual(doc.items, (FeedItem(None, None, None),))

    def test_blank_fields_are_none(self) -> None:
        doc = parse_rss_feed(
            feed(
                "<item><title>   </title><link></link>"
                "<pubDate>\n</pubDate></item>"
            )
        )
        self.assertEqual(doc.items, (FeedItem(None, None, None),))

    def test_self_closing_fields_are_none(self) -> None:
        doc = parse_rss_feed(feed("<item><title/><link/></item>"))
        self.assertEqual(doc.items, (FeedItem(None, None, None),))

    def test_channel_title_missing_or_blank(self) -> None:
        missing = """<rss version="2.0"><channel></channel></rss>"""
        blank = """<rss version="2.0"><channel><title> </title></channel></rss>"""
        self.assertIsNone(parse_rss_feed(missing).channel_title)
        self.assertIsNone(parse_rss_feed(blank).channel_title)

    def test_first_occurrence_of_duplicate_field_wins(self) -> None:
        doc = parse_rss_feed(
            feed(
                "<item><title>first</title><title>second</title></item>"
            )
        )
        self.assertEqual(doc.items[0].title, "first")

    def test_partially_populated_item(self) -> None:
        doc = parse_rss_feed(
            feed("<item><link>https://example.com/only</link></item>")
        )
        self.assertEqual(
            doc.items, (FeedItem(None, "https://example.com/only", None),)
        )


class TestInvalidInput(unittest.TestCase):
    def assertRejected(self, text: str | bytes) -> None:
        with self.assertRaises(RssFeedError):
            parse_rss_feed(text)

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 1, ["<rss/>"], object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_rss_feed(value)  # type: ignore[arg-type]

    def test_empty_document_is_malformed(self) -> None:
        self.assertRejected("")
        self.assertRejected(b"")

    def test_truncated_document_is_malformed(self) -> None:
        self.assertRejected("<rss version='2.0'><channel><title>x")

    def test_mismatched_tags_are_malformed(self) -> None:
        self.assertRejected("<rss><channel></rss>")

    def test_multiple_root_elements_are_malformed(self) -> None:
        self.assertRejected("<rss><channel/></rss><rss><channel/></rss>")

    def test_text_outside_root_is_malformed(self) -> None:
        self.assertRejected("junk<rss><channel/></rss>")

    def test_invalid_bytes_are_malformed(self) -> None:
        self.assertRejected(b"\xff\xfe\x00<rss/>")

    def test_wrong_root_element_is_rejected(self) -> None:
        self.assertRejected("<feed><channel/></feed>")
        self.assertRejected("<channel><title>x</title></channel>")

    def test_missing_channel_is_rejected(self) -> None:
        self.assertRejected('<rss version="2.0"></rss>')

    def test_multiple_channels_are_rejected(self) -> None:
        self.assertRejected(
            '<rss version="2.0"><channel/><channel/></rss>'
        )

    def test_doctype_is_rejected(self) -> None:
        self.assertRejected(
            '<!DOCTYPE rss><rss version="2.0"><channel/></rss>'
        )

    def test_internal_entity_expansion_is_rejected(self) -> None:
        bomb = (
            '<!DOCTYPE rss [<!ENTITY a "aaaaaaaaaa">'
            '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
            '<rss version="2.0"><channel><item><title>&b;</title>'
            "</item></channel></rss>"
        )
        self.assertRejected(bomb)

    def test_external_entity_is_rejected(self) -> None:
        xxe = (
            '<!DOCTYPE rss [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<rss version="2.0"><channel><item><title>&xxe;</title>'
            "</item></channel></rss>"
        )
        self.assertRejected(xxe)

    def test_undeclared_entity_reference_is_rejected(self) -> None:
        self.assertRejected(
            '<rss version="2.0"><channel><item><title>&nbsp;</title>'
            "</item></channel></rss>"
        )

    def test_error_message_is_explicit_for_doctype(self) -> None:
        with self.assertRaises(RssFeedError) as ctx:
            parse_rss_feed("<!DOCTYPE rss><rss/>")
        self.assertIn("document type declarations", str(ctx.exception))

    def test_rss_feed_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(RssFeedError, ValueError))


if __name__ == "__main__":
    unittest.main()
