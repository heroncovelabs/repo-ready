import dataclasses
import unittest
from unittest import mock

from repo_ready import rss_feed_item_extractor_a23p2 as rss
from repo_ready.rss_feed_item_extractor_a23p2 import RssFeed, RssItem, parse_rss_feed

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

FEED = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <atom:link href="https://example.com/feed" rel="self"/>
    <title> Example News </title>
    <link>https://example.com/</link>
    <image><title>Logo</title></image>
    <item>
      <title>Zulu &amp; friends</title>
      <link>https://example.com/z?a=1&amp;b=2</link>
      <pubDate>Tue, 22 Dec 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title><![CDATA[<b>Alpha</b>]]></title>
      <link>https://example.com/a</link>
      <pubDate>Mon, 21 Dec 2026 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


def feed(channel: str) -> str:
    return f'<rss version="2.0"><channel>{channel}</channel></rss>'


class TestExtraction(unittest.TestCase):
    def test_channel_title_and_items_in_document_order(self) -> None:
        self.assertEqual(
            parse_rss_feed(FEED),
            RssFeed(
                "Example News",
                (
                    RssItem(
                        "Zulu & friends",
                        "https://example.com/z?a=1&b=2",
                        "Tue, 22 Dec 2026 10:00:00 GMT",
                    ),
                    RssItem(
                        "<b>Alpha</b>",
                        "https://example.com/a",
                        "Mon, 21 Dec 2026 09:00:00 GMT",
                    ),
                ),
            ),
        )

    def test_absent_and_empty_elements(self) -> None:
        result = parse_rss_feed(feed("<item/><item><title/><link> </link></item>"))
        self.assertIsNone(result.title)
        self.assertEqual(
            result.items, (RssItem(None, None, None), RssItem("", "", None))
        )

    def test_channel_without_items(self) -> None:
        self.assertEqual(
            parse_rss_feed(feed("<title>T</title>")), RssFeed("T", ())
        )

    def test_first_repeated_element_wins(self) -> None:
        result = parse_rss_feed(feed("<title>a</title><title>b</title>"))
        self.assertEqual(result.title, "a")

    def test_namespaced_elements_are_ignored(self) -> None:
        result = parse_rss_feed(
            feed(
                '<item xmlns:m="urn:m"><m:title>no</m:title>'
                "<title>yes</title></item>"
                '<m:item xmlns:m="urn:m"/>'
            )
        )
        self.assertEqual(result.items, (RssItem("yes", None, None),))

    def test_nested_markup_text_is_joined(self) -> None:
        result = parse_rss_feed(feed("<title>a <em>b</em> c</title>"))
        self.assertEqual(result.title, "a b c")

    def test_results_are_frozen(self) -> None:
        result = parse_rss_feed(feed("<item/>"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.title = "x"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.items[0].link = "x"  # type: ignore[misc]


class TestEncodings(unittest.TestCase):
    def test_bytes_use_declared_encoding(self) -> None:
        for encoding in ("utf-8", "utf-16", "iso-8859-1"):
            text = f'<?xml version="1.0" encoding="{encoding}"?>' + feed(
                "<title>caf\u00e9</title>"
            )
            with self.subTest(encoding=encoding):
                result = parse_rss_feed(text.encode(encoding))
                self.assertEqual(result.title, "caf\u00e9")

    def test_str_ignores_declared_encoding(self) -> None:
        text = '<?xml version="1.0" encoding="iso-8859-1"?>' + feed(
            "<title>caf\u00e9</title>"
        )
        self.assertEqual(parse_rss_feed(text).title, "caf\u00e9")

    def test_byte_order_mark_is_tolerated(self) -> None:
        text = BOM + feed("<title>T</title>")
        self.assertEqual(parse_rss_feed(text).title, "T")
        self.assertEqual(parse_rss_feed(text.encode("utf-8")).title, "T")

    def test_bad_encodings_raise_value_error(self) -> None:
        documents = (
            b'<?xml version="1.0" encoding="no-such-codec"?><rss/>',
            feed("<title>\ud800</title>"),
            feed("<title>x</title>").encode().replace(b"x", b"\xff"),
        )
        for document in documents:
            with self.subTest(document=document):
                with self.assertRaises(ValueError):
                    parse_rss_feed(document)


class TestRejection(unittest.TestCase):
    def test_doctype_and_entities_are_rejected(self) -> None:
        external = (
            '<!DOCTYPE rss [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            + feed("<title>&x;</title>")
        )
        laughs = (
            '<!DOCTYPE rss [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]>'
            + feed("<title>&b;</title>")
        )
        for text in (external, laughs, "<!DOCTYPE rss>" + feed("")):
            for document in (text, text.encode("utf-8"), text.encode("utf-16")):
                with self.subTest(document=document):
                    with self.assertRaisesRegex(ValueError, "DOCTYPE"):
                        parse_rss_feed(document)

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        result = parse_rss_feed(feed("<title><![CDATA[<!DOCTYPE html>]]></title>"))
        self.assertEqual(result.title, "<!DOCTYPE html>")

    def test_malformed_xml_does_not_leak_content(self) -> None:
        for document in ("", "secret=hunter2", "<rss>hunter2", "<a>&hunter2;</a>"):
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, "line") as ctx:
                    parse_rss_feed(document)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_rss_2_documents_are_rejected(self) -> None:
        documents = (
            "<feed/>",
            "<rss><channel/></rss>",
            '<rss version="0.91"><channel/></rss>',
            '<rss xmlns="urn:x" version="2.0"><channel/></rss>',
        )
        for document in documents:
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, "not an RSS 2.0"):
                    parse_rss_feed(document)

    def test_channel_count_must_be_one(self) -> None:
        for body in ("", "<channel/><channel/>"):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "exactly one channel"):
                    parse_rss_feed(f'<rss version="2.0">{body}</rss>')

    def test_size_limit(self) -> None:
        document = feed("")
        with mock.patch.object(rss, "MAX_DOCUMENT_SIZE", len(document)):
            self.assertEqual(parse_rss_feed(document), RssFeed(None, ()))
            with self.assertRaisesRegex(ValueError, "too large"):
                parse_rss_feed(document + " ")

    def test_other_input_types_raise_type_error(self) -> None:
        for document in (None, bytearray(b"<rss/>")):
            with self.subTest(document=document):
                with self.assertRaises(TypeError):
                    parse_rss_feed(document)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
