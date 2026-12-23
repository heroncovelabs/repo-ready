import dataclasses
import unittest

from repo_ready.rss_feed_item_extractor_n23p1 import RssFeed, RssItem, parse_rss_feed


def _feed(channel_body: str, rss_attrs: str = 'version="2.0"') -> str:
    return f"<rss {rss_attrs}><channel>{channel_body}</channel></rss>"


class TestHappyPath(unittest.TestCase):
    def test_extracts_channel_title_and_items_in_order(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example News</title>
    <link>https://example.com/</link>
    <description>Latest stories</description>
    <item>
      <title>Second story</title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>First story</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2024 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>"""
        self.assertEqual(
            parse_rss_feed(xml),
            RssFeed(
                channel_title="Example News",
                items=(
                    RssItem(
                        title="Second story",
                        link="https://example.com/2",
                        pub_date="Tue, 02 Jan 2024 10:00:00 GMT",
                    ),
                    RssItem(
                        title="First story",
                        link="https://example.com/1",
                        pub_date="Mon, 01 Jan 2024 09:00:00 GMT",
                    ),
                ),
            ),
        )

    def test_channel_without_items(self) -> None:
        feed = parse_rss_feed(_feed("<title>Empty</title>"))
        self.assertEqual(feed, RssFeed(channel_title="Empty", items=()))

    def test_result_is_deterministic_and_immutable(self) -> None:
        xml = _feed("<title>T</title><item><title>a</title></item>")
        first = parse_rss_feed(xml)
        self.assertEqual(first, parse_rss_feed(xml))
        self.assertIsInstance(first.items, tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.channel_title = "changed"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.items[0].title = "changed"  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_missing_item_fields_are_none(self) -> None:
        feed = parse_rss_feed(
            _feed(
                "<title>T</title>"
                "<item><description>only a description</description></item>"
                "<item><link>https://example.com/x</link></item>"
            )
        )
        self.assertEqual(
            feed.items,
            (
                RssItem(title=None, link=None, pub_date=None),
                RssItem(title=None, link="https://example.com/x", pub_date=None),
            ),
        )

    def test_blank_item_fields_are_none(self) -> None:
        feed = parse_rss_feed(
            _feed("<title>T</title><item><title>  </title><link/><pubDate>\n</pubDate></item>")
        )
        self.assertEqual(feed.items, (RssItem(title=None, link=None, pub_date=None),))

    def test_text_is_stripped(self) -> None:
        feed = parse_rss_feed(
            _feed(
                "<title>\n  Padded  \n</title>"
                "<item><title>  Hello  </title><link>\n https://e.com/ \n</link>"
                "<pubDate> Mon, 01 Jan 2024 00:00:00 +0000 </pubDate></item>"
            )
        )
        self.assertEqual(feed.channel_title, "Padded")
        self.assertEqual(
            feed.items[0],
            RssItem(title="Hello", link="https://e.com/", pub_date="Mon, 01 Jan 2024 00:00:00 +0000"),
        )

    def test_entities_and_cdata_are_decoded(self) -> None:
        feed = parse_rss_feed(
            _feed(
                "<title>Tom &amp; Jerry</title>"
                "<item><title><![CDATA[<b>Bold</b> & brave]]></title>"
                "<link>https://e.com/?a=1&amp;b=2</link></item>"
            )
        )
        self.assertEqual(feed.channel_title, "Tom & Jerry")
        self.assertEqual(feed.items[0].title, "<b>Bold</b> & brave")
        self.assertEqual(feed.items[0].link, "https://e.com/?a=1&b=2")

    def test_unicode_and_leading_bom(self) -> None:
        feed = parse_rss_feed("\N{ZERO WIDTH NO-BREAK SPACE}" + _feed("<title>Café ☕</title><item><title>日本語</title></item>"))
        self.assertEqual(feed.channel_title, "Café ☕")
        self.assertEqual(feed.items[0].title, "日本語")

    def test_first_duplicate_child_wins(self) -> None:
        feed = parse_rss_feed(
            _feed(
                "<title>T</title>"
                "<item><title>one</title><title>two</title>"
                "<link>https://e.com/1</link><link>https://e.com/2</link></item>"
            )
        )
        self.assertEqual(feed.items[0].title, "one")
        self.assertEqual(feed.items[0].link, "https://e.com/1")

    def test_namespaced_elements_are_ignored(self) -> None:
        xml = (
            '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><channel>'
            '<atom:link href="https://e.com/feed" rel="self"/>'
            "<title>T</title>"
            "<item><atom:title>ignored</atom:title><dc:date>2024-01-01</dc:date>"
            '<atom:link href="https://e.com/atom"/><link>https://e.com/rss</link></item>'
            "</channel></rss>"
        )
        feed = parse_rss_feed(xml)
        self.assertEqual(feed.items, (RssItem(title=None, link="https://e.com/rss", pub_date=None),))

    def test_only_direct_channel_items_are_returned(self) -> None:
        feed = parse_rss_feed(
            _feed(
                "<title>T</title>"
                "<item><title>top</title></item>"
                "<wrapper><item><title>nested</title></item></wrapper>"
            )
        )
        self.assertEqual([item.title for item in feed.items], ["top"])

    def test_item_title_does_not_leak_into_channel_title(self) -> None:
        feed = parse_rss_feed(_feed("<item><title>item</title></item><title>Channel</title>"))
        self.assertEqual(feed.channel_title, "Channel")

    def test_pub_date_is_not_interpreted(self) -> None:
        feed = parse_rss_feed(_feed("<title>T</title><item><pubDate>not a date</pubDate></item>"))
        self.assertEqual(feed.items[0].pub_date, "not a date")

    def test_comments_and_processing_instructions_allowed(self) -> None:
        xml = (
            '<?xml version="1.0"?><!-- generated --><?xml-stylesheet href="s.xsl"?>'
            + _feed("<!-- c --><title>T</title><item><title>a<!-- x --></title></item>")
        )
        feed = parse_rss_feed(xml)
        self.assertEqual(feed, RssFeed(channel_title="T", items=(RssItem("a", None, None),)))


class TestErrors(unittest.TestCase):
    def assert_value_error(self, xml: str, fragment: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_rss_feed(xml)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (None, b"<rss/>", 42, ["<rss/>"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_rss_feed(value)  # type: ignore[arg-type]

    def test_empty_input(self) -> None:
        for value in ("", "   \n\t", "\N{ZERO WIDTH NO-BREAK SPACE}"):
            with self.subTest(value=value):
                self.assert_value_error(value, "empty")

    def test_malformed_xml(self) -> None:
        self.assert_value_error('<rss version="2.0"><channel>', "malformed RSS XML at line 1")

    def test_malformed_error_does_not_echo_content(self) -> None:
        secret = "hunter2"
        with self.assertRaises(ValueError) as ctx:
            parse_rss_feed(f'<rss version="2.0"><channel><title>{secret}</title>')
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIsNone(ctx.exception.__cause__)

    def test_doctype_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n<!-- c -->\n'
            '<!DOCTYPE rss [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            + _feed("<title>&b;</title>")
        )
        self.assert_value_error(xml, "DOCTYPE")

    def test_external_entity_rejected(self) -> None:
        xml = '<!DOCTYPE rss SYSTEM "file:///etc/passwd">' + _feed("<title>T</title>")
        self.assert_value_error(xml, "DOCTYPE")

    def test_undefined_entity_is_malformed(self) -> None:
        self.assert_value_error(_feed("<title>&undefined;</title>"), "malformed")

    def test_wrong_root_element(self) -> None:
        for xml in (
            '<feed version="2.0"><channel><title>T</title></channel></feed>',
            '<rss:rss xmlns:rss="urn:x" version="2.0"><channel><title>T</title></channel></rss:rss>',
        ):
            with self.subTest(xml=xml):
                self.assert_value_error(xml, "root element must be <rss>")

    def test_wrong_or_missing_version(self) -> None:
        for attrs in ("", 'version="0.91"', 'version="2"', 'version=" 2.0"'):
            with self.subTest(attrs=attrs):
                self.assert_value_error(_feed("<title>T</title>", rss_attrs=attrs), "version")

    def test_missing_channel(self) -> None:
        self.assert_value_error('<rss version="2.0"></rss>', "found 0")

    def test_multiple_channels(self) -> None:
        xml = (
            '<rss version="2.0"><channel><title>A</title></channel>'
            "<channel><title>B</title></channel></rss>"
        )
        self.assert_value_error(xml, "found 2")

    def test_missing_or_blank_channel_title(self) -> None:
        for body in ("", "<title/>", "<title>  </title>", "<item><title>only item</title></item>"):
            with self.subTest(body=body):
                self.assert_value_error(_feed(body), "<channel> must have a non-empty <title>")


if __name__ == "__main__":
    unittest.main()
