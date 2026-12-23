import unittest

from repo_ready.rss_feed_item_extractor_a23p1_d23m2_007 import (
    RssFeed,
    RssItem,
    parse_rss_feed,
)

FULL_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title> Example Blog </title>
    <link>https://example.com/</link>
    <description>Posts</description>
    <item>
      <title>First post</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate>
      <description>ignored</description>
    </item>
    <item>
      <title>Second post</title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2024 10:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


class TestHappyPaths(unittest.TestCase):
    def test_channel_title_and_items_in_order(self) -> None:
        feed = parse_rss_feed(FULL_FEED)
        self.assertEqual(feed.channel_title, "Example Blog")
        self.assertEqual(
            feed.items,
            (
                RssItem(
                    title="First post",
                    link="https://example.com/1",
                    pub_date="Mon, 01 Jan 2024 10:00:00 GMT",
                ),
                RssItem(
                    title="Second post",
                    link="https://example.com/2",
                    pub_date="Tue, 02 Jan 2024 10:00:00 GMT",
                ),
            ),
        )

    def test_result_types(self) -> None:
        feed = parse_rss_feed(FULL_FEED)
        self.assertIsInstance(feed, RssFeed)
        self.assertIsInstance(feed.items, tuple)
        self.assertIsInstance(feed.items[0], RssItem)

    def test_channel_without_items(self) -> None:
        feed = parse_rss_feed(
            "<rss version='2.0'><channel><title>Empty</title></channel></rss>"
        )
        self.assertEqual(feed, RssFeed(channel_title="Empty", items=()))

    def test_repeated_parse_is_deterministic(self) -> None:
        self.assertEqual(parse_rss_feed(FULL_FEED), parse_rss_feed(FULL_FEED))

    def test_cdata_text_is_read(self) -> None:
        xml = (
            "<rss><channel><title><![CDATA[A & B <news>]]></title>"
            "<item><title><![CDATA[Hi]]></title></item></channel></rss>"
        )
        feed = parse_rss_feed(xml)
        self.assertEqual(feed.channel_title, "A & B <news>")
        self.assertEqual(feed.items[0].title, "Hi")

    def test_entities_are_unescaped_in_text(self) -> None:
        xml = (
            "<rss><channel><item><title>Tom &amp; Jerry &lt;3</title>"
            "</item></channel></rss>"
        )
        self.assertEqual(parse_rss_feed(xml).items[0].title, "Tom & Jerry <3")

    def test_bom_is_ignored(self) -> None:
        feed = parse_rss_feed("\ufeff" + FULL_FEED)
        self.assertEqual(feed.channel_title, "Example Blog")

    def test_namespaced_elements_are_matched_by_local_name(self) -> None:
        xml = (
            '<rss xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<channel><title>NS</title>"
            "<item><title>T</title><dc:creator>skip</dc:creator></item>"
            "</channel></rss>"
        )
        feed = parse_rss_feed(xml)
        self.assertEqual(feed.channel_title, "NS")
        self.assertEqual(feed.items[0], RssItem(title="T", link=None, pub_date=None))

    def test_surrounding_whitespace_and_comments_are_tolerated(self) -> None:
        xml = "  <!-- c -->\n<rss><!-- x --><channel><title>T</title></channel></rss>\n"
        self.assertEqual(parse_rss_feed(xml).channel_title, "T")


class TestEdgeCases(unittest.TestCase):
    def test_missing_channel_title_is_none(self) -> None:
        feed = parse_rss_feed("<rss><channel><item><title>A</title></item></channel></rss>")
        self.assertIsNone(feed.channel_title)

    def test_blank_channel_title_is_none(self) -> None:
        feed = parse_rss_feed("<rss><channel><title>   </title></channel></rss>")
        self.assertIsNone(feed.channel_title)

    def test_item_missing_fields_are_none(self) -> None:
        feed = parse_rss_feed("<rss><channel><item/></channel></rss>")
        self.assertEqual(feed.items, (RssItem(title=None, link=None, pub_date=None),))

    def test_blank_item_fields_are_none(self) -> None:
        xml = (
            "<rss><channel><item><title>  </title>"
            "<link></link><pubDate>\n\t</pubDate></item></channel></rss>"
        )
        self.assertEqual(
            parse_rss_feed(xml).items,
            (RssItem(title=None, link=None, pub_date=None),),
        )

    def test_values_are_stripped(self) -> None:
        xml = (
            "<rss><channel><item><title>\n  Padded \t</title>"
            "<link> https://x.test/a </link></item></channel></rss>"
        )
        item = parse_rss_feed(xml).items[0]
        self.assertEqual(item.title, "Padded")
        self.assertEqual(item.link, "https://x.test/a")

    def test_only_direct_children_of_item_are_used(self) -> None:
        xml = (
            "<rss><channel><item>"
            "<source><title>Nested</title></source>"
            "</item></channel></rss>"
        )
        self.assertEqual(
            parse_rss_feed(xml).items,
            (RssItem(title=None, link=None, pub_date=None),),
        )

    def test_channel_title_ignores_item_titles(self) -> None:
        xml = (
            "<rss><channel><item><title>Item</title></item></channel></rss>"
        )
        self.assertIsNone(parse_rss_feed(xml).channel_title)

    def test_first_duplicate_child_wins(self) -> None:
        xml = (
            "<rss><channel><item>"
            "<title>one</title><title>two</title>"
            "</item></channel></rss>"
        )
        self.assertEqual(parse_rss_feed(xml).items[0].title, "one")

    def test_non_item_channel_children_are_skipped(self) -> None:
        xml = (
            "<rss><channel><image><title>img</title></image>"
            "<item><title>only</title></item></channel></rss>"
        )
        feed = parse_rss_feed(xml)
        self.assertIsNone(feed.channel_title)
        self.assertEqual([i.title for i in feed.items], ["only"])

    def test_items_outside_channel_are_ignored(self) -> None:
        xml = "<rss><item><title>x</title></item><channel/></rss>"
        self.assertEqual(parse_rss_feed(xml), RssFeed(channel_title=None, items=()))

    def test_first_channel_is_used(self) -> None:
        xml = (
            "<rss><channel><title>A</title></channel>"
            "<channel><title>B</title></channel></rss>"
        )
        self.assertEqual(parse_rss_feed(xml).channel_title, "A")

    def test_many_items_keep_order(self) -> None:
        items = "".join(f"<item><title>t{i}</title></item>" for i in range(50))
        feed = parse_rss_feed(f"<rss><channel>{items}</channel></rss>")
        self.assertEqual([i.title for i in feed.items], [f"t{i}" for i in range(50)])


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, b"<rss/>", 1):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_rss_feed(value)  # type: ignore[arg-type]

    def test_empty_input_raises(self) -> None:
        for value in ("", "   \n\t"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_rss_feed(value)

    def test_malformed_xml_raises_without_echoing_content(self) -> None:
        secret = "SECRET-TOKEN-123"
        with self.assertRaises(ValueError) as ctx:
            parse_rss_feed(f"<rss><channel><title>{secret}</channel>")
        self.assertIn("malformed RSS XML", str(ctx.exception))
        self.assertNotIn(secret, str(ctx.exception))

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE rss [<!ENTITY a "x">]><rss><channel/></rss>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_rss_feed(xml)

    def test_doctype_after_comment_is_rejected(self) -> None:
        xml = '<?xml version="1.0"?>\n<!-- c -->\n<!DOCTYPE rss><rss><channel/></rss>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_rss_feed(xml)

    def test_entity_bomb_is_rejected_before_expansion(self) -> None:
        xml = (
            '<!DOCTYPE rss [<!ENTITY a "aaaaaaaaaa">'
            '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
            "<rss><channel><title>&b;</title></channel></rss>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_rss_feed(xml)

    def test_undefined_entity_is_malformed(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_rss_feed("<rss><channel><title>&nope;</title></channel></rss>")

    def test_wrong_root_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "<rss>"):
            parse_rss_feed("<feed><entry/></feed>")

    def test_missing_channel_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "<channel>"):
            parse_rss_feed("<rss version='2.0'></rss>")

    def test_plain_text_is_malformed(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_rss_feed("not xml at all")


if __name__ == "__main__":
    unittest.main()
