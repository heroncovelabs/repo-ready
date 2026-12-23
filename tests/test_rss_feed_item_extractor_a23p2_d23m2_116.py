import dataclasses
import unittest

from repo_ready.rss_feed_item_extractor_a23p2_d23m2_116 import (
    RssFeed,
    RssItem,
    parse_rss_feed,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

FEED = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example Blog</title>
    <link>https://example.com/</link>
    <item>
      <title>First post</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>  Second post  </title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Third post</title>
    </item>
  </channel>
</rss>
"""


def wrap(channel_body: str) -> str:
    return f"<rss version=\"2.0\"><channel>{channel_body}</channel></rss>"


class TestDataclasses(unittest.TestCase):
    def test_item_is_frozen(self) -> None:
        item = RssItem(title="a", link=None, pub_date=None)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.title = "b"  # type: ignore[misc]

    def test_feed_is_frozen(self) -> None:
        feed = RssFeed(channel_title="t", items=())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            feed.channel_title = "u"  # type: ignore[misc]


class TestHappyPath(unittest.TestCase):
    def test_channel_title_and_items_in_order(self) -> None:
        feed = parse_rss_feed(FEED)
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
                RssItem(title="Third post", link=None, pub_date=None),
            ),
        )

    def test_channel_without_items_has_empty_tuple(self) -> None:
        feed = parse_rss_feed(wrap("<title>Only</title>"))
        self.assertEqual(feed, RssFeed(channel_title="Only", items=()))

    def test_channel_link_is_not_an_item_field(self) -> None:
        feed = parse_rss_feed(FEED)
        self.assertNotIn("https://example.com/", [i.link for i in feed.items])

    def test_item_title_whitespace_is_stripped(self) -> None:
        feed = parse_rss_feed(
            wrap("<title>C</title><item><title>\n  Spaced \t</title></item>")
        )
        self.assertEqual(feed.items[0].title, "Spaced")

    def test_channel_title_whitespace_is_stripped(self) -> None:
        feed = parse_rss_feed(wrap("<title>  Padded  </title>"))
        self.assertEqual(feed.channel_title, "Padded")

    def test_empty_child_elements_become_none(self) -> None:
        feed = parse_rss_feed(
            wrap(
                "<title>C</title>"
                "<item><title></title><link>   </link><pubDate/></item>"
            )
        )
        self.assertEqual(
            feed.items, (RssItem(title=None, link=None, pub_date=None),)
        )

    def test_pub_date_is_returned_verbatim(self) -> None:
        feed = parse_rss_feed(
            wrap("<title>C</title><item><pubDate>not a date</pubDate></item>")
        )
        self.assertEqual(feed.items[0].pub_date, "not a date")

    def test_bom_prefix_is_accepted(self) -> None:
        feed = parse_rss_feed(BOM + FEED)
        self.assertEqual(feed.channel_title, "Example Blog")
        self.assertEqual(len(feed.items), 3)

    def test_namespaced_elements_are_matched(self) -> None:
        text = (
            '<rss xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<channel><dc:title>NS</dc:title>"
            "<item><title>T</title></item></channel></rss>"
        )
        feed = parse_rss_feed(text)
        self.assertEqual(feed.channel_title, "NS")
        self.assertEqual(feed.items[0].title, "T")

    def test_nested_items_are_not_collected(self) -> None:
        feed = parse_rss_feed(
            wrap(
                "<title>C</title>"
                "<image><item><title>nested</title></item></image>"
                "<item><title>direct</title></item>"
            )
        )
        self.assertEqual([i.title for i in feed.items], ["direct"])

    def test_items_outside_channel_are_ignored(self) -> None:
        feed = parse_rss_feed(
            "<rss><item><title>x</title></item>"
            "<channel><title>C</title></channel></rss>"
        )
        self.assertEqual(feed.items, ())

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_rss_feed(FEED), parse_rss_feed(FEED))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"<rss/>", 42):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_rss_feed(bad)  # type: ignore[arg-type]

    def test_empty_input_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_rss_feed("")

    def test_whitespace_only_input_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_rss_feed(" \n\t ")

    def test_bom_only_input_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_rss_feed(BOM)

    def test_doctype_is_rejected(self) -> None:
        text = (
            '<!DOCTYPE rss [<!ENTITY x "boom">]>'
            "<rss><channel><title>&x;</title></channel></rss>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_rss_feed(text)

    def test_doctype_after_xml_declaration_is_rejected(self) -> None:
        text = '<?xml version="1.0"?>\n<!DOCTYPE rss><rss/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_rss_feed(text)

    def test_malformed_xml_raises_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_rss_feed("<rss><channel><title>secret-token</title></rss")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_wrong_root_element_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "<rss>"):
            parse_rss_feed("<feed><channel><title>C</title></channel></feed>")

    def test_missing_channel_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no <channel>"):
            parse_rss_feed('<rss version="2.0"><title>C</title></rss>')

    def test_missing_channel_title_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty <title>"):
            parse_rss_feed(wrap("<item><title>T</title></item>"))

    def test_blank_channel_title_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty <title>"):
            parse_rss_feed(wrap("<title>   </title>"))


if __name__ == "__main__":
    unittest.main()
