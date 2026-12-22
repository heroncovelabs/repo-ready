import unittest

from repo_ready.rss_feed_item_extractor import (
    RssFeed,
    RssItem,
    RssParseError,
    parse_rss,
)

BASIC = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title> My Feed </title>
<item><title>B</title><link>http://x/b</link><pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate></item>
<item><title>A</title></item>
<item><link>http://x/c</link><title><![CDATA[C & d]]></title><pubDate> </pubDate></item>
</channel></rss>"""


class TestParseRss(unittest.TestCase):
    def test_happy_path_order_and_fields(self) -> None:
        feed = parse_rss(BASIC)
        self.assertIsInstance(feed, RssFeed)
        self.assertEqual(feed.title, "My Feed")
        self.assertEqual(
            feed.items,
            (
                RssItem("B", "http://x/b", "Mon, 01 Jan 2024 00:00:00 GMT"),
                RssItem("A", None, None),
                RssItem("C & d", "http://x/c", None),
            ),
        )

    def test_bytes_input_and_determinism(self) -> None:
        self.assertEqual(parse_rss(BASIC.encode("utf-8")), parse_rss(BASIC))

    def test_no_items(self) -> None:
        feed = parse_rss('<rss version="2.0"><channel><title>T</title></channel></rss>')
        self.assertEqual(feed.items, ())

    def test_nested_title_not_taken_from_image(self) -> None:
        xml = (
            '<rss version="2.0"><channel><image><title>IMG</title></image>'
            "<title>Real</title></channel></rss>"
        )
        self.assertEqual(parse_rss(xml).title, "Real")

    def test_unicode(self) -> None:
        xml = '<rss version="2.0"><channel><title>Ünï</title></channel></rss>'
        self.assertEqual(parse_rss(xml).title, "Ünï")

    def test_errors(self) -> None:
        bad = [
            "",
            "   ",
            "<rss",
            "<feed/>",
            '<rss version="1.0"><channel><title>T</title></channel></rss>',
            "<rss><channel><title>T</title></channel></rss>",
            '<rss version="2.0"></rss>',
            '<rss version="2.0"><channel></channel></rss>',
            '<rss version="2.0"><channel><title> </title></channel></rss>',
            '<rss version="2.0"><channel><title>T</title></channel>'
            "<channel><title>U</title></channel></rss>",
        ]
        for doc in bad:
            with self.subTest(doc=doc):
                with self.assertRaises(RssParseError):
                    parse_rss(doc)

    def test_non_string_input(self) -> None:
        with self.assertRaises(RssParseError):
            parse_rss(None)  # type: ignore[arg-type]

    def test_doctype_and_entities_rejected(self) -> None:
        doc = (
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e "boom">]>'
            '<rss version="2.0"><channel><title>&e;</title></channel></rss>'
        )
        with self.assertRaises(RssParseError):
            parse_rss(doc)
        with self.assertRaises(RssParseError):
            parse_rss(doc.encode("utf-8"))
        with self.assertRaises(RssParseError):
            parse_rss(doc.replace("DOCTYPE", "doctype"))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RssParseError, ValueError))


if __name__ == "__main__":
    unittest.main()
