import pytest

from repo_ready.rss_feed_item_extractor_a23p1_d23m2_127 import (
    RssFeed,
    RssItem,
    RssParseError,
    parse_rss_feed,
)

FULL = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>  Example Feed  </title>
    <link>https://example.com</link>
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
  </channel>
</rss>
"""


def test_full_document_extracts_channel_and_ordered_items() -> None:
    feed = parse_rss_feed(FULL)
    assert feed == RssFeed(
        channel_title="Example Feed",
        items=(
            RssItem("First", "https://example.com/1", "Mon, 01 Jan 2024 00:00:00 GMT"),
            RssItem("Second", "https://example.com/2", "Tue, 02 Jan 2024 00:00:00 GMT"),
        ),
    )


def test_bytes_input_matches_str_input() -> None:
    assert parse_rss_feed(FULL.encode("utf-8")) == parse_rss_feed(FULL)


def test_channel_without_items_gives_empty_tuple() -> None:
    feed = parse_rss_feed("<rss><channel><title>T</title></channel></rss>")
    assert feed.channel_title == "T"
    assert feed.items == ()


def test_missing_channel_title_is_none() -> None:
    feed = parse_rss_feed("<rss><channel><item><title>x</title></item></channel></rss>")
    assert feed.channel_title is None
    assert feed.items == (RssItem("x", None, None),)


def test_blank_channel_title_is_none() -> None:
    feed = parse_rss_feed("<rss><channel><title>   </title></channel></rss>")
    assert feed.channel_title is None


def test_empty_title_element_is_none() -> None:
    feed = parse_rss_feed("<rss><channel><title/></channel></rss>")
    assert feed.channel_title is None


def test_item_missing_fields_are_none() -> None:
    xml = "<rss><channel><item><link>  https://a  </link></item></channel></rss>"
    feed = parse_rss_feed(xml)
    assert feed.items == (RssItem(None, "https://a", None),)


def test_item_blank_fields_are_none() -> None:
    xml = (
        "<rss><channel><item><title> </title><link></link>"
        "<pubDate>\n</pubDate></item></channel></rss>"
    )
    assert parse_rss_feed(xml).items == (RssItem(None, None, None),)


def test_items_keep_document_order() -> None:
    xml = (
        "<rss><channel>"
        "<item><title>c</title></item>"
        "<item><title>a</title></item>"
        "<item><title>b</title></item>"
        "</channel></rss>"
    )
    titles = [item.title for item in parse_rss_feed(xml).items]
    assert titles == ["c", "a", "b"]


def test_nested_item_elements_are_ignored() -> None:
    xml = (
        "<rss><channel><title>T</title>"
        "<image><item><title>not me</title></item></image>"
        "<item><title>yes</title></item>"
        "</channel></rss>"
    )
    assert parse_rss_feed(xml).items == (RssItem("yes", None, None),)


def test_channel_title_not_taken_from_item_title() -> None:
    xml = "<rss><channel><item><title>inner</title></item></channel></rss>"
    assert parse_rss_feed(xml).channel_title is None


def test_entity_text_is_decoded() -> None:
    xml = "<rss><channel><item><title>A &amp; B</title></item></channel></rss>"
    assert parse_rss_feed(xml).items[0].title == "A & B"


def test_cdata_title_is_returned() -> None:
    xml = "<rss><channel><item><title><![CDATA[<b>hi</b>]]></title></item></channel></rss>"
    assert parse_rss_feed(xml).items[0].title == "<b>hi</b>"


@pytest.mark.parametrize("value", [None, 1, ["<rss/>"]])
def test_non_string_input_rejected(value: object) -> None:
    with pytest.raises(RssParseError, match="must be str or bytes"):
        parse_rss_feed(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "   \n\t", b"", b" \n"])
def test_empty_input_rejected(value: object) -> None:
    with pytest.raises(RssParseError, match="empty"):
        parse_rss_feed(value)  # type: ignore[arg-type]


def test_malformed_xml_rejected() -> None:
    with pytest.raises(RssParseError, match="malformed XML"):
        parse_rss_feed("<rss><channel></rss>")


def test_doctype_rejected() -> None:
    xml = '<!DOCTYPE rss [<!ENTITY x "y">]><rss><channel/></rss>'
    with pytest.raises(RssParseError, match="not allowed"):
        parse_rss_feed(xml)


def test_entity_expansion_bomb_rejected() -> None:
    xml = (
        '<!DOCTYPE rss [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
        "<rss><channel><title>&b;</title></channel></rss>"
    )
    with pytest.raises(RssParseError, match="not allowed"):
        parse_rss_feed(xml)


def test_wrong_root_element_rejected() -> None:
    with pytest.raises(RssParseError, match="root element must be 'rss'"):
        parse_rss_feed("<feed><channel/></feed>")


def test_missing_channel_rejected() -> None:
    with pytest.raises(RssParseError, match="missing 'channel'"):
        parse_rss_feed("<rss version='2.0'><title>T</title></rss>")


def test_error_is_value_error_subclass() -> None:
    assert issubclass(RssParseError, ValueError)
