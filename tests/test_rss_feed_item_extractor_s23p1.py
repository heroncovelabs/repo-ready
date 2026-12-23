import dataclasses

import pytest

from repo_ready.rss_feed_item_extractor_s23p1 import FeedItem, RssFeed, parse_rss_feed

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>  Example Feed </title>
    <link>https://example.com</link>
    <item>
      <title>First</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Second</title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2024 10:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

EXPECTED_SAMPLE = RssFeed(
    channel_title="Example Feed",
    items=(
        FeedItem(
            title="First",
            link="https://example.com/1",
            pub_date="Mon, 01 Jan 2024 10:00:00 GMT",
        ),
        FeedItem(
            title="Second",
            link="https://example.com/2",
            pub_date="Tue, 02 Jan 2024 10:00:00 GMT",
        ),
    ),
)


def _feed(channel_body: str, rss_attrs: str = ' version="2.0"') -> str:
    return f"<rss{rss_attrs}><channel>{channel_body}</channel></rss>"


def test_parses_sample_from_str() -> None:
    assert parse_rss_feed(SAMPLE) == EXPECTED_SAMPLE


def test_parses_sample_from_bytes() -> None:
    assert parse_rss_feed(SAMPLE.encode("utf-8")) == EXPECTED_SAMPLE


def test_channel_title_is_stripped() -> None:
    assert parse_rss_feed(_feed("<title>  Padded  </title>")).channel_title == "Padded"


def test_items_keep_document_order() -> None:
    doc = _feed(
        "<title>T</title>"
        "<item><title>C</title></item>"
        "<item><title>A</title></item>"
        "<item><title>B</title></item>"
    )
    titles = [item.title for item in parse_rss_feed(doc).items]
    assert titles == ["C", "A", "B"]


def test_channel_without_items_gives_empty_tuple() -> None:
    feed = parse_rss_feed(_feed("<title>Quiet</title>"))
    assert feed == RssFeed(channel_title="Quiet", items=())


def test_missing_item_fields_are_none() -> None:
    doc = _feed("<title>T</title><item><link>https://x.test/a</link></item>")
    (item,) = parse_rss_feed(doc).items
    assert item == FeedItem(title=None, link="https://x.test/a", pub_date=None)


def test_blank_item_fields_are_none() -> None:
    doc = _feed(
        "<title>T</title><item><title>   </title><link></link>"
        "<pubDate>\n</pubDate></item>"
    )
    (item,) = parse_rss_feed(doc).items
    assert item == FeedItem(title=None, link=None, pub_date=None)


def test_item_fields_are_stripped() -> None:
    doc = _feed(
        "<title>T</title><item><title> Hi </title>"
        "<link>\n https://x.test \n</link><pubDate> Mon </pubDate></item>"
    )
    (item,) = parse_rss_feed(doc).items
    assert item == FeedItem(title="Hi", link="https://x.test", pub_date="Mon")


def test_only_direct_item_children_of_channel_are_read() -> None:
    doc = (
        '<rss version="2.0"><item><title>Outside</title></item>'
        "<channel><title>T</title><item><title>Inside</title></item></channel></rss>"
    )
    assert [item.title for item in parse_rss_feed(doc).items] == ["Inside"]


def test_result_and_items_are_frozen() -> None:
    feed = parse_rss_feed(SAMPLE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        feed.channel_title = "changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        feed.items[0].title = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("document", ["", "   \n\t", b"", b"  \n"])
def test_blank_document_rejected(document: str | bytes) -> None:
    with pytest.raises(ValueError, match="blank"):
        parse_rss_feed(document)


@pytest.mark.parametrize("document", [None, 42, ["<rss/>"]])
def test_non_text_document_rejected(document: object) -> None:
    with pytest.raises(ValueError, match="str or bytes"):
        parse_rss_feed(document)  # type: ignore[arg-type]


def test_malformed_xml_rejected() -> None:
    with pytest.raises(ValueError, match="not well-formed"):
        parse_rss_feed('<rss version="2.0"><channel><title>T</channel>')


def test_malformed_bytes_rejected() -> None:
    with pytest.raises(ValueError, match="not well-formed"):
        parse_rss_feed(b"<rss version='2.0'")


def test_doctype_rejected_in_str() -> None:
    doc = '<!DOCTYPE rss [<!ENTITY x "y">]>' + _feed("<title>T</title>")
    with pytest.raises(ValueError, match="DTD"):
        parse_rss_feed(doc)


def test_doctype_rejected_in_bytes() -> None:
    doc = b'<!doctype rss><rss version="2.0"><channel><title>T</title></channel></rss>'
    with pytest.raises(ValueError, match="DTD"):
        parse_rss_feed(doc)


def test_wrong_root_element_rejected() -> None:
    with pytest.raises(ValueError, match="<rss>"):
        parse_rss_feed('<feed version="2.0"><channel><title>T</title></channel></feed>')


@pytest.mark.parametrize("attrs", ["", ' version="1.0"', ' version=""', ' version="2.1"'])
def test_wrong_or_missing_version_rejected(attrs: str) -> None:
    with pytest.raises(ValueError, match="version"):
        parse_rss_feed(_feed("<title>T</title>", rss_attrs=f"{attrs}"))


def test_version_with_surrounding_space_accepted() -> None:
    feed = parse_rss_feed(_feed("<title>T</title>", rss_attrs=' version=" 2.0 "'))
    assert feed.channel_title == "T"


def test_missing_channel_rejected() -> None:
    with pytest.raises(ValueError, match="exactly one <channel>"):
        parse_rss_feed('<rss version="2.0"></rss>')


def test_two_channels_rejected() -> None:
    doc = (
        '<rss version="2.0"><channel><title>A</title></channel>'
        "<channel><title>B</title></channel></rss>"
    )
    with pytest.raises(ValueError, match="exactly one <channel>"):
        parse_rss_feed(doc)


def test_missing_channel_title_rejected() -> None:
    with pytest.raises(ValueError, match="channel must have"):
        parse_rss_feed(_feed("<item><title>I</title></item>"))


def test_blank_channel_title_rejected() -> None:
    with pytest.raises(ValueError, match="channel must have"):
        parse_rss_feed(_feed("<title>   </title>"))


def test_item_title_does_not_stand_in_for_channel_title() -> None:
    with pytest.raises(ValueError, match="channel must have"):
        parse_rss_feed(_feed("<item><title>Only item</title></item>"))
