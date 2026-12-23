"""Tests for the RSS 2.0 feed item extractor."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.rss_feed_item_extractor_a23p1 import (
    RSSFeed,
    RSSItem,
    parse_rss_feed,
)


def _rss(channel_body: str) -> str:
    return f'<rss version="2.0"><channel>{channel_body}</channel></rss>'


def test_extracts_channel_title_and_items_in_document_order() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title> News </title>
        <link>https://example.com/</link>
        <item>
          <title>Second</title>
          <link>https://example.com/2</link>
          <pubDate>Tue, 02 Jan 2024 00:00:00 GMT</pubDate>
        </item>
        <item>
          <title>First</title>
          <link>https://example.com/1</link>
          <pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate>
        </item>
      </channel>
    </rss>
    """

    assert parse_rss_feed(xml) == RSSFeed(
        title="News",
        items=(
            RSSItem(
                "Second",
                "https://example.com/2",
                "Tue, 02 Jan 2024 00:00:00 GMT",
            ),
            RSSItem(
                "First",
                "https://example.com/1",
                "Mon, 01 Jan 2024 00:00:00 GMT",
            ),
        ),
    )


def test_channel_without_items() -> None:
    assert parse_rss_feed(_rss("<title>T</title>")) == RSSFeed("T", ())


@pytest.mark.parametrize(
    "body",
    ["<item/>", "<item><title/><link> </link><pubDate></pubDate></item>"],
)
def test_absent_or_blank_fields_are_none(body: str) -> None:
    feed = parse_rss_feed(_rss(body))

    assert feed == RSSFeed(None, (RSSItem(None, None, None),))


def test_cdata_entities_and_non_ascii_text() -> None:
    xml = _rss(
        "<title><![CDATA[A <b> & B]]></title>"
        "<item><title>Café &amp; &#233;</title>"
        "<link>https://example.com/?a=1&amp;b=2</link></item>"
    )

    feed = parse_rss_feed(xml)

    assert feed.title == "A <b> & B"
    assert feed.items == (
        RSSItem("Café & é", "https://example.com/?a=1&b=2", None),
    )


def test_namespaced_and_nested_elements_are_ignored() -> None:
    xml = (
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">'
        "<channel><image><title>Logo</title></image><title>Real</title>"
        '<item><atom:link href="x">wrong</atom:link><link>right</link>'
        "<source><title>nested</title></source></item>"
        "</channel></rss>"
    )

    assert parse_rss_feed(xml) == RSSFeed(
        "Real", (RSSItem(None, "right", None),)
    )


def test_first_repeated_element_wins_and_duplicate_items_are_kept() -> None:
    item = "<item><title>a</title><title>b</title></item>"

    feed = parse_rss_feed(_rss(f"<title>x</title><title>y</title>{item}{item}"))

    assert feed.title == "x"
    assert feed.items == (RSSItem("a", None, None),) * 2


def test_leading_bom_and_declared_encoding_are_accepted() -> None:
    xml = '\ufeff<?xml version="1.0" encoding="ISO-8859-1"?>' + _rss(
        "<title>é</title>"
    )

    assert parse_rss_feed(xml).title == "é"


def test_doctype_text_inside_cdata_is_allowed() -> None:
    feed = parse_rss_feed(_rss("<title><![CDATA[<!DOCTYPE html>]]></title>"))

    assert feed.title == "<!DOCTYPE html>"


def test_output_is_deterministic_and_immutable() -> None:
    xml = _rss("<title>T</title><item><title>a</title></item>")
    feed = parse_rss_feed(xml)

    assert feed == parse_rss_feed(xml)
    with pytest.raises(dataclasses.FrozenInstanceError):
        feed.title = "other"  # type: ignore[misc]


@pytest.mark.parametrize("value", [None, 1, b"<rss/>"])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="xml_text must be a str"):
        parse_rss_feed(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "  \n\t", "\ufeff"])
def test_empty_input_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_rss_feed(value)


@pytest.mark.parametrize(
    "value",
    [
        "not xml",
        '<rss version="2.0"><channel>',
        _rss("<title>a & b</title>"),
        _rss("<title>&undefined;</title>"),
        _rss("<dc:creator>x</dc:creator>"),
    ],
)
def test_malformed_xml_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="malformed RSS XML at line"):
        parse_rss_feed(value)


def test_lone_surrogate_is_rejected() -> None:
    with pytest.raises(ValueError, match="not valid Unicode"):
        parse_rss_feed(_rss("<title>\ud800</title>"))


def test_error_message_omits_document_content() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_rss_feed("<rss>hunter2")

    assert "hunter2" not in str(excinfo.value)


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE rss>",
        '<!DOCTYPE rss SYSTEM "file:///etc/passwd">',
        '<!-- c --><!DOCTYPE rss [<!ENTITY a "aaaa">'
        '<!ENTITY b "&a;&a;&a;&a;">]>',
    ],
)
def test_doctype_is_rejected(prolog: str) -> None:
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_rss_feed(prolog + _rss("<title>t</title>"))


@pytest.mark.parametrize(
    "value",
    [
        "<feed/>",
        '<r:rss xmlns:r="urn:x" version="2.0"><channel/></r:rss>',
    ],
)
def test_non_rss_root_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="root element"):
        parse_rss_feed(value)


@pytest.mark.parametrize("attribute", ["", ' version="0.91"', ' version="1.0"'])
def test_other_rss_versions_are_rejected(attribute: str) -> None:
    with pytest.raises(ValueError, match="unsupported RSS version"):
        parse_rss_feed(f"<rss{attribute}><channel/></rss>")


@pytest.mark.parametrize("body", ["", "<item/>", "<channel/><channel/>"])
def test_channel_count_must_be_exactly_one(body: str) -> None:
    with pytest.raises(ValueError, match="exactly one <channel>"):
        parse_rss_feed(f'<rss version="2.0">{body}</rss>')
