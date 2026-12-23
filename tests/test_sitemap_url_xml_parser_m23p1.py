"""Tests for the sitemap ``urlset`` parser."""

from __future__ import annotations

import pytest

from repo_ready.sitemap_url_xml_parser_m23p1 import (
    SITEMAP_NAMESPACE,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap,
)


def _urlset(body: str) -> str:
    return f'<urlset xmlns="{SITEMAP_NAMESPACE}">{body}</urlset>'


def test_parses_all_fields_in_document_order() -> None:
    document = '<?xml version="1.0" encoding="UTF-8"?>\n' + _urlset(
        "<url><loc>https://example.com/b</loc><lastmod>2024-05-01</lastmod>"
        "<changefreq>daily</changefreq><priority>0.8</priority></url>"
        "<url><loc>\n  https://example.com/a?x=1&amp;y=2\n</loc></url>"
    )
    expected = (
        SitemapUrl("https://example.com/b", "2024-05-01", 0.8),
        SitemapUrl("https://example.com/a?x=1&y=2"),
    )
    assert parse_sitemap(document) == expected
    assert parse_sitemap(document.encode("utf-8")) == expected


@pytest.mark.parametrize(
    "document",
    [
        "<urlset><url><loc>u</loc></url></urlset>",
        f'<s:urlset xmlns:s="{SITEMAP_NAMESPACE}"><s:url><s:loc>u</s:loc></s:url></s:urlset>',
        "\ufeff<urlset><url><loc>u</loc></url></urlset>",
        b"\xef\xbb\xbf<urlset><url><loc>u</loc></url></urlset>",
        "<urlset><url><loc><![CDATA[u]]></loc></url></urlset>",
    ],
)
def test_accepted_document_variants(document: str | bytes) -> None:
    assert parse_sitemap(document) == (SitemapUrl("u"),)


def test_honours_declared_byte_encoding() -> None:
    document = (
        '<?xml version="1.0" encoding="ISO-8859-1"?>'
        "<urlset><url><loc>caf\u00e9</loc></url></urlset>"
    ).encode("iso-8859-1")
    assert parse_sitemap(document) == (SitemapUrl("caf\u00e9"),)


def test_ignores_extensions_and_nested_urls() -> None:
    document = (
        f'<urlset xmlns="{SITEMAP_NAMESPACE}" xmlns:i="urn:image">'
        "<url><i:image><i:loc>img</i:loc></i:image><loc>page</loc></url>"
        "<i:url><i:loc>other</i:loc></i:url>"
        "<wrapper><url><loc>nested</loc></url></wrapper>"
        "</urlset>"
    )
    assert parse_sitemap(document) == (SitemapUrl("page"),)


def test_keeps_duplicate_entries() -> None:
    entry = "<url><loc>u</loc></url>"
    assert parse_sitemap(_urlset(entry * 2)) == (SitemapUrl("u"), SitemapUrl("u"))


@pytest.mark.parametrize("document", [_urlset(""), "<urlset/>"])
def test_empty_urlset(document: str) -> None:
    assert parse_sitemap(document) == ()


def test_empty_optional_fields_are_none() -> None:
    document = _urlset("<url><loc>u</loc><lastmod> </lastmod><priority/></url>")
    assert parse_sitemap(document) == (SitemapUrl("u"),)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", 0.0), ("0.0", 0.0), (".5", 0.5), ("1.", 1.0), ("1.0", 1.0), (" 0.3 ", 0.3)],
)
def test_valid_priority(text: str, expected: float) -> None:
    document = _urlset(f"<url><loc>u</loc><priority>{text}</priority></url>")
    assert parse_sitemap(document)[0].priority == expected


@pytest.mark.parametrize("text", ["1.1", "-0.1", "high", "nan", "inf", "1e-1", "0_1"])
def test_invalid_priority(text: str) -> None:
    document = _urlset(f"<url><loc>u</loc><priority>{text}</priority></url>")
    with pytest.raises(SitemapParseError, match="url entry 1 has a <priority>"):
        parse_sitemap(document)


@pytest.mark.parametrize("entry", ["<url/>", "<url><loc/></url>", "<url><loc>  </loc></url>"])
def test_missing_or_empty_loc(entry: str) -> None:
    document = _urlset("<url><loc>ok</loc></url>" + entry)
    with pytest.raises(SitemapParseError, match="url entry 2 has a missing or empty <loc>"):
        parse_sitemap(document)


@pytest.mark.parametrize("name", ["loc", "lastmod", "priority"])
def test_repeated_field(name: str) -> None:
    extra = f"<{name}>1</{name}>" * 2
    base = "" if name == "loc" else "<loc>u</loc>"
    with pytest.raises(SitemapParseError, match=f"more than one <{name}>"):
        parse_sitemap(_urlset(f"<url>{base}{extra}</url>"))


def test_elements_inside_field() -> None:
    with pytest.raises(SitemapParseError, match="elements inside <loc>"):
        parse_sitemap(_urlset("<url><loc>a<b/>c</loc></url>"))


@pytest.mark.parametrize(
    "document",
    [
        "<sitemapindex/>",
        '<urlset xmlns="urn:other"/>',
        "<html><urlset/></html>",
    ],
)
def test_wrong_root(document: str) -> None:
    with pytest.raises(SitemapParseError, match="not a sitemap <urlset>"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    "document",
    [
        '<!DOCTYPE urlset [<!ENTITY a "secret">]><urlset><url><loc>&a;</loc></url></urlset>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE urlset SYSTEM "file:///etc/passwd"><urlset/>',
        "<!DOCTYPE urlset><urlset/>".encode("utf-16"),
    ],
)
def test_doctype_rejected(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="DOCTYPE"):
        parse_sitemap(document)


def test_doctype_text_in_comment_is_allowed() -> None:
    assert parse_sitemap("<!-- <!DOCTYPE x> --><urlset/>") == ()


@pytest.mark.parametrize("document", ["", "   ", b"", "<urlset>", "not xml", "<urlset/><urlset/>"])
def test_malformed_xml(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="malformed sitemap XML at line"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    "document",
    [
        "<urlset><a:b/></urlset>",
        b"<urlset><a:b/></urlset>",
        '<urlset><url a:b="1"><loc>u</loc></url></urlset>',
        "<a:urlset/>",
        '<urlset xmlns:a="urn:x" xmlns:b="urn:x"><url a:c="1" b:c="2"/></urlset>',
    ],
)
def test_namespace_invalid_xml(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="malformed sitemap XML at line 1"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    "document",
    [b'<?xml version="1.0" encoding="no-such-codec"?><urlset/>', "<urlset>\ud800</urlset>"],
)
def test_unsupported_encoding(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="unsupported encoding"):
        parse_sitemap(document)


def test_error_does_not_echo_content() -> None:
    with pytest.raises(ValueError) as info:
        parse_sitemap("<urlset><token-hunter2></urlset>")
    assert "hunter2" not in str(info.value)


@pytest.mark.parametrize("document", [None, 1, bytearray(b"<urlset/>")])
def test_wrong_type(document: object) -> None:
    with pytest.raises(TypeError, match="str or bytes"):
        parse_sitemap(document)  # type: ignore[arg-type]
