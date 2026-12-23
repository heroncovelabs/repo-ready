import pytest

from repo_ready.sitemap_url_xml_parser_s23p1 import (
    MAX_LOC_LENGTH,
    MAX_URLS,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap_urlset,
)

NS = "http://www.sitemaps.org/schemas/sitemap/0.9"


def urlset(body: str, xmlns: str = f' xmlns="{NS}"') -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset{xmlns}>{body}</urlset>'


def url(loc: str = "https://example.com/", extra: str = "") -> str:
    return f"<url><loc>{loc}</loc>{extra}</url>"


# --- happy paths -----------------------------------------------------------


def test_parses_all_fields_in_document_order() -> None:
    doc = urlset(
        url("https://example.com/", "<lastmod>2024-01-15</lastmod>"
            "<changefreq>daily</changefreq><priority>1.0</priority>")
        + url("https://example.com/about", "<priority>0.5</priority>")
        + url("http://example.com/blog?page=2&amp;sort=new")
    )
    assert parse_sitemap_urlset(doc) == [
        SitemapUrl("https://example.com/", "2024-01-15", 1.0),
        SitemapUrl("https://example.com/about", None, 0.5),
        SitemapUrl("http://example.com/blog?page=2&sort=new", None, None),
    ]


def test_accepts_bytes_input_with_declared_encoding() -> None:
    doc = urlset(url("https://example.com/café")).encode("utf-8")
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/café")]


def test_accepts_urlset_without_namespace() -> None:
    doc = urlset(url("https://example.com/x", "<priority>0.3</priority>"), xmlns="")
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/x", None, 0.3)]


def test_accepts_prefixed_namespace() -> None:
    doc = (
        f'<sm:urlset xmlns:sm="{NS}"><sm:url><sm:loc>https://example.com/</sm:loc>'
        "<sm:lastmod>2024</sm:lastmod></sm:url></sm:urlset>"
    )
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/", "2024")]


def test_empty_urlset_returns_empty_list() -> None:
    assert parse_sitemap_urlset(urlset("")) == []


def test_strips_whitespace_and_cdata() -> None:
    doc = urlset(
        "<url><loc>\n  <![CDATA[https://example.com/a?b=1&c=2]]>\n</loc>"
        "<lastmod> 2024-02-29T10:00:00+01:00 </lastmod>"
        "<priority>\t0.80 </priority></url>"
    )
    assert parse_sitemap_urlset(doc) == [
        SitemapUrl("https://example.com/a?b=1&c=2", "2024-02-29T10:00:00+01:00", 0.8)
    ]


def test_ignores_unknown_and_extension_elements() -> None:
    doc = (
        f'<urlset xmlns="{NS}" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">'
        "<url><loc>https://example.com/</loc>"
        "<image:image><image:loc>https://example.com/i.png</image:loc></image:image>"
        "<changefreq>weekly</changefreq></url>"
        "<!-- a comment --><other>ignored</other></urlset>"
    )
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/")]


def test_duplicate_locs_are_kept_in_order() -> None:
    doc = urlset(url("https://example.com/a") + url("https://example.com/a"))
    assert [entry.loc for entry in parse_sitemap_urlset(doc)] == [
        "https://example.com/a",
        "https://example.com/a",
    ]


def test_output_is_deterministic() -> None:
    doc = urlset("".join(url(f"https://example.com/{i}") for i in range(20)))
    assert parse_sitemap_urlset(doc) == parse_sitemap_urlset(doc)


def test_entries_are_immutable() -> None:
    entry = parse_sitemap_urlset(urlset(url()))[0]
    with pytest.raises(AttributeError):
        entry.loc = "https://other.example/"  # type: ignore[misc]


@pytest.mark.parametrize(
    "lastmod",
    [
        "2024",
        "2024-12",
        "2024-12-31",
        "2024-12-31T23:59Z",
        "2024-12-31T23:59:59Z",
        "2024-12-31T23:59:59.123456-05:00",
        "2024-02-29T00:00:00+14:00",
    ],
)
def test_valid_lastmod_values(lastmod: str) -> None:
    doc = urlset(url(extra=f"<lastmod>{lastmod}</lastmod>"))
    assert parse_sitemap_urlset(doc)[0].lastmod == lastmod


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0", 0.0), ("0.0", 0.0), (".5", 0.5), ("1", 1.0), ("1.000", 1.0), ("0.123", 0.123)],
)
def test_valid_priority_values(raw: str, expected: float) -> None:
    doc = urlset(url(extra=f"<priority>{raw}</priority>"))
    assert parse_sitemap_urlset(doc)[0].priority == expected


def test_loc_at_max_length_is_accepted() -> None:
    loc = "https://example.com/" + "a" * (MAX_LOC_LENGTH - len("https://example.com/"))
    assert parse_sitemap_urlset(urlset(url(loc)))[0].loc == loc


def test_exactly_max_urls_is_accepted() -> None:
    doc = urlset(url() * MAX_URLS)
    assert len(parse_sitemap_urlset(doc)) == MAX_URLS


# --- error paths -----------------------------------------------------------


@pytest.mark.parametrize("document", [None, 42, ["<urlset/>"], bytearray(b"<urlset/>")])
def test_rejects_non_text_input(document: object) -> None:
    with pytest.raises(TypeError, match="str or bytes"):
        parse_sitemap_urlset(document)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "document",
    ["", "   ", "<urlset>", "not xml", f'<urlset xmlns="{NS}"><url></urlset>'],
)
def test_rejects_malformed_xml(document: str) -> None:
    with pytest.raises(SitemapParseError, match="malformed XML"):
        parse_sitemap_urlset(document)


def test_error_is_a_value_error() -> None:
    assert issubclass(SitemapParseError, ValueError)


def test_rejects_entity_expansion_billion_laughs() -> None:
    doc = (
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE urlset [<!ENTITY a "aaaaaaaaaa">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        f'<urlset xmlns="{NS}"><url><loc>https://example.com/&b;</loc></url></urlset>'
    )
    with pytest.raises(SitemapParseError, match="DOCTYPE and entity"):
        parse_sitemap_urlset(doc)


def test_rejects_external_entity() -> None:
    doc = (
        '<!DOCTYPE urlset [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        f'<urlset xmlns="{NS}"><url><loc>&xxe;</loc></url></urlset>'
    )
    with pytest.raises(SitemapParseError, match="DOCTYPE and entity"):
        parse_sitemap_urlset(doc)


def test_rejects_plain_doctype() -> None:
    doc = f'<!DOCTYPE urlset SYSTEM "http://example.com/x.dtd"><urlset xmlns="{NS}"/>'
    with pytest.raises(SitemapParseError, match="DOCTYPE and entity"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize(
    "document",
    [
        f'<sitemapindex xmlns="{NS}"><sitemap><loc>https://example.com/s.xml</loc>'
        "</sitemap></sitemapindex>",
        '<urlset xmlns="http://example.com/other"><url><loc>https://example.com/</loc>'
        "</url></urlset>",
        "<rss><channel/></rss>",
    ],
)
def test_rejects_non_urlset_root(document: str) -> None:
    with pytest.raises(SitemapParseError, match="root element must be <urlset>"):
        parse_sitemap_urlset(document)


def test_url_in_foreign_namespace_is_not_counted() -> None:
    doc = f'<urlset xmlns="{NS}"><url xmlns=""><loc>https://example.com/</loc></url></urlset>'
    assert parse_sitemap_urlset(doc) == []


@pytest.mark.parametrize(
    "body",
    ["<url></url>", "<url><loc></loc></url>", "<url><loc>  \n </loc></url>"],
)
def test_rejects_missing_or_empty_loc(body: str) -> None:
    with pytest.raises(SitemapParseError, match=r"url #1: missing or empty <loc>"):
        parse_sitemap_urlset(urlset(body))


@pytest.mark.parametrize(
    "loc",
    [
        "/relative/path",
        "example.com/page",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "mailto:user@example.com",
        "https:///no-host",
        "file:///etc/passwd",
    ],
)
def test_rejects_non_http_or_relative_loc(loc: str) -> None:
    with pytest.raises(SitemapParseError, match="absolute http"):
        parse_sitemap_urlset(urlset(url(loc)))


def test_rejects_overlong_loc() -> None:
    loc = "https://example.com/" + "a" * MAX_LOC_LENGTH
    with pytest.raises(SitemapParseError, match=f"exceeds {MAX_LOC_LENGTH}"):
        parse_sitemap_urlset(urlset(url(loc)))


@pytest.mark.parametrize("tag", ["loc", "lastmod", "priority"])
def test_rejects_duplicate_child_elements(tag: str) -> None:
    value = {"loc": "https://example.com/", "lastmod": "2024", "priority": "0.5"}[tag]
    extra = f"<{tag}>{value}</{tag}>" * 2
    with pytest.raises(SitemapParseError, match=f"<{tag}> appears more than once"):
        parse_sitemap_urlset(urlset(url(extra=extra)))


@pytest.mark.parametrize(
    "lastmod",
    [
        "",
        "yesterday",
        "24-01-01",
        "2024-13-01",
        "2024-02-30",
        "2023-02-29",
        "2024-01-01T10:00",
        "2024-01-01T25:00Z",
        "2024-01-01T10:60Z",
        "2024-01-01T10:00:61Z",
        "2024-01-01T10:00:00+24:00",
        "2024-01-01T10:00:00+05:60",
        "2024-01-01 10:00:00Z",
        "2024-1-1",
    ],
)
def test_rejects_invalid_lastmod(lastmod: str) -> None:
    doc = urlset(url(extra=f"<lastmod>{lastmod}</lastmod>"))
    with pytest.raises(SitemapParseError, match="not a valid W3C Datetime"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize(
    "priority",
    ["", "high", "-0.1", "1.1", "2", "1e-1", "nan", "inf", "0,5", "+0.5", "0.5.1"],
)
def test_rejects_invalid_priority(priority: str) -> None:
    doc = urlset(url(extra=f"<priority>{priority}</priority>"))
    with pytest.raises(SitemapParseError, match=r"<priority> must be a decimal"):
        parse_sitemap_urlset(doc)


def test_error_reports_entry_index() -> None:
    doc = urlset(url() + url() + url("/bad"))
    with pytest.raises(SitemapParseError, match=r"url #3:"):
        parse_sitemap_urlset(doc)


def test_rejects_more_than_max_urls() -> None:
    doc = urlset(url() * (MAX_URLS + 1))
    with pytest.raises(SitemapParseError, match=f"more than {MAX_URLS}"):
        parse_sitemap_urlset(doc)
