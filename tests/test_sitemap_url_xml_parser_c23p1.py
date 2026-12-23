import pytest

from repo_ready.sitemap_url_xml_parser_c23p1 import (
    MAX_LOC_LENGTH,
    SITEMAP_NAMESPACE,
    SitemapParseError,
    SitemapUrl,
    parse_sitemap_urlset,
)


def _urlset(body: str, namespace: str | None = SITEMAP_NAMESPACE) -> str:
    xmlns = f' xmlns="{namespace}"' if namespace else ""
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset{xmlns}>{body}</urlset>'


def _url(loc: str = "https://example.com/", extra: str = "") -> str:
    return f"<url><loc>{loc}</loc>{extra}</url>"


# Happy paths


def test_parses_all_fields_in_document_order() -> None:
    doc = _urlset(
        _url("https://example.com/b", "<lastmod>2024-05-01</lastmod><priority>0.8</priority>")
        + _url("https://example.com/a")
        + _url("http://example.com/c", "<changefreq>daily</changefreq><priority>1.0</priority>")
    )
    assert parse_sitemap_urlset(doc) == [
        SitemapUrl("https://example.com/b", "2024-05-01", 0.8),
        SitemapUrl("https://example.com/a", None, None),
        SitemapUrl("http://example.com/c", None, 1.0),
    ]


def test_accepts_bytes_and_str_identically() -> None:
    doc = _urlset(_url("https://example.com/é", "<priority>0.5</priority>"))
    assert parse_sitemap_urlset(doc.encode("utf-8")) == parse_sitemap_urlset(doc)


def test_accepts_urlset_without_namespace() -> None:
    doc = _urlset(_url("https://example.com/x"), namespace=None)
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/x")]


def test_empty_urlset_returns_empty_list() -> None:
    assert parse_sitemap_urlset(_urlset("")) == []


def test_strips_whitespace_and_unescapes_entities() -> None:
    doc = _urlset(
        "<url><loc>\n  https://example.com/?a=1&amp;b=2  \n</loc>"
        "<lastmod> 2024 </lastmod><priority> 0.25 </priority></url>"
    )
    assert parse_sitemap_urlset(doc) == [
        SitemapUrl("https://example.com/?a=1&b=2", "2024", 0.25)
    ]


def test_ignores_extension_namespaces_and_unknown_elements() -> None:
    doc = (
        f'<urlset xmlns="{SITEMAP_NAMESPACE}" '
        'xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">'
        "<url><loc>https://example.com/</loc>"
        "<image:image><image:loc>https://example.com/i.png</image:loc></image:image>"
        "</url><!-- comment --></urlset>"
    )
    assert parse_sitemap_urlset(doc) == [SitemapUrl("https://example.com/")]


@pytest.mark.parametrize(
    "lastmod",
    [
        "2024",
        "2024-02",
        "2024-02-29",
        "2024-02-29T10:15Z",
        "2024-02-29T10:15:30+01:00",
        "2024-02-29T10:15:30.45-05:00",
    ],
)
def test_accepts_w3c_datetime_lastmod(lastmod: str) -> None:
    doc = _urlset(_url(extra=f"<lastmod>{lastmod}</lastmod>"))
    assert parse_sitemap_urlset(doc)[0].lastmod == lastmod


@pytest.mark.parametrize(
    ("raw", "expected"), [("0", 0.0), ("0.0", 0.0), ("1", 1.0), (".5", 0.5), ("0.75", 0.75)]
)
def test_accepts_priority_bounds_and_forms(raw: str, expected: float) -> None:
    doc = _urlset(_url(extra=f"<priority>{raw}</priority>"))
    assert parse_sitemap_urlset(doc)[0].priority == expected


def test_loc_at_maximum_length_is_accepted() -> None:
    base = "https://example.com/"
    loc = base + "a" * (MAX_LOC_LENGTH - len(base))
    assert parse_sitemap_urlset(_urlset(_url(loc)))[0].loc == loc


def test_max_urls_allows_exact_count() -> None:
    doc = _urlset(_url("https://example.com/1") + _url("https://example.com/2"))
    assert len(parse_sitemap_urlset(doc, max_urls=2)) == 2


def test_is_deterministic() -> None:
    doc = _urlset("".join(_url(f"https://example.com/{i}") for i in range(20)))
    assert parse_sitemap_urlset(doc) == parse_sitemap_urlset(doc)


# Invalid arguments


@pytest.mark.parametrize("document", [None, 42, ["<urlset/>"], bytearray(b"<urlset/>")])
def test_rejects_non_text_document(document: object) -> None:
    with pytest.raises(TypeError, match="document must be str or bytes"):
        parse_sitemap_urlset(document)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_urls", [1.5, "10", True])
def test_rejects_non_int_max_urls(max_urls: object) -> None:
    with pytest.raises(TypeError, match="max_urls must be int"):
        parse_sitemap_urlset(_urlset(""), max_urls=max_urls)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_urls", [0, -1])
def test_rejects_non_positive_max_urls(max_urls: int) -> None:
    with pytest.raises(ValueError, match="max_urls must be positive"):
        parse_sitemap_urlset(_urlset(""), max_urls=max_urls)


# Unsafe or malformed documents


@pytest.mark.parametrize("document", ["", "   \n", b"", b"\t"])
def test_rejects_empty_document(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="empty"):
        parse_sitemap_urlset(document)


@pytest.mark.parametrize(
    "document",
    [
        '<?xml version="1.0"?><!DOCTYPE urlset [<!ENTITY x "y">]><urlset/>',
        '<!doctype urlset SYSTEM "file:///etc/passwd"><urlset/>',
        b'<!DOCTYPE lol [<!ENTITY lol "lol">]><urlset>&lol;</urlset>',
    ],
)
def test_rejects_dtd_and_entity_declarations(document: str | bytes) -> None:
    with pytest.raises(SitemapParseError, match="DOCTYPE or ENTITY"):
        parse_sitemap_urlset(document)


def test_rejects_non_ascii_compatible_bytes() -> None:
    doc = '<!DOCTYPE x [<!ENTITY a "b">]><urlset/>'.encode("utf-16")
    with pytest.raises(SitemapParseError, match="ASCII-compatible"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize("document", ["<urlset>", "not xml", "<urlset><url></urlset>"])
def test_rejects_malformed_xml(document: str) -> None:
    with pytest.raises(SitemapParseError, match="not well-formed"):
        parse_sitemap_urlset(document)


def test_undeclared_entity_reference_is_malformed() -> None:
    with pytest.raises(SitemapParseError, match="not well-formed"):
        parse_sitemap_urlset(_urlset(_url("https://example.com/&secret;")))


@pytest.mark.parametrize(
    "document",
    [
        f'<sitemapindex xmlns="{SITEMAP_NAMESPACE}"/>',
        '<urlset xmlns="http://example.com/other"/>',
        "<rss/>",
    ],
)
def test_rejects_wrong_root(document: str) -> None:
    with pytest.raises(SitemapParseError, match="root element must be <urlset>"):
        parse_sitemap_urlset(document)


def test_url_elements_outside_root_namespace_are_ignored() -> None:
    doc = f'<urlset xmlns="{SITEMAP_NAMESPACE}"><url xmlns=""><loc>x</loc></url></urlset>'
    assert parse_sitemap_urlset(doc) == []


def test_rejects_too_many_urls() -> None:
    doc = _urlset(_url() * 3)
    with pytest.raises(SitemapParseError, match="more than 2 <url> entries"):
        parse_sitemap_urlset(doc, max_urls=2)


# Invalid <url> contents


def test_rejects_missing_loc_with_position() -> None:
    doc = _urlset(_url() + "<url><lastmod>2024</lastmod></url>")
    with pytest.raises(SitemapParseError, match=r"<url> #2 is missing <loc>"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize("tag", ["loc", "lastmod", "priority"])
def test_rejects_empty_child(tag: str) -> None:
    body = "<loc>https://example.com/</loc>" if tag != "loc" else ""
    doc = _urlset(f"<url>{body}<{tag}>  </{tag}></url>")
    with pytest.raises(SitemapParseError, match=f"<{tag}> in <url> #1 is empty"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize(
    "extra",
    [
        "<loc>https://example.com/2</loc>",
        "<lastmod>2024</lastmod><lastmod>2025</lastmod>",
        "<priority>0.1</priority><priority>0.2</priority>",
    ],
)
def test_rejects_duplicate_child(extra: str) -> None:
    with pytest.raises(SitemapParseError, match="more than one"):
        parse_sitemap_urlset(_urlset(_url(extra=extra)))


def test_rejects_nested_markup_in_child() -> None:
    doc = _urlset(f"<url><loc>https://example.com/<b xmlns='{SITEMAP_NAMESPACE}'/></loc></url>")
    with pytest.raises(SitemapParseError, match="must contain only text"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize(
    "loc",
    [
        "/relative/path",
        "example.com/page",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "https://",
        "https:///path",
    ],
)
def test_rejects_non_absolute_http_loc(loc: str) -> None:
    with pytest.raises(SitemapParseError, match="absolute http"):
        parse_sitemap_urlset(_urlset(_url(loc)))


def test_rejects_loc_with_inner_whitespace() -> None:
    with pytest.raises(SitemapParseError, match="contains whitespace"):
        parse_sitemap_urlset(_urlset(_url("https://example.com/a b")))


def test_rejects_unparseable_loc() -> None:
    with pytest.raises(SitemapParseError, match="is not a URL"):
        parse_sitemap_urlset(_urlset(_url("https://[::1/")))


def test_rejects_overlong_loc() -> None:
    loc = "https://example.com/" + "a" * MAX_LOC_LENGTH
    with pytest.raises(SitemapParseError, match=f"exceeds {MAX_LOC_LENGTH}"):
        parse_sitemap_urlset(_urlset(_url(loc)))


@pytest.mark.parametrize(
    "lastmod",
    [
        "yesterday",
        "24-01-01",
        "2024-13",
        "2024-02-30",
        "2024/01/01",
        "2024-01-01T10:00",
        "2024-01-01T25:00Z",
        "2024-01-01 10:00Z",
    ],
)
def test_rejects_invalid_lastmod(lastmod: str) -> None:
    doc = _urlset(_url(extra=f"<lastmod>{lastmod}</lastmod>"))
    with pytest.raises(SitemapParseError, match="not a W3C datetime"):
        parse_sitemap_urlset(doc)


@pytest.mark.parametrize(
    "priority", ["1.1", "-0.1", "high", "nan", "inf", "1e-1", "0_5", "0.", "+0.5"]
)
def test_rejects_invalid_priority(priority: str) -> None:
    doc = _urlset(_url(extra=f"<priority>{priority}</priority>"))
    with pytest.raises(SitemapParseError, match="between 0.0 and 1.0"):
        parse_sitemap_urlset(doc)


def test_error_is_value_error_subclass() -> None:
    assert issubclass(SitemapParseError, ValueError)
