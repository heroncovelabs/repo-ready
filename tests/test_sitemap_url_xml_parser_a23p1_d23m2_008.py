import pytest

from repo_ready.sitemap_url_xml_parser_a23p1_d23m2_008 import (
    SITEMAP_NAMESPACE,
    SitemapError,
    SitemapUrl,
    parse_sitemap,
)


def _urlset(body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="{SITEMAP_NAMESPACE}">{body}</urlset>'
    )


def _url(inner: str) -> str:
    return _urlset(f"<url>{inner}</url>")


def test_parses_all_fields_in_document_order() -> None:
    document = _urlset(
        "<url><loc>https://example.com/b</loc>"
        "<lastmod>2024-05-01</lastmod><changefreq>daily</changefreq>"
        "<priority>0.8</priority></url>"
        "<url><loc>https://example.com/a</loc></url>"
    )

    assert parse_sitemap(document) == (
        SitemapUrl("https://example.com/b", "2024-05-01", 0.8),
        SitemapUrl("https://example.com/a", None, None),
    )


def test_accepts_utf8_bytes_with_bom() -> None:
    document = b"\xef\xbb\xbf" + _url(
        "<loc>https://example.com/café</loc>"
    ).encode("utf-8")

    assert parse_sitemap(document) == (
        SitemapUrl("https://example.com/café"),
    )


def test_accepts_str_with_bom() -> None:
    document = "\N{ZERO WIDTH NO-BREAK SPACE}" + _url("<loc>https://example.com/</loc>")

    assert parse_sitemap(document) == (SitemapUrl("https://example.com/"),)


def test_empty_urlset_returns_empty_tuple() -> None:
    assert parse_sitemap(_urlset("")) == ()


def test_strips_whitespace_and_unescapes_entities() -> None:
    document = _url(
        "<loc>\n  https://example.com/?a=1&amp;b=2  \n</loc>"
        "<lastmod> 2024-01-02 </lastmod><priority> 1.0 </priority>"
    )

    assert parse_sitemap(document) == (
        SitemapUrl("https://example.com/?a=1&b=2", "2024-01-02", 1.0),
    )


def test_ignores_extension_elements_and_foreign_children() -> None:
    document = (
        f'<urlset xmlns="{SITEMAP_NAMESPACE}" '
        'xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">'
        "<url><loc>https://example.com/</loc>"
        "<image:image><image:loc>https://example.com/i.png</image:loc>"
        "</image:image></url>"
        "<image:image/>"
        "</urlset>"
    )

    assert parse_sitemap(document) == (SitemapUrl("https://example.com/"),)


@pytest.mark.parametrize(
    "lastmod",
    [
        "2024",
        "2024-02",
        "2024-02-29",
        "2024-02-29T13:45Z",
        "2024-02-29T13:45:30+02:00",
        "2024-02-29T13:45:30.123-05:30",
    ],
)
def test_accepts_w3c_datetime_variants(lastmod: str) -> None:
    document = _url(
        f"<loc>https://example.com/</loc><lastmod>{lastmod}</lastmod>"
    )

    assert parse_sitemap(document)[0].lastmod == lastmod


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", 0.0), ("0.0", 0.0), (".5", 0.5), ("1", 1.0), ("1.", 1.0)],
)
def test_priority_boundaries(text: str, expected: float) -> None:
    document = _url(
        f"<loc>https://example.com/</loc><priority>{text}</priority>"
    )

    assert parse_sitemap(document)[0].priority == expected


def test_max_urls_limit_is_inclusive() -> None:
    document = _urlset(
        "<url><loc>https://example.com/1</loc></url>"
        "<url><loc>https://example.com/2</loc></url>"
    )

    assert len(parse_sitemap(document, max_urls=2)) == 2
    with pytest.raises(SitemapError, match="exceeding the limit of 1"):
        parse_sitemap(document, max_urls=1)


def test_output_is_deterministic() -> None:
    document = _url(
        "<loc>https://example.com/</loc><lastmod>2024-01-01</lastmod>"
    )

    assert parse_sitemap(document) == parse_sitemap(document.encode())


@pytest.mark.parametrize("document", [None, 42, ["<urlset/>"]])
def test_rejects_non_text_document(document: object) -> None:
    with pytest.raises(TypeError, match="str or bytes"):
        parse_sitemap(document)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_urls", [True, 1.5, "10"])
def test_rejects_non_int_max_urls(max_urls: object) -> None:
    with pytest.raises(TypeError, match="max_urls"):
        parse_sitemap(_urlset(""), max_urls=max_urls)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_urls", [0, -1])
def test_rejects_non_positive_max_urls(max_urls: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        parse_sitemap(_urlset(""), max_urls=max_urls)


@pytest.mark.parametrize("document", ["", "   \n", b""])
def test_rejects_empty_document(document: str | bytes) -> None:
    with pytest.raises(SitemapError, match="empty"):
        parse_sitemap(document)


def test_rejects_non_utf8_bytes() -> None:
    with pytest.raises(SitemapError, match="UTF-8"):
        parse_sitemap(b"\xff\xfe<urlset/>")


def test_rejects_malformed_xml() -> None:
    with pytest.raises(SitemapError, match="malformed XML"):
        parse_sitemap(f'<urlset xmlns="{SITEMAP_NAMESPACE}"><url>')


@pytest.mark.parametrize(
    "document",
    [
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
        f'<urlset xmlns="{SITEMAP_NAMESPACE}"><url><loc>&lol;</loc></url>'
        "</urlset>",
        '<!DOCTYPE urlset SYSTEM "file:///etc/passwd">'
        f'<urlset xmlns="{SITEMAP_NAMESPACE}"/>',
        '<!-- c --><!doctype urlset><urlset/>',
    ],
)
def test_rejects_doctype_and_entity_declarations(document: str) -> None:
    with pytest.raises(SitemapError, match="DOCTYPE and ENTITY"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    "document",
    [
        "<urlset><url><loc>https://example.com/</loc></url></urlset>",
        f'<sitemapindex xmlns="{SITEMAP_NAMESPACE}"/>',
        '<urlset xmlns="http://example.com/other"/>',
    ],
)
def test_rejects_wrong_root_element(document: str) -> None:
    with pytest.raises(SitemapError, match="root element"):
        parse_sitemap(document)


def test_rejects_missing_loc_with_position() -> None:
    document = _urlset(
        "<url><loc>https://example.com/</loc></url>"
        "<url><lastmod>2024-01-01</lastmod></url>"
    )

    with pytest.raises(SitemapError, match=r"url #2: missing <loc>"):
        parse_sitemap(document)


@pytest.mark.parametrize("name", ["loc", "lastmod", "priority"])
def test_rejects_empty_child(name: str) -> None:
    loc = "" if name == "loc" else "<loc>https://example.com/</loc>"
    document = _url(f"{loc}<{name}>  </{name}>")

    with pytest.raises(SitemapError, match=f"url #1: empty <{name}>"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    ("extra", "name"),
    [
        ("<loc>https://example.com/x</loc>", "loc"),
        ("<lastmod>2024</lastmod><lastmod>2025</lastmod>", "lastmod"),
        ("<priority>0.1</priority><priority>0.2</priority>", "priority"),
    ],
)
def test_rejects_duplicate_child(extra: str, name: str) -> None:
    document = _url(f"<loc>https://example.com/</loc>{extra}")

    with pytest.raises(SitemapError, match=f"duplicate <{name}>"):
        parse_sitemap(document)


@pytest.mark.parametrize(
    "loc",
    [
        "/relative/path",
        "example.com/page",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "https://",
    ],
)
def test_rejects_non_absolute_http_loc(loc: str) -> None:
    with pytest.raises(SitemapError, match="absolute http"):
        parse_sitemap(_url(f"<loc>{loc}</loc>"))


def test_rejects_loc_with_inner_whitespace() -> None:
    with pytest.raises(SitemapError, match="whitespace"):
        parse_sitemap(_url("<loc>https://example.com/a b</loc>"))


def test_rejects_loc_with_invalid_url() -> None:
    with pytest.raises(SitemapError, match="invalid <loc> URL"):
        parse_sitemap(_url("<loc>https://[::1/</loc>"))


@pytest.mark.parametrize(
    ("lastmod", "reason"),
    [
        ("yesterday", "not a W3C datetime"),
        ("2024-1-01", "not a W3C datetime"),
        ("2024-01-01T10:00", "not a W3C datetime"),
        ("2024-01-01 10:00Z", "not a W3C datetime"),
        ("2023-02-29", "not a valid date"),
        ("2024-13", "not a valid date"),
        ("2024-01-01T24:00Z", "not a valid time"),
        ("2024-01-01T10:60Z", "not a valid time"),
        ("2024-01-01T10:00:60Z", "not a valid time"),
        ("2024-01-01T10:00+24:00", "invalid offset"),
        ("2024-01-01T10:00+01:60", "invalid offset"),
    ],
)
def test_rejects_invalid_lastmod(lastmod: str, reason: str) -> None:
    document = _url(
        f"<loc>https://example.com/</loc><lastmod>{lastmod}</lastmod>"
    )

    with pytest.raises(SitemapError, match=reason):
        parse_sitemap(document)


@pytest.mark.parametrize(
    ("priority", "reason"),
    [
        ("high", "not a decimal number"),
        ("-0.1", "not a decimal number"),
        ("1e-1", "not a decimal number"),
        ("nan", "not a decimal number"),
        ("1.1", "between 0.0 and 1.0"),
        ("10", "between 0.0 and 1.0"),
    ],
)
def test_rejects_invalid_priority(priority: str, reason: str) -> None:
    document = _url(
        f"<loc>https://example.com/</loc><priority>{priority}</priority>"
    )

    with pytest.raises(SitemapError, match=reason):
        parse_sitemap(document)


def test_sitemap_error_is_value_error() -> None:
    assert issubclass(SitemapError, ValueError)
