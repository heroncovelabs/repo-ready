from pathlib import Path

import pytest

from repo_ready.repo_ops_markdown_link_checker import (
    REASON_MISSING,
    REASON_OUTSIDE_ROOT,
    BrokenLink,
    LinkReport,
    MarkdownLink,
    check_markdown_links,
    extract_local_links,
    render_report,
)


def _write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_extract_inline_links_and_images_in_order() -> None:
    text = "See [guide](guide.md) and ![logo](img/logo.png).\n[Next](next.md)\n"
    assert extract_local_links(text) == [
        MarkdownLink(line=1, target="guide.md", path="guide.md"),
        MarkdownLink(line=1, target="img/logo.png", path="img/logo.png"),
        MarkdownLink(line=2, target="next.md", path="next.md"),
    ]


def test_extract_reference_definitions_and_titles() -> None:
    text = '[setup]: ./setup.md "Setup"\n[faq](faq.md "Questions")\n'
    assert [link.path for link in extract_local_links(text)] == [
        "./setup.md",
        "faq.md",
    ]


def test_extract_strips_fragment_query_and_decodes() -> None:
    text = "[a](public%20repo.md#intro) [b](<private repo.md>) [c](x.md?raw=1)\n"
    links = extract_local_links(text)
    assert [link.path for link in links] == [
        "public repo.md",
        "private repo.md",
        "x.md",
    ]
    assert links[0].target == "public%20repo.md#intro"


def test_extract_ignores_non_local_links() -> None:
    text = (
        "[web](https://example.com/a.md) [mail](mailto:team@example.com)\n"
        "[proto](//example.com/x.md) [abs](/root.md) [anchor](#section)\n"
        "[empty]() <https://example.com>\n"
    )
    assert extract_local_links(text) == []


def test_extract_ignores_code_spans_and_fences() -> None:
    text = (
        "`[span](span.md)` [real](real.md)\n"
        "```\n[fenced](fenced.md)\n```\n"
        "~~~~\n[tilde](tilde.md)\n~~~\n~~~~\n"
        "[after](after.md)\n"
    )
    assert [(link.line, link.path) for link in extract_local_links(text)] == [
        (1, "real.md"),
        (9, "after.md"),
    ]


def test_extract_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        extract_local_links(b"[a](b.md)")  # type: ignore[arg-type]


def test_check_reports_missing_and_valid_links(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _write(docs / "index.md", "[ok](guide/setup.md)\n[gone](missing.md)\n")
    _write(docs / "guide" / "setup.md", "[back](../index.md#top) [dir](.)\n")

    report = check_markdown_links(docs)

    assert report.files == ("guide/setup.md", "index.md")
    assert report.links_checked == 4
    assert report.broken == (
        BrokenLink(source="index.md", line=2, target="missing.md", reason=REASON_MISSING),
    )
    assert not report.ok


def test_check_flags_links_escaping_root(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _write(tmp_path / "README.md", "# Public repo\n")
    _write(docs / "index.md", "[readme](../README.md)\n")

    escaped = check_markdown_links(docs)
    assert escaped.broken == (
        BrokenLink("index.md", 1, "../README.md", REASON_OUTSIDE_ROOT),
    )

    widened = check_markdown_links(docs, root=tmp_path)
    assert widened.ok
    assert widened.links_checked == 1


def test_check_is_deterministic_and_ignores_non_markdown(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _write(docs / "b.md", "[x](nope.md)\n")
    _write(docs / "a.MD", "[y](nope.md)\n")
    _write(docs / "notes.txt", "[z](nope.md)\n")

    first = check_markdown_links(docs)
    second = check_markdown_links(str(docs))

    assert first == second
    assert first.files == ("a.MD", "b.md")
    assert [link.source for link in first.broken] == ["a.MD", "b.md"]


def test_check_empty_directory_is_ok(tmp_path: Path) -> None:
    report = check_markdown_links(tmp_path)
    assert report == LinkReport(files=(), links_checked=0, broken=())
    assert report.ok


def test_check_rejects_invalid_directories(tmp_path: Path) -> None:
    file_path = _write(tmp_path / "file.md", "")
    with pytest.raises(NotADirectoryError):
        check_markdown_links(tmp_path / "absent")
    with pytest.raises(NotADirectoryError):
        check_markdown_links(file_path)
    with pytest.raises(NotADirectoryError):
        check_markdown_links(tmp_path, root=file_path)

    docs = tmp_path / "docs"
    other = tmp_path / "other"
    docs.mkdir()
    other.mkdir()
    with pytest.raises(ValueError):
        check_markdown_links(docs, root=other)


def test_render_report_passed() -> None:
    report = LinkReport(files=("index.md",), links_checked=2)
    assert render_report(report) == (
        "# Markdown link check\n"
        "\n"
        "Graded link check passed: 1 files, 2 links checked, 0 broken.\n"
        "\n"
        "— The Ormas team\n"
    )


def test_render_report_lists_broken_links() -> None:
    report = LinkReport(
        files=("index.md",),
        links_checked=1,
        broken=(BrokenLink("index.md", 3, "private.md", REASON_MISSING),),
    )
    rendered = render_report(report)
    assert "Graded link check failed: 1 files, 1 links checked, 1 broken." in rendered
    assert "- `index.md` line 3: `private.md` (missing)" in rendered
    assert rendered.endswith("— The Ormas team\n")
