import dataclasses

import pytest

from repo_ready.d28a_lockfile_audit_053 import (
    DuplicateGroup,
    LockEntry,
    LockfileParseError,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lock_lines,
)

HASH_A = "--hash=sha256:" + "a" * 64
HASH_B = "--hash=sha256:" + "b" * 64


def _entry(name, version=None, hashes=(), line=1):
    return LockEntry(name=name, version=version, hashes=tuple(hashes), line=line)


# ---------- parse_lock_lines: happy paths ----------


def test_parses_pinned_line_with_hash():
    (entry,) = parse_lock_lines([f"pytest==9.1.1 {HASH_A}"])
    assert entry == LockEntry(
        name="pytest", version="9.1.1", hashes=("sha256:" + "a" * 64,), line=1
    )
    assert entry.is_pinned is True


def test_parses_triple_equals_pin():
    (entry,) = parse_lock_lines(["foo===1.0"])
    assert entry.version == "1.0"


def test_multiple_hashes_kept_in_order():
    (entry,) = parse_lock_lines([f"foo==1.0 {HASH_A} {HASH_B}"])
    assert entry.hashes == ("sha256:" + "a" * 64, "sha256:" + "b" * 64)


def test_skips_blank_and_comment_lines_keeping_real_line_numbers():
    lines = ["# header", "", "   ", "alpha==1.0", "  # indented comment", "beta==2.0"]
    entries = parse_lock_lines(lines)
    assert [(e.name, e.line) for e in entries] == [("alpha", 4), ("beta", 6)]


def test_inline_comment_is_removed():
    (entry,) = parse_lock_lines([f"foo==1.0 {HASH_A}  # pinned by CI"])
    assert entry.version == "1.0"
    assert len(entry.hashes) == 1


def test_environment_marker_is_ignored():
    (entry,) = parse_lock_lines(['colorama==0.4.6 ; sys_platform == "win32"'])
    assert entry.name == "colorama"
    assert entry.version == "0.4.6"


def test_environment_marker_after_hash_line_is_ignored():
    (entry,) = parse_lock_lines([f'colorama==0.4.6 ; sys_platform == "win32" {HASH_A}'])
    assert entry.version == "0.4.6"
    assert len(entry.hashes) == 1


def test_surrounding_whitespace_is_stripped():
    (entry,) = parse_lock_lines([f"   foo==1.0 {HASH_A}\t"])
    assert entry.name == "foo"


def test_empty_input_gives_empty_tuple():
    assert parse_lock_lines([]) == ()


def test_only_comments_gives_empty_tuple():
    assert parse_lock_lines(["# a", "", "# b"]) == ()


def test_accepts_generator_input():
    entries = parse_lock_lines(line for line in ["a==1", "b==2"])
    assert [e.name for e in entries] == ["a", "b"]


def test_entries_are_returned_as_tuple_in_input_order():
    entries = parse_lock_lines(["zeta==1", "alpha==2"])
    assert isinstance(entries, tuple)
    assert [e.name for e in entries] == ["zeta", "alpha"]


def test_name_with_dots_dashes_and_underscores():
    (entry,) = parse_lock_lines(["Zope.Interface_x-y==5.0"])
    assert entry.name == "Zope.Interface_x-y"


def test_single_character_name_is_valid():
    (entry,) = parse_lock_lines(["a==1"])
    assert entry.name == "a"


# ---------- parse_lock_lines: unpinned forms ----------


@pytest.mark.parametrize(
    "line",
    ["foo", "foo>=1.0", "foo~=1.0", "foo!=1.0", "foo<2", "foo==1.0.*", "foo>1,<2", "foo @ https://x"],
)
def test_non_exact_requirements_are_unpinned(line):
    (entry,) = parse_lock_lines([line])
    assert entry.version is None
    assert entry.is_pinned is False


def test_unpinned_without_hash_has_no_hashes():
    (entry,) = parse_lock_lines(["foo"])
    assert entry.hashes == ()


# ---------- parse_lock_lines: type errors ----------


def test_string_input_is_rejected():
    with pytest.raises(TypeError):
        parse_lock_lines("foo==1.0")


def test_bytes_input_is_rejected():
    with pytest.raises(TypeError):
        parse_lock_lines(b"foo==1.0")


def test_non_iterable_input_is_rejected():
    with pytest.raises(TypeError):
        parse_lock_lines(None)  # type: ignore[arg-type]


def test_non_str_element_is_rejected_with_line_number():
    with pytest.raises(TypeError, match="line 2: expected str, got int"):
        parse_lock_lines(["foo==1.0", 3])  # type: ignore[list-item]


# ---------- parse_lock_lines: malformed records ----------


@pytest.mark.parametrize("line", ["==1.0", "@@@", "-r other.txt", "--index-url https://x"])
def test_malformed_requirement_raises_with_line_number(line):
    with pytest.raises(LockfileParseError, match="line 1"):
        parse_lock_lines([line])


def test_malformed_line_reports_its_own_line_number():
    with pytest.raises(LockfileParseError, match="line 3"):
        parse_lock_lines(["a==1", "b==2", "==oops"])


def test_unknown_option_is_rejected():
    with pytest.raises(LockfileParseError, match="unsupported option"):
        parse_lock_lines(["foo==1.0 --no-binary :all:"])


def test_option_glued_to_name_is_rejected():
    with pytest.raises(LockfileParseError):
        parse_lock_lines(["foo==1.0 --hashfoo"])


@pytest.mark.parametrize(
    "bad",
    ["--hash=", "--hash", "--hash=md5", "--hash=sha256:", "--hash=sha256:xyz", "--hash=:abc"],
)
def test_malformed_hash_option_is_rejected(bad):
    with pytest.raises(LockfileParseError, match="malformed --hash"):
        parse_lock_lines([f"foo==1.0 {bad}"])


def test_embedded_newline_is_rejected():
    with pytest.raises(LockfileParseError, match="embedded newline"):
        parse_lock_lines(["foo==1.0\nbar==2.0"])


def test_embedded_carriage_return_is_rejected():
    with pytest.raises(LockfileParseError, match="embedded newline"):
        parse_lock_lines(["foo==1.0\r"])


def test_error_is_a_value_error():
    assert issubclass(LockfileParseError, ValueError)


# ---------- find_unpinned ----------


def test_find_unpinned_returns_only_unpinned_in_line_order():
    entries = (
        _entry("a", "1.0", line=1),
        _entry("b", None, line=2),
        _entry("c", None, line=5),
        _entry("d", "2.0", line=7),
    )
    assert [e.name for e in find_unpinned(entries)] == ["b", "c"]


def test_find_unpinned_sorts_by_line_even_when_input_is_unordered():
    entries = (_entry("late", None, line=9), _entry("early", None, line=2))
    assert [e.line for e in find_unpinned(entries)] == [2, 9]


def test_find_unpinned_on_empty_input():
    assert find_unpinned(()) == ()


def test_find_unpinned_when_all_pinned():
    assert find_unpinned([_entry("a", "1")]) == ()


def test_find_unpinned_accepts_generator():
    assert [e.name for e in find_unpinned(x for x in [_entry("z", None)])] == ["z"]


def test_find_unpinned_rejects_non_entries():
    with pytest.raises(TypeError, match="expected LockEntry, got str"):
        find_unpinned(["foo==1.0"])  # type: ignore[list-item]


def test_find_unpinned_rejects_string_input():
    with pytest.raises(TypeError):
        find_unpinned("abc")  # type: ignore[arg-type]


def test_find_unpinned_rejects_none():
    with pytest.raises(TypeError):
        find_unpinned(None)  # type: ignore[arg-type]


# ---------- find_duplicates ----------


def test_find_duplicates_reports_each_occurrence_line():
    entries = (
        _entry("foo", "1.0", line=1),
        _entry("bar", "1.0", line=2),
        _entry("foo", "1.1", line=3),
    )
    assert find_duplicates(entries) == (DuplicateGroup(name="foo", lines=(1, 3)),)


def test_find_duplicates_uses_pep503_normalized_names():
    entries = (
        _entry("Foo_Bar", "1.0", line=1),
        _entry("foo.bar", "1.0", line=2),
        _entry("FOO-BAR", "1.0", line=3),
    )
    (group,) = find_duplicates(entries)
    assert group.name == "foo-bar"
    assert group.lines == (1, 2, 3)


def test_find_duplicates_sorted_by_normalized_name():
    entries = (
        _entry("zeta", "1", line=1),
        _entry("alpha", "1", line=2),
        _entry("zeta", "2", line=3),
        _entry("alpha", "2", line=4),
    )
    assert [g.name for g in find_duplicates(entries)] == ["alpha", "zeta"]


def test_find_duplicates_none_when_unique():
    assert find_duplicates([_entry("a", "1"), _entry("b", "1")]) == ()


def test_find_duplicates_on_empty_input():
    assert find_duplicates(()) == ()


def test_find_duplicates_rejects_non_entries():
    with pytest.raises(TypeError):
        find_duplicates([("foo", "1.0")])  # type: ignore[list-item]


# ---------- hash_coverage ----------


def test_hash_coverage_full():
    assert hash_coverage([_entry("a", "1", hashes=("sha256:x",))]) == 1.0


def test_hash_coverage_partial_ratio():
    entries = [
        _entry("a", "1", hashes=("sha256:x",), line=1),
        _entry("b", "1", line=2),
        _entry("c", "1", hashes=("sha256:y",), line=3),
        _entry("d", "1", line=4),
    ]
    assert hash_coverage(entries) == 0.5


def test_hash_coverage_zero_when_no_hashes():
    assert hash_coverage([_entry("a", "1"), _entry("b", None)]) == 0.0


def test_hash_coverage_empty_is_zero():
    assert hash_coverage(()) == 0.0


def test_hash_coverage_returns_float():
    result = hash_coverage([_entry("a", "1", hashes=("sha256:x",))])
    assert isinstance(result, float)


def test_hash_coverage_within_unit_interval_for_parsed_lock():
    entries = parse_lock_lines([f"a==1 {HASH_A}", "b==2", f"c==3 {HASH_B}"])
    ratio = hash_coverage(entries)
    assert ratio == pytest.approx(2 / 3)
    assert 0.0 <= ratio <= 1.0


def test_hash_coverage_rejects_non_entries():
    with pytest.raises(TypeError):
        hash_coverage(["a==1"])  # type: ignore[list-item]


def test_hash_coverage_rejects_string_input():
    with pytest.raises(TypeError):
        hash_coverage("a==1")  # type: ignore[arg-type]


# ---------- normalize_name / dataclasses ----------


@pytest.mark.parametrize(
    "raw, expected",
    [("Foo", "foo"), ("foo_bar", "foo-bar"), ("foo.-_bar", "foo-bar"), ("A__B..C", "a-b-c")],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_normalize_name_rejects_non_str():
    with pytest.raises(TypeError, match="name must be str, got int"):
        normalize_name(3)  # type: ignore[arg-type]


def test_normalized_name_property():
    assert _entry("Foo_Bar").normalized_name == "foo-bar"


def test_lock_entry_is_frozen():
    entry = _entry("a", "1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.version = "2"  # type: ignore[misc]


def test_duplicate_group_is_frozen():
    group = DuplicateGroup(name="a", lines=(1, 2))
    with pytest.raises(dataclasses.FrozenInstanceError):
        group.name = "b"  # type: ignore[misc]


def test_repeated_calls_are_deterministic():
    lines = [f"b==1 {HASH_A}", "a", "b==2", "# c", "A==3"]
    first = parse_lock_lines(lines)
    second = parse_lock_lines(list(lines))
    assert first == second
    assert find_duplicates(first) == find_duplicates(second)
    assert find_unpinned(first) == find_unpinned(second)
    assert hash_coverage(first) == hash_coverage(second)


def test_parsing_the_repo_requirements_lock_is_fully_pinned_and_hashed():
    from pathlib import Path

    lock = Path(__file__).resolve().parent.parent / "requirements.lock"
    entries = parse_lock_lines(lock.read_text(encoding="utf-8").splitlines())
    assert entries
    assert find_unpinned(entries) == ()
    assert find_duplicates(entries) == ()
    assert hash_coverage(entries) == 1.0
