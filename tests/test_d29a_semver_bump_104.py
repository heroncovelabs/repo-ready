"""Unit tests for repo_ready.d29a_semver_bump_104."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_semver_bump_104 import (
    BumpLevel,
    ConventionalCommit,
    SemVer,
    SemVerBumpError,
    next_version,
    parse_commit_title,
    parse_commit_titles,
    parse_version,
)


# --- parse_version -----------------------------------------------------------

def test_parse_plain_version():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_zero_version():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_large_numbers_are_exact():
    big = 10**30
    assert parse_version(f"{big}.0.1") == SemVer(big, 0, 1)


def test_parse_prerelease_identifiers_typed():
    v = parse_version("1.0.0-alpha.1.0-x")
    assert v.prerelease == ("alpha", 1, "0-x")


def test_parse_build_metadata_kept_but_ignored_for_equality():
    v = parse_version("1.0.0+build.5")
    assert v.build == ("build", "5")
    assert v == parse_version("1.0.0")


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "01.2.3", "1.02.3",
     "1.2.3-", "1.2.3-01", "1.2.3+", "1.2.3-a..b", "a.b.c", "1.2.3\n"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemVerBumpError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.0, b"1.0.0", ["1.0.0"], ("1", 0, 0)])
def test_parse_version_rejects_wrong_type(value):
    with pytest.raises(TypeError):
        parse_version(value)


# --- SemVer record -----------------------------------------------------------

def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)


def test_semver_rejects_negative_component():
    with pytest.raises(SemVerBumpError):
        SemVer(0, -1, 0)


def test_semver_rejects_float_component():
    with pytest.raises(TypeError):
        SemVer(1.0, 0, 0)


def test_semver_rejects_list_prerelease():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc", 1])


def test_semver_rejects_bad_prerelease_identifier():
    with pytest.raises(SemVerBumpError):
        SemVer(1, 0, 0, ("rc.1",))


def test_semver_rejects_negative_prerelease_number():
    with pytest.raises(SemVerBumpError):
        SemVer(1, 0, 0, (-1,))


def test_semver_rejects_non_str_build():
    with pytest.raises(SemVerBumpError):
        SemVer(1, 0, 0, (), (5,))


def test_semver_str_roundtrip():
    text = "1.2.3-rc.1.x+meta.7"
    assert str(parse_version(text)) == text


def test_semver_is_immutable():
    v = SemVer(1, 0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.major = 2  # type: ignore[misc]


def test_semver_base_drops_prerelease_and_build():
    assert parse_version("2.3.4-beta+exp").base == SemVer(2, 3, 4)


def test_semver_ordering_numeric_components():
    assert parse_version("1.9.0") < parse_version("1.10.0") < parse_version("2.0.0")


def test_semver_prerelease_sorts_before_release():
    assert parse_version("1.0.0-rc.1") < parse_version("1.0.0")


def test_semver_prerelease_precedence_spec_example():
    ordered = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
    ]
    versions = [parse_version(t) for t in ordered]
    assert sorted(reversed(versions)) == versions


def test_semver_numeric_identifier_lower_than_alphanumeric():
    assert parse_version("1.0.0-1") < parse_version("1.0.0-alpha")


def test_semver_ordering_rejects_other_types():
    with pytest.raises(TypeError):
        _ = SemVer(1, 0, 0) < "1.0.0"  # type: ignore[operator]


def test_semver_equality_with_different_build_is_equal():
    assert parse_version("1.0.0+a") == parse_version("1.0.0+b")


# --- parse_commit_title ------------------------------------------------------

def test_parse_simple_title():
    c = parse_commit_title("fix: handle empty input")
    assert c == ConventionalCommit(type="fix", description="handle empty input")
    assert c.scope is None and c.breaking is False


def test_parse_scope_and_breaking_bang():
    c = parse_commit_title("feat(api/v2)!: drop legacy endpoint")
    assert c.type == "feat"
    assert c.scope == "api/v2"
    assert c.breaking is True


def test_parse_bang_without_scope():
    assert parse_commit_title("refactor!: rename").breaking is True


@pytest.mark.parametrize(
    "title",
    ["", "fix", "fix:", "fix:x", "Fix: upper type", "fix(): empty scope",
     "fix(a b): spaced scope", "fix: ", "fix:  x", "fix: x ", "fix: a\nb",
     "fix: x\n", "1fix: digits", "fix(sc)(x): nested", "feat!!: double bang"],
)
def test_parse_title_rejects_malformed(title):
    with pytest.raises(SemVerBumpError):
        parse_commit_title(title)


@pytest.mark.parametrize("value", [None, 5, b"fix: x", ["fix: x"]])
def test_parse_title_rejects_wrong_type(value):
    with pytest.raises(TypeError):
        parse_commit_title(value)


def test_commit_record_rejects_bad_type_field():
    with pytest.raises(SemVerBumpError):
        ConventionalCommit(type="Feat", description="x")


def test_commit_record_rejects_blank_description():
    with pytest.raises(SemVerBumpError):
        ConventionalCommit(type="fix", description="   ")


def test_commit_record_rejects_non_bool_breaking():
    with pytest.raises(TypeError):
        ConventionalCommit(type="fix", description="x", breaking=1)  # type: ignore[arg-type]


def test_commit_record_rejects_bad_scope():
    with pytest.raises(SemVerBumpError):
        ConventionalCommit(type="fix", description="x", scope="a b")


# --- parse_commit_titles -----------------------------------------------------

def test_parse_titles_keeps_input_order():
    result = parse_commit_titles(["fix: b", "feat: a", "docs: c"])
    assert [c.description for c in result] == ["b", "a", "c"]


def test_parse_titles_empty_iterable():
    assert parse_commit_titles([]) == ()


def test_parse_titles_accepts_generator():
    assert len(parse_commit_titles(f"fix: {i}" for i in range(3))) == 3


def test_parse_titles_rejects_single_string():
    with pytest.raises(TypeError):
        parse_commit_titles("fix: x")


def test_parse_titles_rejects_bytes():
    with pytest.raises(TypeError):
        parse_commit_titles(b"fix: x")


def test_parse_titles_rejects_non_iterable():
    with pytest.raises(TypeError):
        parse_commit_titles(42)  # type: ignore[arg-type]


def test_parse_titles_rejects_nested_list_element():
    with pytest.raises(TypeError):
        parse_commit_titles(["fix: ok", ["fix: nested"]])


def test_parse_titles_reports_malformed_element():
    with pytest.raises(SemVerBumpError):
        parse_commit_titles(["fix: ok", "nope"])


# --- BumpLevel and per-commit levels -----------------------------------------

def test_bump_levels_are_ordered():
    assert BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


@pytest.mark.parametrize(
    "title, level",
    [("fix: x", BumpLevel.PATCH), ("perf: x", BumpLevel.PATCH),
     ("feat: x", BumpLevel.MINOR), ("feat!: x", BumpLevel.MAJOR),
     ("fix(core)!: x", BumpLevel.MAJOR), ("docs: x", None),
     ("chore: x", None), ("ci: x", None), ("style: x", None)],
)
def test_commit_level_mapping(title, level):
    assert parse_commit_title(title).level == level


# --- next_version: bump rules -------------------------------------------------

def test_patch_bump_from_fix():
    assert next_version("1.2.3", ["fix: x"]) == SemVer(1, 2, 4)


def test_minor_bump_from_feat_resets_patch():
    assert next_version("1.2.3", ["feat: x"]) == SemVer(1, 3, 0)


def test_major_bump_from_breaking_resets_minor_and_patch():
    assert next_version("1.2.3", ["fix!: x"]) == SemVer(2, 0, 0)


def test_highest_level_wins_regardless_of_order():
    a = next_version("1.0.0", ["fix: a", "feat: b", "fix: c"])
    b = next_version("1.0.0", ["fix: c", "feat: b", "fix: a"])
    assert a == b == SemVer(1, 1, 0)


def test_breaking_dominates_feat_and_fix():
    assert next_version("1.0.0", ["feat: a", "feat!: b", "fix: c"]) == SemVer(2, 0, 0)


def test_non_release_types_return_none():
    assert next_version("1.0.0", ["docs: a", "chore: b", "ci: c"]) is None


def test_empty_titles_return_none():
    assert next_version("1.0.0", []) is None


def test_zero_major_breaking_bumps_major():
    assert next_version("0.4.2", ["refactor!: x"]) == SemVer(1, 0, 0)


def test_accepts_semver_record_as_current():
    assert next_version(SemVer(0, 0, 0), ["feat: first"]) == SemVer(0, 1, 0)


def test_boundary_large_version_bumps_exactly():
    big = 10**20
    assert next_version(f"{big}.{big}.{big}", ["fix: x"]) == SemVer(big, big, big + 1)


def test_build_metadata_not_carried_to_next_version():
    assert str(next_version("1.0.0+meta", ["fix: x"])) == "1.0.1"


# --- next_version: pre-release handling ---------------------------------------

def test_final_release_from_prerelease_uses_pending_base():
    assert next_version("1.2.0-rc.3", ["fix: x"]) == SemVer(1, 2, 0)


def test_final_release_from_prerelease_with_feat_keeps_pending_base():
    assert next_version("1.2.0-rc.3", ["feat: x"]) == SemVer(1, 2, 0)


def test_breaking_change_moves_pending_base_to_next_major():
    assert next_version("1.2.0-rc.1", ["feat!: x"]) == SemVer(2, 0, 0)


def test_breaking_change_on_pending_major_base_keeps_it():
    assert next_version("1.0.0-rc.1", ["fix!: x"]) == SemVer(1, 0, 0)


def test_feat_moves_pending_patch_base_to_next_minor():
    assert next_version("1.2.1-rc.1", ["feat: x"]) == SemVer(1, 3, 0)


def test_fix_keeps_pending_base_exactly():
    assert next_version("1.2.1-rc.1", ["fix: x"]) == SemVer(1, 2, 1)


def test_prerelease_first_bump_from_final():
    assert next_version("1.2.3", ["feat: x"], prerelease="rc") == SemVer(1, 3, 0, ("rc", 1))


def test_prerelease_counter_increments_for_same_base_and_identifier():
    assert next_version("1.3.0-rc.1", ["fix: x"], prerelease="rc") == SemVer(1, 3, 0, ("rc", 2))


def test_prerelease_counter_resets_for_different_identifier():
    assert next_version("1.3.0-beta.4", ["fix: x"], prerelease="rc") == SemVer(1, 3, 0, ("rc", 1))


def test_prerelease_counter_resets_for_different_base():
    assert next_version("1.2.1-rc.5", ["feat: x"], prerelease="rc") == SemVer(1, 3, 0, ("rc", 1))


def test_prerelease_counter_increments_when_pending_base_is_kept():
    assert next_version("1.2.0-rc.5", ["feat: x"], prerelease="rc") == SemVer(1, 2, 0, ("rc", 6))


def test_prerelease_non_numeric_suffix_restarts_counter():
    assert next_version("1.3.0-rc.x", ["fix: x"], prerelease="rc") == SemVer(1, 3, 0, ("rc", 1))


def test_prerelease_with_no_release_commits_returns_none():
    assert next_version("1.2.0-rc.1", ["docs: x"], prerelease="rc") is None


def test_prerelease_identifier_numeric_rejected():
    with pytest.raises(SemVerBumpError):
        next_version("1.0.0", ["fix: x"], prerelease="1")


def test_prerelease_identifier_empty_rejected():
    with pytest.raises(SemVerBumpError):
        next_version("1.0.0", ["fix: x"], prerelease="")


def test_prerelease_identifier_bad_chars_rejected():
    with pytest.raises(SemVerBumpError):
        next_version("1.0.0", ["fix: x"], prerelease="rc.1")


def test_prerelease_identifier_wrong_type_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=1)  # type: ignore[arg-type]


def test_prerelease_identifier_bool_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=True)  # type: ignore[arg-type]


def test_prerelease_empty_list_is_not_treated_as_none():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=[])  # type: ignore[arg-type]


# --- next_version: invalid input ---------------------------------------------

def test_current_none_rejected():
    with pytest.raises(TypeError):
        next_version(None, ["fix: x"])  # type: ignore[arg-type]


def test_current_malformed_rejected():
    with pytest.raises(SemVerBumpError):
        next_version("v1.0.0", ["fix: x"])


def test_current_int_rejected():
    with pytest.raises(TypeError):
        next_version(100, ["fix: x"])  # type: ignore[arg-type]


def test_titles_single_string_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: x")


def test_titles_malformed_element_rejected_even_when_others_release():
    with pytest.raises(SemVerBumpError):
        next_version("1.0.0", ["feat: x", "not a title"])


def test_titles_non_str_element_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x", None])  # type: ignore[list-item]


def test_titles_none_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", None)  # type: ignore[arg-type]


def test_result_is_semver_instance():
    assert isinstance(next_version("1.0.0", ["fix: x"]), SemVer)
