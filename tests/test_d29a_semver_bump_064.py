"""Unit tests for repo_ready.d29a_semver_bump_064 (variant d29a-064)."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_semver_bump_064 import (
    MAX_COMPONENT,
    BumpResult,
    ParsedCommit,
    SemVer,
    SemverBumpError,
    next_version,
    parse_commit_title,
    parse_version,
)


# --- parse_version -----------------------------------------------------------

def test_parse_plain_version():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_zero_version():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_prerelease_identifiers():
    assert parse_version("1.0.0-alpha.1.x-y").prerelease == ("alpha", "1", "x-y")


def test_parse_drops_build_metadata():
    assert parse_version("1.0.0-rc.1+build.5") == SemVer(1, 0, 0, ("rc", "1"))


def test_parse_max_component_boundary():
    v = parse_version(f"{MAX_COMPONENT}.{MAX_COMPONENT}.{MAX_COMPONENT}")
    assert v.major == MAX_COMPONENT


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3\n",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-rc..1",
        "1.2.3+",
        "1.2.3-rc_1",
        "-1.2.3",
        "1.2.3-\u0661",
    ],
)
def test_parse_rejects_malformed_versions(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


def test_parse_rejects_component_above_max():
    with pytest.raises(SemverBumpError):
        parse_version(f"{MAX_COMPONENT + 1}.0.0")


def test_parse_rejects_huge_digit_string_without_int_conversion_error():
    with pytest.raises(SemverBumpError):
        parse_version("9" * 5000 + ".0.0")


def test_parse_rejects_numeric_prerelease_with_leading_zero():
    with pytest.raises(SemverBumpError):
        parse_version("1.0.0-0123")


def test_parse_rejects_non_str_version():
    with pytest.raises(TypeError):
        parse_version(123)


def test_parse_rejects_bytes_version():
    with pytest.raises(TypeError):
        parse_version(b"1.0.0")


# --- SemVer validation and precedence ---------------------------------------

def test_semver_str_roundtrip():
    assert str(SemVer(1, 2, 3, ("rc", "1"))) == "1.2.3-rc.1"


def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)


def test_semver_rejects_float_component():
    with pytest.raises(TypeError):
        SemVer(1.0, 0, 0)


def test_semver_rejects_negative_component():
    with pytest.raises(SemverBumpError):
        SemVer(0, -1, 0)


def test_semver_rejects_list_prerelease():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc"])


def test_semver_rejects_non_str_prerelease_identifier():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ("rc", 1))


def test_semver_rejects_invalid_prerelease_identifier():
    with pytest.raises(SemverBumpError):
        SemVer(1, 0, 0, ("rc.1",))


def test_precedence_prerelease_before_release():
    assert parse_version("1.0.0-rc.1") < parse_version("1.0.0")


def test_precedence_numeric_identifiers_compare_numerically():
    assert parse_version("1.0.0-rc.2") < parse_version("1.0.0-rc.10")


def test_precedence_numeric_lower_than_alphanumeric():
    assert parse_version("1.0.0-1") < parse_version("1.0.0-alpha")


def test_precedence_longer_prerelease_wins_on_tie():
    assert parse_version("1.0.0-alpha") < parse_version("1.0.0-alpha.1")


def test_precedence_ignores_build_metadata_equality():
    assert parse_version("1.0.0+a") == parse_version("1.0.0+b")


def test_semver_ordering_rejects_non_semver():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0) < "1.0.0"  # noqa: B015


# --- parse_commit_title ------------------------------------------------------

def test_parse_feat_is_minor():
    c = parse_commit_title("feat: add exporter")
    assert c == ParsedCommit("feat: add exporter", "feat", None, "add exporter", False, "minor")


def test_parse_fix_with_scope_is_patch():
    c = parse_commit_title("fix(api): handle empty body")
    assert c.scope == "api"
    assert c.level == "patch"


def test_parse_perf_is_patch():
    assert parse_commit_title("perf: faster").level == "patch"


@pytest.mark.parametrize("ctype", ["build", "chore", "ci", "docs", "refactor", "revert", "style", "test"])
def test_parse_non_release_types_have_no_level(ctype):
    assert parse_commit_title(f"{ctype}: x").level == "none"


def test_parse_bang_is_breaking_major():
    c = parse_commit_title("feat(core)!: drop python 3.10")
    assert c.breaking is True
    assert c.level == "major"


def test_parse_bang_on_non_release_type_is_major():
    assert parse_commit_title("docs!: rewrite").level == "major"


def test_parse_scope_with_hyphen_and_slash():
    assert parse_commit_title("fix(ui/nav-bar): x").scope == "ui/nav-bar"


@pytest.mark.parametrize(
    "title",
    [
        "",
        " feat: x",
        "feat: x ",
        "feat:x",
        "feat:  x",
        "feat: ",
        "feat(): x",
        "feat( api): x",
        "feat(api ): x",
        "Feat: x",
        "feat-x: y",
        "wip: x",
        "unknown: x",
        "feat: x\ny",
        "feat: x\x00",
        "feat: x\x7f",
        "feat x",
        "feat(a(b)): x",
    ],
)
def test_parse_rejects_malformed_titles(title):
    with pytest.raises(SemverBumpError):
        parse_commit_title(title)


def test_parse_rejects_non_str_title():
    with pytest.raises(TypeError):
        parse_commit_title(None)


def test_parse_rejects_list_title():
    with pytest.raises(TypeError):
        parse_commit_title(["feat: x"])


def test_parsed_commit_is_frozen():
    c = parse_commit_title("fix: x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.level = "major"  # type: ignore[misc]


# --- next_version: release levels --------------------------------------------

def test_fix_bumps_patch():
    assert next_version("1.2.3", ["fix: a"]).next == SemVer(1, 2, 4)


def test_feat_bumps_minor_and_resets_patch():
    assert next_version("1.2.3", ["feat: a"]).next == SemVer(1, 3, 0)


def test_breaking_bumps_major_and_resets_lower():
    assert next_version("1.2.3", ["feat!: a"]).next == SemVer(2, 0, 0)


def test_highest_level_wins_regardless_of_order():
    titles = ["fix: a", "feat: b", "fix!: c", "feat: d"]
    assert next_version("1.0.0", titles).level == "major"
    assert next_version("1.0.0", list(reversed(titles))).next == SemVer(2, 0, 0)


def test_minor_beats_patch():
    assert next_version("1.0.0", ["fix: a", "feat: b", "perf: c"]).next == SemVer(1, 1, 0)


def test_empty_titles_leave_version_unchanged():
    result = next_version("1.2.3", [])
    assert result.next == SemVer(1, 2, 3)
    assert result.level == "none"
    assert result.releasable == ()
    assert result.ignored == ()


def test_only_non_release_titles_leave_version_unchanged():
    result = next_version("1.2.3", ["docs: a", "chore: b", "ci: c"])
    assert result.next == SemVer(1, 2, 3)
    assert result.level == "none"
    assert [c.type for c in result.ignored] == ["docs", "chore", "ci"]


def test_zero_version_breaking_still_major():
    assert next_version("0.4.2", ["feat!: x"]).next == SemVer(1, 0, 0)


def test_zero_version_feat_is_minor():
    assert next_version("0.0.0", ["feat: first"]).next == SemVer(0, 1, 0)


def test_result_is_bump_result_with_inputs():
    result = next_version("1.0.0", ["fix: a", "docs: b"])
    assert isinstance(result, BumpResult)
    assert result.current == SemVer(1, 0, 0)
    assert result.level == "patch"


def test_releasable_and_ignored_keep_input_order():
    titles = ["docs: a", "fix: b", "chore: c", "feat: d"]
    result = next_version("1.0.0", titles)
    assert [c.title for c in result.releasable] == ["fix: b", "feat: d"]
    assert [c.title for c in result.ignored] == ["docs: a", "chore: c"]


def test_accepts_semver_instance_as_current():
    assert next_version(SemVer(2, 0, 0), ["fix: a"]).next == SemVer(2, 0, 1)


def test_accepts_generator_of_titles():
    result = next_version("1.0.0", (t for t in ["feat: a", "fix: b"]))
    assert result.next == SemVer(1, 1, 0)


def test_accepts_tuple_of_titles():
    assert next_version("1.0.0", ("fix: a",)).next == SemVer(1, 0, 1)


def test_next_version_is_deterministic():
    titles = ["feat: a", "fix!: b", "docs: c"]
    assert next_version("3.1.4", titles) == next_version("3.1.4", titles)


def test_next_is_strictly_greater_for_releasable_titles():
    for title in ["fix: a", "feat: a", "feat!: a"]:
        result = next_version("1.2.3", [title])
        assert result.next > result.current


# --- next_version: prerelease handling ---------------------------------------

def test_graduate_prerelease_on_patch_drops_prerelease():
    assert next_version("1.2.3-rc.1", ["fix: a"]).next == SemVer(1, 2, 3)


def test_graduate_minor_prerelease_with_zero_patch():
    assert next_version("1.2.0-rc.1", ["feat: a"]).next == SemVer(1, 2, 0)


def test_minor_prerelease_with_nonzero_patch_bumps_minor():
    assert next_version("1.2.1-rc.1", ["feat: a"]).next == SemVer(1, 3, 0)


def test_graduate_major_prerelease_with_zero_minor_and_patch():
    assert next_version("2.0.0-rc.3", ["feat!: a"]).next == SemVer(2, 0, 0)


def test_major_prerelease_with_nonzero_minor_bumps_major():
    assert next_version("2.1.0-rc.1", ["feat!: a"]).next == SemVer(3, 0, 0)


def test_no_releasable_commits_graduate_nothing():
    assert next_version("1.2.0-rc.1", ["docs: a"]).next == SemVer(1, 2, 0, ("rc", "1"))


def test_prerelease_result_is_below_plain_release_target():
    result = next_version("1.2.3", ["fix: a"], prerelease="rc")
    assert result.next == SemVer(1, 2, 4, ("rc", "1"))
    assert result.next < SemVer(1, 2, 4)


def test_new_prerelease_from_stable_with_identifier():
    assert next_version("1.2.3", ["feat: a"], prerelease="beta").next == SemVer(1, 3, 0, ("beta", "1"))


def test_prerelease_counter_increments_on_same_line():
    assert next_version("1.2.0-rc.1", [], prerelease="rc").next == SemVer(1, 2, 0, ("rc", "2"))


def test_prerelease_counter_increments_with_feat_on_same_line():
    assert next_version("1.2.0-rc.4", ["feat: a"], prerelease="rc").next == SemVer(1, 2, 0, ("rc", "5"))


def test_prerelease_counter_appended_when_no_numeric_tail():
    assert next_version("1.2.0-rc", [], prerelease="rc").next == SemVer(1, 2, 0, ("rc", "1"))


def test_prerelease_different_identifier_starts_new_line():
    assert next_version("1.2.0-alpha.3", ["feat: a"], prerelease="rc").next == SemVer(1, 2, 0, ("rc", "1"))


def test_prerelease_identifier_change_on_same_core_is_new_line():
    assert next_version("1.2.0-alpha.3", [], prerelease="rc").next == SemVer(1, 2, 0, ("alpha", "3"))


def test_prerelease_major_from_pending_minor_line_restarts_counter():
    assert next_version("1.2.0-rc.3", ["feat!: a"], prerelease="rc").next == SemVer(2, 0, 0, ("rc", "1"))


def test_prerelease_with_no_releasable_and_stable_current_is_unchanged():
    result = next_version("1.2.3", ["docs: a"], prerelease="rc")
    assert result.next == SemVer(1, 2, 3)


def test_prerelease_increment_is_strictly_greater():
    result = next_version("1.2.0-rc.1", [], prerelease="rc")
    assert result.next > result.current


# --- next_version: boundary values and overflow ------------------------------

def test_patch_at_max_minus_one_is_max():
    v = SemVer(1, 2, MAX_COMPONENT - 1)
    assert next_version(v, ["fix: a"]).next == SemVer(1, 2, MAX_COMPONENT)


def test_patch_overflow_raises():
    v = SemVer(1, 2, MAX_COMPONENT)
    with pytest.raises(SemverBumpError):
        next_version(v, ["fix: a"])


def test_major_overflow_raises():
    with pytest.raises(SemverBumpError):
        next_version(SemVer(MAX_COMPONENT, 0, 0), ["feat!: a"])


def test_numeric_prerelease_counter_overflow_raises():
    v = SemVer(1, 0, 0, ("rc", str(MAX_COMPONENT)))
    with pytest.raises(SemverBumpError):
        next_version(v, [], prerelease="rc")


def test_no_releasable_at_max_is_unchanged_without_error():
    v = SemVer(MAX_COMPONENT, MAX_COMPONENT, MAX_COMPONENT)
    assert next_version(v, ["docs: a"]).next == v


# --- next_version: invalid input ---------------------------------------------

def test_rejects_malformed_current_version():
    with pytest.raises(SemverBumpError):
        next_version("1.2", ["fix: a"])


def test_rejects_non_str_non_semver_current():
    with pytest.raises(TypeError):
        next_version(1, ["fix: a"])


def test_rejects_none_current():
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])


def test_rejects_single_string_as_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")


def test_rejects_bytes_as_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", b"fix: a")


def test_rejects_non_iterable_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", 42)


def test_rejects_none_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", None)


def test_rejects_list_element_in_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", [["fix: a"]])


def test_rejects_none_element_in_titles():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a", None])


def test_rejects_malformed_title_in_batch():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a", "not a commit"])


def test_rejects_empty_string_title_in_batch():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a", ""])


def test_rejects_unknown_type_even_when_other_titles_valid():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["feat: a", "wip: b"])


@pytest.mark.parametrize("bad", ["", "rc.1", "01", "rc..x", "rc!", "a b"])
def test_rejects_malformed_prerelease_identifier(bad):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a"], prerelease=bad)


def test_rejects_numeric_prerelease_identifier():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a"], prerelease="1")


def test_rejects_non_str_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)


def test_rejects_false_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=False)


def test_rejects_empty_list_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=[])


def test_prerelease_none_means_no_prerelease():
    assert next_version("1.0.0", ["fix: a"], prerelease=None).next == SemVer(1, 0, 1)


def test_positional_prerelease_is_not_accepted():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], "rc")  # type: ignore[misc]
