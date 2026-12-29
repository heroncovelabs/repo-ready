"""Unit tests for repo_ready.d29a_semver_bump_044 (variant d29a-044)."""

from __future__ import annotations

import pytest

from repo_ready.d29a_semver_bump_044 import (
    BumpKind,
    BumpResult,
    CommitRecord,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    compute_bump,
    format_semver,
    next_version,
    parse_commit,
    parse_conventional_title,
    parse_semver,
)


# ---------------------------------------------------------------- parse_semver


def test_parse_semver_plain():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_semver_zero():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)


def test_parse_semver_prerelease_and_build():
    parsed = parse_semver("1.0.0-rc.1.alpha-2+build.5")
    assert parsed.prerelease == ("rc", "1", "alpha-2")
    assert parsed.build == ("build", "5")


def test_parse_semver_rejects_v_prefix():
    with pytest.raises(SemverBumpError):
        parse_semver("v1.2.3")


def test_parse_semver_rejects_leading_zero():
    with pytest.raises(SemverBumpError):
        parse_semver("01.2.3")


def test_parse_semver_rejects_leading_zero_prerelease_number():
    with pytest.raises(SemverBumpError):
        parse_semver("1.0.0-01")


def test_parse_semver_rejects_missing_component():
    with pytest.raises(SemverBumpError):
        parse_semver("1.2")


def test_parse_semver_rejects_whitespace():
    with pytest.raises(SemverBumpError):
        parse_semver(" 1.2.3")
    with pytest.raises(SemverBumpError):
        parse_semver("1.2.3\n")


def test_parse_semver_rejects_empty_prerelease_identifier():
    with pytest.raises(SemverBumpError):
        parse_semver("1.0.0-rc..1")


def test_parse_semver_rejects_non_ascii_digits():
    with pytest.raises(SemverBumpError):
        parse_semver("\u0661.0.0")


def test_parse_semver_rejects_non_str():
    with pytest.raises(TypeError):
        parse_semver(123)
    with pytest.raises(TypeError):
        parse_semver(None)
    with pytest.raises(TypeError):
        parse_semver(b"1.2.3")


def test_format_semver_round_trip_with_metadata():
    assert format_semver(parse_semver("1.2.3-beta.2+sha.9")) == "1.2.3-beta.2+sha.9"


def test_format_semver_rejects_non_semver():
    with pytest.raises(TypeError):
        format_semver("1.2.3")  # type: ignore[arg-type]


def test_semver_constructor_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]


def test_semver_constructor_rejects_negative_component():
    with pytest.raises(SemverBumpError):
        SemVer(1, -1, 0)


def test_semver_constructor_rejects_invalid_prerelease_identifier():
    with pytest.raises(SemverBumpError):
        SemVer(1, 0, 0, ("bad id",))


def test_semver_constructor_rejects_list_prerelease():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]


def test_semver_constructor_rejects_invalid_build_identifier():
    with pytest.raises(SemverBumpError):
        SemVer(1, 0, 0, (), ("",))


def test_semver_huge_component_is_exact():
    big = 10**30
    assert parse_semver(f"{big}.0.0").major == big


# ------------------------------------------------- parse_conventional_title


def test_title_feat_is_minor():
    c = parse_conventional_title("feat: add export")
    assert c == ConventionalCommit("feat: add export", "feat", None, "add export", False, BumpKind.MINOR)


def test_title_fix_is_patch():
    assert parse_conventional_title("fix: handle empty").bump is BumpKind.PATCH


def test_title_perf_is_patch():
    assert parse_conventional_title("perf: cache lookups").bump is BumpKind.PATCH


@pytest.mark.parametrize("kind", ["docs", "chore", "ci", "refactor", "test", "style", "build", "custom"])
def test_title_other_types_do_not_bump(kind):
    assert parse_conventional_title(f"{kind}: something").bump is BumpKind.NONE


def test_title_scope_is_captured():
    c = parse_conventional_title("fix(parser): trim spaces")
    assert c.scope == "parser"
    assert c.type == "fix"


def test_title_bang_is_breaking_major():
    c = parse_conventional_title("feat(api)!: drop v1 endpoint")
    assert c.breaking is True
    assert c.bump is BumpKind.MAJOR


def test_title_bang_without_scope_is_breaking():
    c = parse_conventional_title("docs!: rewrite")
    assert c.breaking is True
    assert c.bump is BumpKind.MAJOR


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "no colon here",
        "feat:missing space",
        "feat: ",
        "feat:   ",
        "Feat: uppercase type",
        "feat(): empty scope",
        "feat(scope: unclosed",
        ": no type",
        "feat: line one\nline two",
        "feat scope: x",
    ],
)
def test_title_malformed_rejected(bad):
    with pytest.raises(SemverBumpError):
        parse_conventional_title(bad)


def test_title_rejects_non_str():
    with pytest.raises(TypeError):
        parse_conventional_title(None)
    with pytest.raises(TypeError):
        parse_conventional_title(["feat: x"])


# ------------------------------------------------------------- parse_commit


def test_commit_record_breaking_footer_is_major():
    rec = CommitRecord("fix: change defaults", "Details.\n\nBREAKING CHANGE: defaults moved")
    c = parse_commit(rec)
    assert c.breaking is True
    assert c.bump is BumpKind.MAJOR


def test_commit_record_breaking_hyphen_footer_is_major():
    rec = CommitRecord("chore: x", "BREAKING-CHANGE: y")
    assert parse_commit(rec).bump is BumpKind.MAJOR


def test_commit_record_footer_must_start_line():
    rec = CommitRecord("fix: x", "Mention BREAKING CHANGE: inline")
    assert parse_commit(rec).bump is BumpKind.PATCH


def test_commit_record_lowercase_footer_is_not_breaking():
    rec = CommitRecord("fix: x", "breaking change: no")
    assert parse_commit(rec).breaking is False


def test_parse_commit_plain_string():
    assert parse_commit("feat: y").bump is BumpKind.MINOR


def test_parse_commit_rejects_other_types():
    with pytest.raises(TypeError):
        parse_commit(("feat: x", ""))
    with pytest.raises(TypeError):
        parse_commit(None)


def test_commit_record_rejects_non_str_title():
    with pytest.raises(TypeError):
        CommitRecord(42)  # type: ignore[arg-type]


def test_commit_record_rejects_non_str_body():
    with pytest.raises(TypeError):
        CommitRecord("fix: x", None)  # type: ignore[arg-type]


def test_commit_record_malformed_title_raises_on_parse():
    with pytest.raises(SemverBumpError):
        parse_commit(CommitRecord("nope", "BREAKING CHANGE: x"))


# ------------------------------------------------------ bump and next version


def test_no_commits_gives_no_release():
    result = compute_bump("1.2.3", [])
    assert result.bump is BumpKind.NONE
    assert result.next_version is None
    assert result.commits == ()


def test_only_non_releasing_commits_give_no_release():
    assert next_version("1.2.3", ["docs: a", "chore: b"]) is None


def test_fix_bumps_patch():
    assert format_semver(next_version("1.2.3", ["fix: a"])) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch():
    assert format_semver(next_version("1.2.3", ["feat: a"])) == "1.3.0"


def test_breaking_bumps_major_and_resets():
    assert format_semver(next_version("1.2.3", ["feat!: a"])) == "2.0.0"


def test_strongest_bump_wins_regardless_of_order():
    a = format_semver(next_version("1.2.3", ["fix: a", "feat: b", "docs: c"]))
    b = format_semver(next_version("1.2.3", ["docs: c", "feat: b", "fix: a"]))
    assert a == b == "1.3.0"


def test_duplicate_commits_do_not_change_result():
    assert format_semver(next_version("1.2.3", ["fix: a", "fix: a"])) == "1.2.4"


def test_major_from_zero_series():
    assert format_semver(next_version("0.9.4", ["feat!: break"])) == "1.0.0"


def test_minor_from_zero_series_stays_pre_one():
    assert format_semver(next_version("0.9.4", ["feat: x"])) == "0.10.0"


def test_build_metadata_dropped_from_next_version():
    assert format_semver(next_version("1.2.3+meta", ["fix: a"])) == "1.2.4"


def test_next_version_accepts_semver_instance():
    assert format_semver(next_version(SemVer(1, 2, 3), ["fix: a"])) == "1.2.4"


def test_huge_versions_do_not_overflow():
    big = 10**40
    assert format_semver(next_version(f"{big}.0.0", ["feat: a"])) == f"{big}.1.0"


def test_compute_bump_result_fields():
    result = compute_bump("1.0.0", ["fix: a", "feat(x): b"])
    assert isinstance(result, BumpResult)
    assert result.current == SemVer(1, 0, 0)
    assert result.bump is BumpKind.MINOR
    assert format_semver(result.next_version) == "1.1.0"


def test_commits_ordered_deterministically():
    result = compute_bump(
        "1.0.0",
        ["docs: z", "fix(b): y", "feat: x", "fix(a): w", "feat!: v"],
    )
    titles = [c.title for c in result.commits]
    assert titles == ["feat!: v", "feat: x", "fix(a): w", "fix(b): y", "docs: z"]


def test_ordering_is_independent_of_input_order():
    items = ["fix: b", "feat: a", "docs: c"]
    r1 = compute_bump("1.0.0", items)
    r2 = compute_bump("1.0.0", list(reversed(items)))
    assert r1.commits == r2.commits


def test_tuple_input_accepted():
    assert format_semver(next_version("1.0.0", ("fix: a",))) == "1.0.1"


def test_commits_must_be_list_or_tuple():
    with pytest.raises(TypeError):
        compute_bump("1.0.0", "fix: a")
    with pytest.raises(TypeError):
        compute_bump("1.0.0", {"fix: a"})
    with pytest.raises(TypeError):
        compute_bump("1.0.0", None)


def test_commit_element_of_wrong_type_is_rejected():
    with pytest.raises(TypeError):
        compute_bump("1.0.0", ["fix: a", ["feat: b"]])


def test_commit_element_malformed_is_rejected():
    with pytest.raises(SemverBumpError):
        compute_bump("1.0.0", ["fix: a", "garbage"])


def test_malformed_record_rejected_even_when_it_cannot_change_bump():
    with pytest.raises(SemverBumpError):
        compute_bump("1.0.0", ["feat: a", "not a title"])


def test_current_must_be_str_or_semver():
    with pytest.raises(TypeError):
        compute_bump(None, ["fix: a"])
    with pytest.raises(TypeError):
        compute_bump((1, 0, 0), ["fix: a"])


def test_current_malformed_rejected():
    with pytest.raises(SemverBumpError):
        compute_bump("1.0", ["fix: a"])


# ------------------------------------------------------------ prerelease


def test_prerelease_from_stable_patch():
    assert format_semver(next_version("1.0.0", ["fix: a"], "rc")) == "1.0.1-rc.1"


def test_prerelease_from_stable_minor():
    assert format_semver(next_version("1.0.0", ["feat: a"], "beta")) == "1.1.0-beta.1"


def test_prerelease_from_stable_major():
    assert format_semver(next_version("1.4.2", ["feat!: a"], "alpha")) == "2.0.0-alpha.1"


def test_prerelease_counter_increments_for_same_core_and_label():
    assert format_semver(next_version("1.1.0-rc.1", ["feat: a"], "rc")) == "1.1.0-rc.2"


def test_prerelease_counter_resets_for_different_label():
    assert format_semver(next_version("1.1.0-rc.4", ["feat: a"], "beta")) == "1.1.0-beta.1"


def test_prerelease_counter_continues_for_same_core_graduation():
    assert format_semver(next_version("1.1.0-rc.4", ["feat: a"], "rc")) == "1.1.0-rc.5"


def test_prerelease_counter_resets_for_different_core():
    assert format_semver(next_version("1.1.3-rc.4", ["feat: a"], "rc")) == "1.2.0-rc.1"


def test_prerelease_counter_ignored_for_non_numeric_suffix():
    assert format_semver(next_version("1.1.0-rc.x", ["feat: a"], "rc")) == "1.1.0-rc.1"


def test_prerelease_counter_ignored_for_single_identifier():
    assert format_semver(next_version("1.1.0-rc", ["feat: a"], "rc")) == "1.1.0-rc.1"


def test_prerelease_current_patch_graduates_to_core():
    assert format_semver(next_version("1.2.3-rc.2", ["fix: a"])) == "1.2.3"


def test_prerelease_zero_patch_minor_graduates_to_core():
    assert format_semver(next_version("1.2.0-rc.1", ["feat: a"])) == "1.2.0"


def test_prerelease_zero_patch_fix_graduates_to_core():
    assert format_semver(next_version("1.2.0-rc.1", ["fix: a"])) == "1.2.0"


def test_prerelease_nonzero_patch_minor_moves_on():
    assert format_semver(next_version("1.2.3-rc.1", ["feat: a"])) == "1.3.0"


def test_prerelease_major_from_zero_zero_graduates():
    assert format_semver(next_version("2.0.0-rc.1", ["feat!: a"])) == "2.0.0"


def test_prerelease_major_from_nonzero_minor_moves_on():
    assert format_semver(next_version("2.1.0-rc.1", ["feat!: a"])) == "3.0.0"


def test_prerelease_current_with_graduation_and_label():
    assert format_semver(next_version("1.2.3-beta.1", ["fix: a"], "rc")) == "1.2.3-rc.1"


def test_prerelease_no_release_when_bump_none():
    assert next_version("1.0.0", ["docs: a"], "rc") is None


def test_prerelease_label_validated():
    for bad in ["", "1", "rc.1", "bad label", "-rc", "rc!"]:
        with pytest.raises(SemverBumpError):
            compute_bump("1.0.0", ["fix: a"], bad)


def test_prerelease_label_wrong_type_rejected():
    with pytest.raises(TypeError):
        compute_bump("1.0.0", ["fix: a"], 3)
    with pytest.raises(TypeError):
        compute_bump("1.0.0", ["fix: a"], b"rc")
    with pytest.raises(TypeError):
        compute_bump("1.0.0", ["fix: a"], False)


def test_prerelease_empty_string_is_not_none():
    with pytest.raises(SemverBumpError):
        compute_bump("1.0.0", ["fix: a"], "")


def test_prerelease_none_is_stable():
    assert format_semver(next_version("1.0.0", ["fix: a"], None)) == "1.0.1"


# ------------------------------------------------------------ public types


def test_bump_kind_ordering():
    assert BumpKind.NONE < BumpKind.PATCH < BumpKind.MINOR < BumpKind.MAJOR


def test_bump_result_is_frozen():
    result = compute_bump("1.0.0", ["fix: a"])
    with pytest.raises(Exception):
        result.bump = BumpKind.MAJOR  # type: ignore[misc]


def test_conventional_commit_is_frozen():
    c = parse_conventional_title("fix: a")
    with pytest.raises(Exception):
        c.type = "feat"  # type: ignore[misc]


def test_commit_record_is_frozen():
    rec = CommitRecord("fix: a")
    with pytest.raises(Exception):
        rec.title = "feat: b"  # type: ignore[misc]
