import dataclasses

import pytest

from repo_ready.d29a_semver_bump_094 import (
    BumpResult,
    Commit,
    ConventionalCommit,
    SemVer,
    bump_version,
    parse_commit,
    parse_version,
)


def v(text: str) -> SemVer:
    return parse_version(text)


# --- parse_version ---------------------------------------------------------


def test_parse_plain_version():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_zero_version():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_prerelease_and_build():
    parsed = parse_version("1.0.0-alpha.1+build.5")
    assert parsed.prerelease == ("alpha", "1")
    assert parsed.build == ("build", "5")
    assert str(parsed) == "1.0.0-alpha.1+build.5"


def test_parse_large_integers_are_exact():
    big = 10**400
    parsed = parse_version(f"{big}.0.0")
    assert parsed.major == big


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.-1",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-rc..1",
        "1.2.3+",
        "1.2.3+build..1",
        "1.2.3\n",
        " 1.2.3",
        "1.2.3 ",
    ],
)
def test_parse_rejects_invalid_strings(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.5, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_version(value)


# --- SemVer validation and ordering ----------------------------------------


def test_semver_rejects_bool_and_negative_parts():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)
    with pytest.raises(TypeError):
        SemVer(1, 2.0, 0)
    with pytest.raises(ValueError):
        SemVer(-1, 0, 0)


def test_semver_rejects_bad_prerelease_identifier():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("01",))
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]


def test_semver_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        SemVer(1, 0, 0).major = 2  # type: ignore[misc]


def test_precedence_follows_semver_spec_examples():
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "2.0.0",
        "2.1.0",
        "2.1.1",
    ]
    versions = [v(text) for text in ordered]
    assert sorted(reversed(versions)) == versions
    for lower, higher in zip(versions, versions[1:]):
        assert lower < higher
        assert higher > lower
        assert lower <= higher
        assert higher >= lower


def test_numeric_prerelease_identifiers_compare_numerically():
    assert v("1.0.0-2") < v("1.0.0-10")


def test_build_metadata_ignored_for_precedence():
    assert not v("1.0.0+a") < v("1.0.0+b")
    assert not v("1.0.0+a") > v("1.0.0+b")


def test_comparison_with_non_semver_is_not_implemented():
    with pytest.raises(TypeError):
        _ = v("1.0.0") < "2.0.0"  # type: ignore[operator]


def test_str_roundtrip_and_core():
    text = "3.4.5-rc.2+meta"
    assert str(parse_version(text)) == text
    assert parse_version(text).core == SemVer(3, 4, 5)


# --- Commit / parse_commit -------------------------------------------------


def test_parse_commit_feat_with_scope():
    commit = parse_commit("feat(api): add endpoint")
    assert commit == ConventionalCommit(
        title="feat(api): add endpoint",
        type="feat",
        scope="api",
        description="add endpoint",
        breaking=False,
        level="minor",
    )


def test_parse_commit_without_scope():
    commit = parse_commit("fix: handle null")
    assert commit is not None
    assert commit.scope is None
    assert commit.level == "patch"


def test_parse_commit_bang_marks_breaking():
    commit = parse_commit("docs(api)!: rewrite")
    assert commit is not None
    assert commit.breaking is True
    assert commit.level == "major"


def test_parse_commit_breaking_footer_in_body():
    commit = parse_commit("chore: tidy", "Details\n\nBREAKING CHANGE: removed flag")
    assert commit is not None
    assert commit.breaking is True
    assert commit.level == "major"


def test_parse_commit_breaking_footer_with_hyphen():
    commit = parse_commit("fix: x", "BREAKING-CHANGE: gone")
    assert commit is not None
    assert commit.breaking is True


def test_breaking_footer_must_start_a_line():
    commit = parse_commit("fix: x", "see BREAKING CHANGE: nope")
    assert commit is not None
    assert commit.breaking is False


@pytest.mark.parametrize("ctype", ["docs", "chore", "ci", "style", "test", "wip"])
def test_non_bumping_types(ctype):
    commit = parse_commit(f"{ctype}: something")
    assert commit is not None
    assert commit.level == "none"


@pytest.mark.parametrize(
    "title",
    [
        "",
        "Add feature",
        "feat add",
        "feat:",
        "feat: ",
        "feat:  two spaces",
        "feat: trailing ",
        "Feat: upper case type",
        "feat(): empty scope",
        "feat(a b): spaced scope",
        "feat: line\nbreak",
        "feat: line\r\nbreak",
        "feat!:",
        "fe-at: hyphen",
        " feat: leading space",
    ],
)
def test_parse_commit_malformed_returns_none(title):
    assert parse_commit(title) is None


@pytest.mark.parametrize("value", [None, 1, b"feat: x"])
def test_parse_commit_rejects_non_string_title(value):
    with pytest.raises(TypeError):
        parse_commit(value)


def test_parse_commit_rejects_non_string_body():
    with pytest.raises(TypeError):
        parse_commit("feat: x", None)


def test_commit_dataclass_validates_types():
    assert Commit("feat: x").body == ""
    with pytest.raises(TypeError):
        Commit(5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Commit("feat: x", b"")  # type: ignore[arg-type]


# --- bump_version: levels ---------------------------------------------------


def test_no_commits_gives_no_release():
    result = bump_version("1.2.3", [])
    assert isinstance(result, BumpResult)
    assert result.next_version is None
    assert result.level == "none"
    assert result.breaking is False
    assert result.parsed == ()
    assert result.malformed == ()
    assert result.current == SemVer(1, 2, 3)


def test_fix_bumps_patch():
    assert bump_version("1.2.3", ["fix: a"]).next_version == v("1.2.4")


def test_perf_bumps_patch():
    assert bump_version("1.2.3", ["perf: a"]).next_version == v("1.2.4")


def test_feat_bumps_minor_and_resets_patch():
    assert bump_version("1.2.3", ["feat: a"]).next_version == v("1.3.0")


def test_breaking_bumps_major_and_resets_lower():
    result = bump_version("1.2.3", ["feat!: a"])
    assert result.next_version == v("2.0.0")
    assert result.breaking is True
    assert result.level == "major"


def test_strongest_level_wins_regardless_of_order():
    titles = ["fix: a", "feat: b", "docs: c"]
    forward = bump_version("1.0.0", titles)
    backward = bump_version("1.0.0", list(reversed(titles)))
    assert forward.next_version == backward.next_version == v("1.1.0")
    assert forward.level == backward.level == "minor"


def test_breaking_among_many_commits_is_major():
    result = bump_version("1.0.0", ["fix: a", "chore: b", "docs!: c", "feat: d"])
    assert result.next_version == v("2.0.0")


def test_non_bumping_commits_leave_no_release():
    result = bump_version("1.0.0", ["docs: a", "chore: b"])
    assert result.next_version is None
    assert result.level == "none"
    assert len(result.parsed) == 2


def test_zero_major_breaking_bumps_major():
    assert bump_version("0.4.2", ["feat!: x"]).next_version == v("1.0.0")


def test_string_and_semver_current_are_equivalent():
    assert bump_version("0.1.0", ["fix: a"]) == bump_version(
        SemVer(0, 1, 0), ["fix: a"]
    )


def test_large_version_numbers_bump_exactly():
    big = 10**30
    result = bump_version(f"{big}.0.0", ["fix: a"])
    assert result.next_version == SemVer(big, 0, 1)


def test_build_metadata_dropped_from_next_version():
    result = bump_version("1.0.0+meta", ["fix: a"])
    assert result.next_version == v("1.0.1")
    assert result.current == v("1.0.0+meta")


# --- bump_version: commits and malformed records ---------------------------


def test_malformed_titles_are_reported_in_order_and_do_not_bump():
    result = bump_version("1.0.0", ["junk", "fix: real", "Also junk", ""])
    assert result.malformed == ("junk", "Also junk", "")
    assert [c.title for c in result.parsed] == ["fix: real"]
    assert result.next_version == v("1.0.1")


def test_only_malformed_gives_no_release():
    result = bump_version("1.0.0", ["nope"])
    assert result.next_version is None
    assert result.malformed == ("nope",)


def test_commit_objects_are_accepted_with_body():
    result = bump_version("1.0.0", [Commit("feat: x", "BREAKING CHANGE: y")])
    assert result.next_version == v("2.0.0")
    assert result.breaking is True


def test_commit_object_with_malformed_title_is_malformed():
    result = bump_version("1.0.0", [Commit("nope", "BREAKING CHANGE: y")])
    assert result.malformed == ("nope",)
    assert result.breaking is False
    assert result.next_version is None


def test_parsed_order_matches_input_order():
    result = bump_version("1.0.0", ["fix: a", "docs: b", "feat: c"])
    assert [c.description for c in result.parsed] == ["a", "b", "c"]


def test_generator_input_is_consumed_once():
    result = bump_version("1.0.0", (t for t in ["fix: a", "fix: b"]))
    assert len(result.parsed) == 2


def test_empty_iterable_of_other_type_accepted():
    assert bump_version("1.0.0", ()).next_version is None


@pytest.mark.parametrize("bad", [None, 5, 1.0, b"fix: a"])
def test_non_iterable_or_bytes_commits_rejected(bad):
    with pytest.raises(TypeError):
        bump_version("1.0.0", bad)


def test_str_commits_rejected_as_iteration_of_characters():
    with pytest.raises(TypeError):
        bump_version("1.0.0", "fix: a")


@pytest.mark.parametrize("bad", [None, 3, ["fix: a"], ("fix", "a")])
def test_non_string_commit_items_rejected(bad):
    with pytest.raises(TypeError):
        bump_version("1.0.0", ["fix: ok", bad])


@pytest.mark.parametrize("bad", [None, 1, 1.0, ("1", 0, 0), ["1.0.0"]])
def test_current_wrong_type_rejected(bad):
    with pytest.raises(TypeError):
        bump_version(bad, [])


def test_current_invalid_string_rejected():
    with pytest.raises(ValueError):
        bump_version("1.0", [])


# --- bump_version: pre-releases --------------------------------------------


def test_prerelease_from_release_starts_at_one():
    result = bump_version("1.2.3", ["feat: a"], prerelease="rc")
    assert result.next_version == v("1.3.0-rc.1")


def test_prerelease_increments_existing_counter():
    result = bump_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")
    assert result.next_version == v("1.3.0-rc.2")


def test_prerelease_same_core_no_commits_increments():
    result = bump_version("1.3.0-rc.4", ["docs: a"], prerelease="rc")
    assert result.next_version == v("1.3.0-rc.5")


def test_prerelease_different_identifier_restarts_at_one():
    result = bump_version("1.3.0-beta.3", ["fix: a"], prerelease="rc")
    assert result.next_version == v("1.3.0-rc.1")


def test_prerelease_with_bump_on_new_core_restarts():
    result = bump_version("1.3.0-rc.2", ["feat!: a"], prerelease="rc")
    assert result.next_version == v("2.0.0-rc.1")


def test_prerelease_without_counter_restarts_at_one():
    result = bump_version("1.3.0-rc", ["fix: a"], prerelease="rc")
    assert result.next_version == v("1.3.0-rc.1")


def test_prerelease_no_change_from_release_gives_none():
    result = bump_version("1.0.0", ["docs: a"], prerelease="rc")
    assert result.next_version is None


def test_graduate_prerelease_with_patch_keeps_core():
    result = bump_version("1.3.0-rc.2", ["fix: a"])
    assert result.next_version == v("1.3.0")


def test_graduate_prerelease_with_no_commits():
    result = bump_version("1.3.0-rc.2", [])
    assert result.next_version == v("1.3.0")
    assert result.level == "none"


def test_graduate_prerelease_with_feat_keeps_core():
    assert bump_version("1.3.0-rc.2", ["feat: a"]).next_version == v("1.3.0")


def test_graduate_prerelease_with_breaking_on_zero_patch_core():
    assert bump_version("2.0.0-rc.1", ["feat!: a"]).next_version == v("2.0.0")


def test_graduate_prerelease_with_breaking_on_nonzero_core_bumps_major():
    assert bump_version("2.1.0-rc.1", ["feat!: a"]).next_version == v("3.0.0")


@pytest.mark.parametrize("bad", ["", "1rc", "rc.", ".rc", "rc..1", "r c", "01"])
def test_invalid_prerelease_identifier_rejected(bad):
    with pytest.raises(ValueError):
        bump_version("1.0.0", ["fix: a"], prerelease=bad)


@pytest.mark.parametrize("bad", [5, True, b"rc", ["rc"]])
def test_prerelease_wrong_type_rejected(bad):
    with pytest.raises(TypeError):
        bump_version("1.0.0", ["fix: a"], prerelease=bad)


def test_prerelease_none_means_not_given():
    assert bump_version("1.0.0", ["fix: a"], prerelease=None).next_version == v(
        "1.0.1"
    )


# --- determinism and result shape ------------------------------------------


def test_repeated_calls_are_identical():
    titles = ["feat(x): a", "bogus", "fix: b", "docs!: c"]
    assert bump_version("1.0.0", titles) == bump_version("1.0.0", titles)


def test_result_is_frozen():
    result = bump_version("1.0.0", [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.level = "major"  # type: ignore[misc]
