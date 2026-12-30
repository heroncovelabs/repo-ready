import dataclasses

import pytest

from repo_ready.d30b_semver_bump_234 import (
    ConventionalCommit,
    SemverBumpError,
    Version,
    highest_bump,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
)


# --- parse_version ---------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30", Version(10, 20, 30)),
        ("1.0.0-alpha", Version(1, 0, 0, ("alpha",))),
        ("1.0.0-alpha.1", Version(1, 0, 0, ("alpha", "1"))),
        ("1.0.0-0A.is.legal", Version(1, 0, 0, ("0A", "is", "legal"))),
        ("1.0.0+build.5", Version(1, 0, 0)),
        ("1.0.0-rc.1+sha.abc", Version(1, 0, 0, ("rc", "1"))),
    ],
)
def test_parse_version_accepts_valid(text, expected):
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "01.2.3", "1.02.3",
     "1.2.03", "1.2.3-", "1.2.3-01", "1.2.3-a..b", "1.2.3+", "1.-2.3", "a.b.c"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


def test_parse_version_rejects_non_str():
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]


def test_version_str_round_trip():
    assert str(Version(1, 2, 3)) == "1.2.3"
    assert str(Version(1, 0, 0, ("rc", "2"))) == "1.0.0-rc.2"
    assert str(parse_version("4.5.6-beta.11")) == "4.5.6-beta.11"


def test_version_validates_fields():
    with pytest.raises(SemverBumpError):
        Version(-1, 0, 0)
    with pytest.raises(SemverBumpError):
        Version(1, True, 0)  # type: ignore[arg-type]
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, ("01",))
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, ("bad id",))
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]


def test_version_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Version(1, 0, 0).major = 2  # type: ignore[misc]


# --- parse_commit ----------------------------------------------------------


def test_parse_commit_basic_types():
    assert parse_commit("feat: add thing") == ConventionalCommit("feat", "add thing")
    assert parse_commit("fix(api): handle nil") == ConventionalCommit(
        "fix", "handle nil", scope="api"
    )


def test_parse_commit_lowercases_type_and_bang_marks_breaking():
    commit = parse_commit("FEAT(core)!: drop old api")
    assert commit.type == "feat"
    assert commit.scope == "core"
    assert commit.breaking is True
    assert commit.bump == "major"


def test_parse_commit_breaking_footer_in_body():
    commit = parse_commit("fix: thing", "details\n\nBREAKING CHANGE: removed x")
    assert commit.breaking is True
    assert commit.bump == "major"
    assert parse_commit("fix: thing", "BREAKING-CHANGE: y").breaking is True


def test_parse_commit_footer_must_start_a_line():
    assert parse_commit("fix: t", "note BREAKING CHANGE: no").breaking is False


@pytest.mark.parametrize(
    "title",
    ["", "no colon", "feat:missing space", "feat:  ", "feat: ", "feat(): x",
     "feat(a)(b): x", "1feat: x", "feat: trailing ", "feat: line\nbreak",
     "feat(scope\n): x", ": x"],
)
def test_parse_commit_rejects_malformed_titles(title):
    with pytest.raises(SemverBumpError):
        parse_commit(title)


def test_parse_commit_rejects_non_str_inputs():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit("feat: x", None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "commit, level",
    [
        (ConventionalCommit("feat", "x"), "minor"),
        (ConventionalCommit("fix", "x"), "patch"),
        (ConventionalCommit("perf", "x"), "patch"),
        (ConventionalCommit("docs", "x"), None),
        (ConventionalCommit("chore", "x"), None),
        (ConventionalCommit("feat", "x", breaking=True), "major"),
        (ConventionalCommit("docs", "x", breaking=True), "major"),
    ],
)
def test_commit_bump_levels(commit, level):
    assert commit.bump == level


# --- parse_commits / highest_bump -----------------------------------------


def test_parse_commits_sorted_deterministically():
    titles = ["fix(b): two", "feat: one", "fix(a): three", "fix: zero"]
    expected = ("feat", "fix", "fix", "fix")
    result = parse_commits(titles)
    assert tuple(c.type for c in result) == expected
    assert result == parse_commits(reversed(titles))
    assert [c.scope for c in result[1:]] == [None, "a", "b"]


def test_parse_commits_accepts_commit_objects_and_mixed():
    commit = ConventionalCommit("feat", "obj")
    assert parse_commits([commit, "fix: str"]) == parse_commits(["fix: str", commit])


def test_parse_commits_empty_and_single_str_rejected():
    assert parse_commits([]) == ()
    with pytest.raises(TypeError):
        parse_commits("feat: x")  # type: ignore[arg-type]


def test_parse_commits_rejects_bad_items():
    with pytest.raises(TypeError):
        parse_commits([42])  # type: ignore[list-item]
    with pytest.raises(SemverBumpError):
        parse_commits(["nope"])


def test_highest_bump_picks_max():
    assert highest_bump([]) is None
    assert highest_bump(["docs: x", "ci: y"]) is None
    assert highest_bump(["fix: a", "feat: b"]) == "minor"
    assert highest_bump(["feat: a", "fix!: b"]) == "major"
    assert highest_bump(["fix: a", "fix: b"]) == "patch"


# --- next_version: release bumps -------------------------------------------


def test_next_version_patch_minor_major():
    assert next_version("1.2.3", ["fix: x"]) == Version(1, 2, 4)
    assert next_version("1.2.3", ["feat: x", "fix: y"]) == Version(1, 3, 0)
    assert next_version("1.2.3", ["feat: x", "feat!: y"]) == Version(2, 0, 0)


def test_next_version_accepts_version_object():
    assert next_version(Version(0, 1, 0), ["fix: x"]) == Version(0, 1, 1)


def test_next_version_none_when_not_releasable():
    assert next_version("1.2.3", []) is None
    assert next_version("1.2.3", ["docs: x", "chore: y", "test: z"]) is None


def test_next_version_zero_major_breaking_goes_to_one():
    assert next_version("0.9.4", ["refactor!: x"]) == Version(1, 0, 0)


def test_next_version_boundary_values_roll_over():
    assert next_version("0.0.0", ["fix: x"]) == Version(0, 0, 1)
    assert next_version("1.9.9", ["feat: x"]) == Version(1, 10, 0)
    assert next_version("9.9.9", ["fix: x"]) == Version(9, 9, 10)


def test_next_version_accepts_commit_objects():
    commit = ConventionalCommit("fix", "x", breaking=True)
    assert next_version("1.0.0", [commit]) == Version(2, 0, 0)


def test_next_version_drops_build_metadata():
    assert str(next_version("1.0.0+meta", ["fix: x"])) == "1.0.1"


def test_next_version_rejects_bad_arguments():
    with pytest.raises(SemverBumpError):
        next_version("1.2", ["fix: x"])
    with pytest.raises(TypeError):
        next_version(None, ["fix: x"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: x")  # type: ignore[arg-type]
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["garbage"])


# --- next_version: prereleases ---------------------------------------------


def test_prerelease_from_release_starts_at_one():
    assert str(next_version("1.2.3", ["feat: x"], prerelease="rc")) == "1.3.0-rc.1"
    assert str(next_version("1.2.3", ["fix: x"], prerelease="beta")) == "1.2.4-beta.1"


def test_prerelease_increments_same_target():
    current = Version(1, 3, 0, ("rc", "1"))
    assert str(next_version(current, ["feat: x"], prerelease="rc")) == "1.3.0-rc.2"
    assert str(next_version("1.3.0-rc.9", ["fix: x"], prerelease="rc")) == "1.3.0-rc.10"


def test_prerelease_resets_on_different_tag_or_target():
    assert str(next_version("1.3.0-rc.4", ["fix: x"], prerelease="beta")) == "1.3.0-beta.1"
    assert str(next_version("1.3.0-rc.4", ["feat: x"], prerelease="rc")) == "1.3.0-rc.5"
    assert str(next_version("1.2.3-rc.4", ["feat: x"], prerelease="rc")) == "1.3.0-rc.1"


def test_prerelease_finalizes_when_core_already_covers_bump():
    assert next_version("1.2.3-rc.1", ["fix: x"]) == Version(1, 2, 3)
    assert next_version("1.2.0-rc.1", ["feat: x"]) == Version(1, 2, 0)
    assert next_version("1.0.0-rc.1", ["feat!: x"]) == Version(1, 0, 0)
    assert next_version("1.2.3-rc.1", ["feat: x"]) == Version(1, 3, 0)
    assert next_version("1.2.3-rc.1", ["feat!: x"]) == Version(2, 0, 0)


def test_prerelease_finalize_then_rc_tag_restarts_counter():
    assert str(next_version("1.2.3-rc.1", ["fix: x"], prerelease="rc")) == "1.2.3-rc.2"
    assert str(next_version("1.2.3-rc.1", ["fix: x"], prerelease="beta")) == "1.2.3-beta.1"


def test_prerelease_with_no_releasable_commits_is_none():
    assert next_version("1.2.3-rc.1", ["docs: x"], prerelease="rc") is None


@pytest.mark.parametrize("tag", ["", "rc.1", "1", "bad tag", "rc!", "rc+1"])
def test_prerelease_tag_validation(tag):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: x"], prerelease=tag)


def test_prerelease_tag_type_checked():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=1)  # type: ignore[arg-type]


def test_prerelease_none_is_default_release():
    assert next_version("1.0.0", ["fix: x"], prerelease=None) == Version(1, 0, 1)
