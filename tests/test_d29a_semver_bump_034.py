import pytest

from repo_ready.d29a_semver_bump_034 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    ParsedCommit,
    Version,
    next_version,
    parse_commit_title,
    parse_version,
    release_level,
)


# --- parse_version -------------------------------------------------------

def test_parse_plain_version():
    assert parse_version("1.2.3") == Version(1, 2, 3, ())


def test_parse_zero_version():
    assert parse_version("0.0.0") == Version(0, 0, 0)


def test_parse_prerelease_identifiers():
    assert parse_version("1.0.0-rc.1").prerelease == ("rc", "1")
    assert parse_version("1.0.0-0A.is.legal").prerelease == ("0A", "is", "legal")


def test_version_str_roundtrip():
    assert str(parse_version("2.10.0-beta.11")) == "2.10.0-beta.11"


@pytest.mark.parametrize("text", ["", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3",
                                  "1.2.3-", "1.2.3-01", "1.2.3-rc..1", "1.2.3+build",
                                  " 1.2.3", "1.2.3 ", "1.2.-3", "a.b.c"])
def test_parse_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 1, b"1.2.3", ["1", "2", "3"]])
def test_parse_rejects_non_str(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_parse_large_numbers_are_exact():
    big = 10 ** 30
    assert parse_version(f"{big}.0.0").major == big


# --- Version validation and ordering ------------------------------------

def test_version_rejects_bool_and_negative_fields():
    with pytest.raises(TypeError):
        Version(True, 0, 0)
    with pytest.raises(TypeError):
        Version(1, 2.0, 0)
    with pytest.raises(ValueError):
        Version(-1, 0, 0)


def test_version_rejects_bad_prerelease():
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc"])
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("rc.1",))
    with pytest.raises(TypeError):
        Version(1, 0, 0, ("rc", 1))


def test_precedence_order_matches_semver_spec():
    spec_order = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        "2.0.0", "2.1.0", "2.1.1",
    ]
    versions = [parse_version(text) for text in spec_order]
    assert sorted(reversed(versions)) == versions


def test_numeric_identifier_compares_as_integer():
    assert parse_version("1.0.0-2") < parse_version("1.0.0-10")
    assert parse_version("1.0.0-9") < parse_version("1.0.0-alpha")


def test_release_sorts_above_prerelease():
    assert parse_version("1.0.0-rc.1") < parse_version("1.0.0")


def test_version_comparison_with_other_type_is_unordered():
    with pytest.raises(TypeError):
        parse_version("1.0.0") < "1.0.1"  # noqa: B015


# --- parse_commit_title --------------------------------------------------

def test_feat_is_minor():
    parsed = parse_commit_title("feat: add export")
    assert parsed == ParsedCommit("feat", None, "add export", False, MINOR)


def test_fix_and_perf_are_patch():
    assert parse_commit_title("fix(api): handle nulls").level == PATCH
    assert parse_commit_title("perf: cache lookups").level == PATCH


def test_other_types_have_no_release():
    for title in ["docs: update readme", "chore: bump tooling", "ci: pin action", "wip: draft"]:
        assert parse_commit_title(title).level is None


def test_bang_marks_breaking_change():
    parsed = parse_commit_title("feat(core)!: drop python 3.9")
    assert parsed.breaking is True
    assert parsed.level == MAJOR
    assert parsed.scope == "core"


def test_breaking_footer_in_body_marks_breaking_change():
    parsed = parse_commit_title("fix: rename flag", "details\n\nBREAKING CHANGE: flag renamed")
    assert parsed.breaking is True
    assert parsed.level == MAJOR


def test_breaking_hyphen_footer_in_body():
    assert parse_commit_title("docs: x", "BREAKING-CHANGE: y").level == MAJOR


def test_breaking_text_not_at_line_start_is_ignored():
    assert parse_commit_title("chore: x", "note: BREAKING CHANGE: no").level is None


def test_type_is_case_insensitive_for_level():
    assert parse_commit_title("FEAT: loud").level == MINOR


@pytest.mark.parametrize("title", [
    "", "feat", "feat:", "feat: ", "feat:x", "feat:  two spaces", "feat: trailing ",
    "feat(): empty scope", "feat(a(b)): nested", "1feat: digit start", ": nothing",
    "feat: line one\nline two", " feat: leading space", "feat!: ", "fea t: spaced",
])
def test_malformed_titles_raise(title):
    with pytest.raises(ValueError):
        parse_commit_title(title)


def test_title_must_be_str():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit_title(b"feat: x")  # type: ignore[arg-type]


def test_body_must_be_str():
    with pytest.raises(TypeError):
        parse_commit_title("feat: x", None)  # type: ignore[arg-type]


def test_commit_validates_fields():
    with pytest.raises(TypeError):
        Commit(title=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Commit(title="feat: x", body=["x"])  # type: ignore[arg-type]
    assert Commit("fix: x").body == ""


# --- release_level -------------------------------------------------------

def test_release_level_empty_is_none():
    assert release_level([]) is None
    assert release_level(()) is None


def test_release_level_takes_highest():
    assert release_level(["fix: a", "feat: b", "docs: c"]) == MINOR
    assert release_level(["fix: a", "chore: b"]) == PATCH
    assert release_level(["feat: a", "fix!: b"]) == MAJOR


def test_release_level_is_order_independent():
    commits = ["fix: a", "feat: b", "docs: c"]
    assert release_level(commits) == release_level(list(reversed(commits)))


def test_release_level_accepts_commit_objects():
    assert release_level([Commit("fix: a"), Commit("feat: b", "BREAKING CHANGE: c")]) == MAJOR


def test_release_level_rejects_non_list():
    with pytest.raises(TypeError):
        release_level("feat: a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        release_level(None)  # type: ignore[arg-type]


def test_release_level_rejects_bad_items():
    with pytest.raises(TypeError):
        release_level([1])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        release_level([["feat: a"]])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        release_level(["not conventional"])


# --- next_version: stable --------------------------------------------------

def test_patch_bump():
    assert next_version("1.2.3", ["fix: a"]) == Version(1, 2, 4)


def test_minor_bump_resets_patch():
    assert next_version("1.2.3", ["feat: a", "fix: b"]) == Version(1, 3, 0)


def test_major_bump_resets_minor_and_patch():
    assert next_version("1.2.3", ["feat: a", "feat!: b"]) == Version(2, 0, 0)


def test_no_releasable_commits_returns_none():
    assert next_version("1.2.3", ["docs: a", "chore: b"]) is None


def test_empty_commits_returns_none():
    assert next_version("1.2.3", []) is None


def test_zero_major_breaking_goes_to_one():
    assert next_version("0.4.2", ["fix!: a"]) == Version(1, 0, 0)


def test_accepts_version_object():
    assert next_version(Version(0, 1, 0), ["feat: a"]) == Version(0, 2, 0)


def test_commit_objects_accepted():
    assert next_version("1.0.0", [Commit("fix: a", "BREAKING CHANGE: b")]) == Version(2, 0, 0)


def test_big_numbers_bump_exactly():
    big = 10 ** 25
    assert next_version(f"{big}.0.0", ["feat: a"]) == Version(big, 1, 0)


def test_order_of_commits_does_not_change_result():
    commits = ["docs: a", "fix: b", "feat: c"]
    assert next_version("1.0.0", commits) == next_version("1.0.0", list(reversed(commits)))


# --- next_version: prerelease ------------------------------------------

def test_prerelease_channel_from_stable():
    assert next_version("1.2.3", ["feat: a"], prerelease="rc") == parse_version("1.3.0-rc.1")


def test_prerelease_channel_from_stable_patch():
    assert next_version("1.2.3", ["fix: a"], prerelease="beta") == parse_version("1.2.4-beta.1")


def test_prerelease_same_channel_increments():
    assert next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc") == parse_version("1.3.0-rc.2")


def test_prerelease_new_channel_keeps_core():
    assert next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc") == parse_version("1.3.0-rc.1")


def test_prerelease_channel_without_number_starts_at_one():
    assert next_version("1.3.0-rc", ["fix: a"], prerelease="rc") == parse_version("1.3.0-rc.1")


def test_promote_prerelease_to_stable_keeps_core():
    assert next_version("1.3.0-rc.2", ["fix: a"]) == Version(1, 3, 0)


def test_promote_prerelease_with_no_releasable_commits_is_none():
    assert next_version("1.3.0-rc.2", ["docs: a"]) is None


def test_channel_with_no_releasable_commits_is_none():
    assert next_version("1.2.3", ["docs: a"], prerelease="rc") is None


# --- next_version: invalid inputs ---------------------------------------

@pytest.mark.parametrize("current", [None, 1, ["1", "2", "3"], (1, 2, 3)])
def test_current_wrong_type(current):
    with pytest.raises(TypeError):
        next_version(current, ["fix: a"])  # type: ignore[arg-type]


def test_current_malformed_string():
    with pytest.raises(ValueError):
        next_version("v1.2.3", ["fix: a"])


@pytest.mark.parametrize("commits", [None, "fix: a", {"fix: a"}, 5])
def test_commits_must_be_list_or_tuple(commits):
    with pytest.raises(TypeError):
        next_version("1.0.0", commits)  # type: ignore[arg-type]


def test_commit_items_must_be_str_or_commit():
    with pytest.raises(TypeError):
        next_version("1.0.0", [["fix: a"]])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        next_version("1.0.0", [None])  # type: ignore[list-item]


def test_malformed_commit_in_list_raises():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a", "Merge branch 'x'"])


@pytest.mark.parametrize("channel", ["", "rc.1", "1", "01", "r c", "rc+x"])
def test_prerelease_channel_validation(channel):
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease=channel)


def test_prerelease_channel_wrong_type():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]
