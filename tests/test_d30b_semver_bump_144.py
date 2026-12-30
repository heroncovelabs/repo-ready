import dataclasses

import pytest

from repo_ready.d30b_semver_bump_144 import (
    BumpLevel,
    CommitRecord,
    ConventionalCommit,
    SemVer,
    SemverError,
    classify_commits,
    commit_bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


# --- parse_version ----------------------------------------------------------

def test_parse_plain_version():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_zero_version():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_alnum_prerelease_with_leading_zero_digits_ok():
    assert parse_version("1.0.0-0A.is.legal").prerelease == ("0A", "is", "legal")


def test_parse_prerelease_and_build():
    v = parse_version("1.0.0-rc.1+build.5")
    assert v.prerelease == ("rc", "1")
    assert v.build == ("build", "5")


def test_version_str_roundtrip():
    assert str(parse_version("2.0.1-alpha.beta+exp.sha")) == "2.0.1-alpha.beta+exp.sha"


def test_large_components_are_exact():
    big = 10**30
    assert parse_version(f"{big}.0.0").major == big


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3", " 1.2.3",
     "1.2.3 ", "1.2.3\n", "1.2.3-", "1.2.3-01", "1.2.3-rc.01", "1.2.3+", "1.2.-3", "a.b.c",
     "1.2.3-rc..1", "-1.2.3"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.0, b"1.2.3", ["1.2.3"], SemVer(1, 2, 3)])
def test_parse_version_rejects_non_str(value):
    with pytest.raises(TypeError):
        parse_version(value)


# --- parse_commit_title -----------------------------------------------------

def test_parse_simple_feat_title():
    c = parse_commit_title("feat: add exporter")
    assert c == ConventionalCommit(type="feat", scope=None, breaking=False, description="add exporter")


def test_parse_scope_and_bang():
    c = parse_commit_title("fix(api)!: drop v1 endpoint")
    assert c.type == "fix"
    assert c.scope == "api"
    assert c.breaking is True
    assert c.description == "drop v1 endpoint"


def test_parse_empty_scope_allowed():
    assert parse_commit_title("chore(): tidy").scope == ""


def test_parse_type_is_lowercased():
    assert parse_commit_title("FEAT: loud").type == "feat"


def test_non_conventional_title_returns_none():
    assert parse_commit_title("Update readme") is None
    assert parse_commit_title("feat add thing") is None
    assert parse_commit_title("feat:") is None


def test_title_surrounding_whitespace_is_ignored():
    assert parse_commit_title("  fix: spaced  ").description == "spaced"


@pytest.mark.parametrize("title", ["", "   ", "feat: a\nbody", "feat: a\r\n"])
def test_title_empty_or_multiline_is_malformed(title):
    with pytest.raises(SemverError):
        parse_commit_title(title)


@pytest.mark.parametrize("title", [None, 5, ["feat: x"], b"feat: x"])
def test_title_wrong_type_raises_type_error(title):
    with pytest.raises(TypeError):
        parse_commit_title(title)


# --- commit_bump_level ------------------------------------------------------

@pytest.mark.parametrize(
    "title, level",
    [
        ("feat: x", BumpLevel.MINOR),
        ("fix: x", BumpLevel.PATCH),
        ("perf: x", BumpLevel.PATCH),
        ("docs: x", BumpLevel.NONE),
        ("chore(deps): x", BumpLevel.NONE),
        ("feat!: x", BumpLevel.MAJOR),
        ("docs!: x", BumpLevel.MAJOR),
        ("random message", BumpLevel.NONE),
    ],
)
def test_bump_level_from_title(title, level):
    assert commit_bump_level(title) == level


def test_breaking_footer_in_body_gives_major():
    rec = CommitRecord(title="refactor: move module", body="Details.\n\nBREAKING CHANGE: gone")
    assert commit_bump_level(rec) is BumpLevel.MAJOR


def test_breaking_hyphen_footer_gives_major():
    rec = CommitRecord(title="fix: x", body="BREAKING-CHANGE: api changed")
    assert commit_bump_level(rec) is BumpLevel.MAJOR


def test_breaking_footer_must_start_line():
    rec = CommitRecord(title="fix: x", body="not BREAKING CHANGE: nope")
    assert commit_bump_level(rec) is BumpLevel.PATCH


def test_breaking_footer_on_non_conventional_title_is_not_releasable():
    rec = CommitRecord(title="misc", body="BREAKING CHANGE: x")
    assert commit_bump_level(rec) is BumpLevel.NONE


def test_commit_record_default_body_is_empty():
    assert CommitRecord(title="feat: x").body == ""


@pytest.mark.parametrize("value", [None, 3, ["feat: x"]])
def test_commit_bump_level_wrong_type(value):
    with pytest.raises(TypeError):
        commit_bump_level(value)


def test_commit_record_with_non_str_title_raises_type_error():
    with pytest.raises(TypeError):
        commit_bump_level(CommitRecord(title=1))


def test_commit_record_with_non_str_body_raises_type_error():
    with pytest.raises(TypeError):
        commit_bump_level(CommitRecord(title="fix: x", body=None))


def test_commit_record_with_empty_title_is_malformed():
    with pytest.raises(SemverError):
        commit_bump_level(CommitRecord(title=""))


# --- classify_commits -------------------------------------------------------

def test_classify_preserves_input_order():
    result = classify_commits(["fix: a", "feat: b", "docs: c"])
    assert [c.title for c in result] == ["fix: a", "feat: b", "docs: c"]
    assert [c.level for c in result] == [BumpLevel.PATCH, BumpLevel.MINOR, BumpLevel.NONE]


def test_classify_empty_list():
    assert classify_commits([]) == ()


def test_classify_returns_tuple():
    assert isinstance(classify_commits(["fix: a"]), tuple)


def test_classify_accepts_tuple_input():
    assert len(classify_commits(("fix: a", CommitRecord("feat: b")))) == 2


def test_classify_conventional_field():
    result = classify_commits(["nonsense"])
    assert result[0].conventional is None
    assert classify_commits(["fix: a"])[0].conventional.type == "fix"


@pytest.mark.parametrize("value", ["feat: x", None, {"feat: x"}, iter(["feat: x"])])
def test_classify_rejects_non_sequence(value):
    with pytest.raises(TypeError):
        classify_commits(value)


def test_classify_rejects_bad_record_in_list():
    with pytest.raises(TypeError):
        classify_commits(["fix: a", ["feat: b"]])


def test_classify_rejects_bad_title_in_list():
    with pytest.raises(SemverError):
        classify_commits(["fix: a", ""])


def test_classify_rejects_none_in_list():
    with pytest.raises(TypeError):
        classify_commits([None])


# --- next_version: bump levels -----------------------------------------------

def test_patch_bump():
    assert next_version("1.2.3", ["fix: x"]) == "1.2.4"


def test_minor_bump_resets_patch():
    assert next_version("1.2.3", ["feat: x", "fix: y"]) == "1.3.0"


def test_major_bump_resets_minor_and_patch():
    assert next_version("1.2.3", ["feat: x", "fix!: y"]) == "2.0.0"


def test_breaking_footer_bumps_major():
    rec = CommitRecord("fix: x", "BREAKING CHANGE: y")
    assert next_version("1.2.3", [rec]) == "2.0.0"


def test_zero_major_breaking_bumps_to_one():
    assert next_version("0.9.4", ["feat!: x"]) == "1.0.0"


def test_no_releasable_commits_returns_current():
    assert next_version("1.2.3", ["docs: x", "chore: y"]) == "1.2.3"


def test_empty_commit_list_returns_current():
    assert next_version("1.2.3", []) == "1.2.3"


def test_next_version_accepts_semver_object():
    assert next_version(SemVer(0, 1, 0), ["feat: x"]) == "0.2.0"


def test_next_version_drops_build_metadata_when_bumping():
    assert next_version("1.2.3+meta", ["fix: x"]) == "1.2.4"


def test_next_version_no_change_keeps_prerelease_text():
    assert next_version("1.0.0-rc.1", []) == "1.0.0-rc.1"


def test_order_of_commits_does_not_change_result():
    a = next_version("1.0.0", ["fix: a", "feat: b", "fix!: c"])
    b = next_version("1.0.0", ["fix!: c", "fix: a", "feat: b"])
    assert a == b == "2.0.0"


def test_large_version_boundary():
    big = 10**20
    assert next_version(f"{big}.9.9", ["fix: x"]) == f"{big}.9.10"


# --- next_version: prerelease handling ---------------------------------------

def test_prerelease_starts_at_one():
    assert next_version("1.0.0", ["feat: x"], prerelease="rc") == "1.1.0-rc.1"


def test_prerelease_on_already_prerelease_version_bumps_core_again():
    assert next_version("1.1.0-rc.1", ["fix: x"], prerelease="rc") == "1.1.1-rc.1"


def test_prerelease_different_id_on_prerelease_version():
    assert next_version("1.1.0-beta.4", ["feat: x"], prerelease="rc") == "1.2.0-rc.1"


def test_prerelease_of_different_core_restarts_at_one():
    assert next_version("1.0.0-rc.5", ["feat: x"], prerelease="rc") == "1.1.0-rc.1"


def test_prerelease_with_no_releasable_commits_returns_current():
    assert next_version("1.0.0", ["docs: x"], prerelease="rc") == "1.0.0"


def test_prerelease_with_no_releasable_commits_keeps_existing_prerelease():
    assert next_version("1.1.0-rc.3", [], prerelease="rc") == "1.1.0-rc.3"


def test_prerelease_id_with_hyphen_allowed():
    assert next_version("1.0.0", ["fix: x"], prerelease="pre-view") == "1.0.1-pre-view.1"


@pytest.mark.parametrize("pre", ["", "rc.1", "rc!", "01", "123", " rc", "rc\n", "é"])
def test_invalid_prerelease_id_rejected(pre):
    with pytest.raises(SemverError):
        next_version("1.0.0", ["fix: x"], prerelease=pre)


@pytest.mark.parametrize("pre", [1, b"rc", ["rc"]])
def test_prerelease_wrong_type_rejected(pre):
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=pre)


# --- next_version: invalid input ---------------------------------------------

@pytest.mark.parametrize("current", ["1.2", "v1.2.3", "01.0.0", "", "1.2.3 "])
def test_next_version_malformed_current(current):
    with pytest.raises(SemverError):
        next_version(current, ["fix: x"])


@pytest.mark.parametrize("current", [None, 1, 1.2, ["1.2.3"]])
def test_next_version_wrong_type_current(current):
    with pytest.raises(TypeError):
        next_version(current, ["fix: x"])


def test_next_version_malformed_commit_title():
    with pytest.raises(SemverError):
        next_version("1.0.0", ["fix: ok", "fix: bad\nline"])


def test_next_version_rejects_string_as_commit_list():
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: x")


def test_next_version_rejects_non_str_commit():
    with pytest.raises(TypeError):
        next_version("1.0.0", [42])


def test_next_version_rejects_none_commits():
    with pytest.raises(TypeError):
        next_version("1.0.0", None)


def test_next_version_validates_prerelease_even_without_commits():
    with pytest.raises(SemverError):
        next_version("1.0.0", [], prerelease="bad id")


# --- dataclasses are immutable -----------------------------------------------

def test_dataclasses_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        SemVer(1, 0, 0).major = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        CommitRecord("fix: x").title = "y"
