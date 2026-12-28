import pytest

from repo_ready.d28f_semver_bump_224 import (
    BUMP_MAJOR,
    BUMP_MINOR,
    BUMP_NONE,
    BUMP_PATCH,
    CommitInfo,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


def test_parse_plain_version():
    assert parse_version("1.2.3") == Version(1, 2, 3, "")
    assert str(parse_version("0.0.0")) == "0.0.0"


def test_parse_prerelease_version():
    v = parse_version("1.0.0-rc.1")
    assert v == Version(1, 0, 0, "rc.1")
    assert str(v) == "1.0.0-rc.1"


@pytest.mark.parametrize(
    "bad",
    ["1.2", "v1.2.3", "01.2.3", "1.2.3\n", "1.2.3 ", " 1.2.3", "1.2.3-", "1.2.3-01", "1.2.3-rc..1", "1.2.3+build", "", "a.b.c"],
)
def test_parse_version_rejects_malformed(bad):
    with pytest.raises(SemverBumpError):
        parse_version(bad)


def test_parse_version_rejects_non_string():
    with pytest.raises(SemverBumpError):
        parse_version(123)


def test_version_post_init_validates():
    with pytest.raises(SemverBumpError):
        Version(-1, 0, 0)
    with pytest.raises(SemverBumpError):
        Version(True, 0, 0)
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, "rc\n")
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, "01")
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, "rc..1")
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, "-")


def test_prerelease_identifier_leading_zero_rejected_but_alpha_zero_allowed():
    with pytest.raises(SemverBumpError):
        parse_version("1.0.0-alpha.01")
    assert parse_version("1.0.0-alpha.0").prerelease == "alpha.0"


def test_parse_commit_title_basic():
    c = parse_commit_title("feat(api): add export")
    assert c == CommitInfo("feat", "api", "add export", False)


def test_parse_commit_title_without_scope_and_bang():
    c = parse_commit_title("fix!: drop old flag")
    assert c == CommitInfo("fix", None, "drop old flag", True)


def test_parse_commit_title_breaking_footer():
    c = parse_commit_title("chore: tidy", body="intro\nBREAKING CHANGE: removed x")
    assert c.breaking is True
    c2 = parse_commit_title("chore: tidy", body="BREAKING-CHANGE: y")
    assert c2.breaking is True


def test_parse_commit_title_rejects_malformed():
    bad = ["", "feat add", "Feat: x", "feat:x", "feat: ", "feat: x\n", "feat(): x", "feat: x "]
    for title in bad:
        with pytest.raises(SemverBumpError):
            parse_commit_title(title)


def test_parse_commit_title_rejects_non_string_inputs():
    with pytest.raises(SemverBumpError):
        parse_commit_title(None)
    with pytest.raises(SemverBumpError):
        parse_commit_title("fix: x", body=None)


def test_bump_level_rules():
    assert bump_level(CommitInfo("feat", None, "a")) == BUMP_MINOR
    assert bump_level(CommitInfo("fix", None, "a")) == BUMP_PATCH
    assert bump_level(CommitInfo("perf", None, "a")) == BUMP_PATCH
    assert bump_level(CommitInfo("docs", None, "a")) == BUMP_NONE
    assert bump_level(CommitInfo("feat", None, "a", True)) == BUMP_MAJOR


def test_bump_level_rejects_non_commit():
    with pytest.raises(SemverBumpError):
        bump_level("feat: x")


def test_next_version_patch_minor_major():
    assert next_version("1.2.3", ["fix: a"]) == Version(1, 2, 4)
    assert next_version("1.2.3", ["fix: a", "feat: b"]) == Version(1, 3, 0)
    assert next_version("1.2.3", ["feat: b", "feat!: c"]) == Version(2, 0, 0)


def test_next_version_no_bump_returns_same_core():
    assert next_version("1.2.3", ["docs: readme", "chore: x"]) == Version(1, 2, 3)


def test_next_version_empty_commits():
    assert next_version("0.4.1", []) == Version(0, 4, 1)


def test_next_version_accepts_commit_info_objects():
    commits = [CommitInfo("fix", None, "a"), CommitInfo("feat", "x", "b", False)]
    assert next_version(Version(0, 1, 0), commits) == Version(0, 2, 0)


def test_next_version_zero_major_breaking_goes_to_one():
    assert next_version("0.9.9", ["feat!: remove"]) == Version(1, 0, 0)


def test_next_version_prerelease_label_on_new_version():
    v = next_version("1.2.3", ["feat: x"], prerelease="rc.1")
    assert v == Version(1, 3, 0, "rc.1")
    assert str(v) == "1.3.0-rc.1"


def test_next_version_finalises_prerelease():
    assert next_version("1.3.0-rc.1", []) == Version(1, 3, 0)
    assert next_version("1.3.0-rc.1", ["fix: a"]) == Version(1, 3, 0)
    assert next_version("1.3.0-rc.1", ["feat: a"]) == Version(1, 3, 0)
    assert next_version("1.2.5-rc.1", ["feat: a"]) == Version(1, 3, 0)
    assert next_version("1.2.5-rc.1", ["feat!: a"]) == Version(2, 0, 0)
    assert next_version("1.0.0-rc.1", ["feat!: a"]) == Version(1, 0, 0)


def test_next_version_result_round_trips():
    for result in (
        next_version("1.2.3", ["fix: a"], prerelease="beta.2"),
        next_version("0.0.1", ["feat!: a"]),
        next_version("2.0.0-alpha", ["fix: x"]),
    ):
        assert parse_version(str(result)) == result


def test_next_version_rejects_empty_and_wrong_type_prerelease():
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [], prerelease="")
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [], prerelease=0)
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [], prerelease=["rc"])


def test_next_version_result_always_parses_again():
    for result in (
        next_version("1.2.3", ["fix: a"], prerelease="rc.1"),
        next_version("1.2.3-rc.1", ["feat!: x"]),
    ):
        assert parse_version(str(result)) == result


def test_next_version_rejects_malformed_arguments():
    with pytest.raises(SemverBumpError):
        next_version("1.2", [])
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", "fix: a")
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [42])
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", ["not a title"])
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [], prerelease="rc\n")
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", [], prerelease="01")
