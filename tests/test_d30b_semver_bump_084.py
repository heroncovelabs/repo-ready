import pytest

from repo_ready.d30b_semver_bump_084 import (
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    commit_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current, titles, **kwargs):
    return str(next_version(current, titles, **kwargs).next)


# --- parse_version -----------------------------------------------------------


def test_parse_full_version_round_trips():
    version = parse_version("1.2.3-rc.1.x-y+build.007")
    assert version == Version(1, 2, 3, ("rc", "1", "x-y"), ("build", "007"))
    assert str(version) == "1.2.3-rc.1.x-y+build.007"
    assert version.is_prerelease
    assert version.core == (1, 2, 3)


def test_parse_boundary_numbers():
    assert parse_version("0.0.0") == Version(0, 0, 0)
    big = 10**30
    assert parse_version(f"{big}.0.{big}") == Version(big, 0, big)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-rc..1",
        "1.2.3-.rc",
        "1.2.3-rc.",
        "1.2.3-01",
        "1.2.3+a..b",
        "1.2.3-rc_1",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "-1.2.3",
        "1.2.٣",
        "1.2.3-ré",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", ["1.2.3"]])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_version(value)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"major": -1, "minor": 0, "patch": 0}, SemverBumpError),
        ({"major": True, "minor": 0, "patch": 0}, TypeError),
        ({"major": 1.0, "minor": 0, "patch": 0}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)}, SemverBumpError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)}, SemverBumpError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)}, SemverBumpError),
    ],
)
def test_version_constructor_validates(kwargs, error):
    with pytest.raises(error):
        Version(**kwargs)


def test_precedence_follows_semver_spec():
    expected = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "2.0.0",
    ]
    shuffled = [expected[i] for i in (7, 3, 10, 0, 5, 9, 1, 6, 4, 8, 2)]
    ordered = sorted((parse_version(v) for v in shuffled), key=Version.precedence_key)
    assert [str(v) for v in ordered] == expected


def test_build_metadata_does_not_affect_precedence():
    assert parse_version("1.0.0+a").precedence_key() == parse_version("1.0.0+b").precedence_key()


# --- parse_commit_title -------------------------------------------------------


def test_parse_commit_title_parts():
    assert parse_commit_title("feat(api/v2): add endpoint") == CommitTitle("feat", "api/v2", False, "add endpoint")
    assert parse_commit_title("fix!: drop flag") == CommitTitle("fix", None, True, "drop flag")
    assert parse_commit_title("Refactor(core)!: x") == CommitTitle("refactor", "core", True, "x")


@pytest.mark.parametrize(
    "title",
    [
        "",
        "feat",
        "feat:",
        "feat: ",
        "feat:add",
        "feat:  add",
        "feat: add ",
        "feat: add\n",
        "feat: add\nmore",
        "feat: a\tb",
        " feat: add",
        "feat (api): add",
        "feat(): add",
        "feat(api: add",
        "feat(api)) : add",
        "feat(-api): add",
        "feat!!: add",
        "feat !: add",
        "fe at: add",
        "feat2: add",
        "BREAKING CHANGE: add",
        "add a thing",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(SemverBumpError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit_title(None)


@pytest.mark.parametrize(
    "title, level",
    [
        ("feat: x", "minor"),
        ("FEAT: x", "minor"),
        ("fix: x", "patch"),
        ("perf: x", "patch"),
        ("docs: x", "none"),
        ("chore(deps): x", "none"),
        ("docs!: x", "major"),
        ("feat(api)!: x", "major"),
    ],
)
def test_commit_bump_levels(title, level):
    assert commit_bump(parse_commit_title(title)) == level


# --- next_version: releases ---------------------------------------------------


def test_highest_bump_wins_and_commits_keep_order():
    titles = ["docs: readme", "fix: crash", "feat: export", "chore: tidy"]
    result = next_version("1.2.3", titles)
    assert isinstance(result, BumpResult)
    assert result.current == Version(1, 2, 3)
    assert result.next == Version(1, 3, 0)
    assert result.bump == "minor"
    assert [c.description for c in result.commits] == ["readme", "crash", "export", "tidy"]


@pytest.mark.parametrize(
    "titles, expected",
    [
        (["fix: a"], "1.2.4"),
        (["perf: a", "fix: b"], "1.2.4"),
        (["feat: a", "fix: b"], "1.3.0"),
        (["fix: a", "feat!: b"], "2.0.0"),
        (["refactor!: a"], "2.0.0"),
    ],
)
def test_release_bumps(titles, expected):
    assert bump("1.2.3", titles) == expected


def test_order_of_titles_does_not_change_result():
    titles = ["fix: a", "feat: b", "docs: c"]
    assert bump("0.9.9", titles) == bump("0.9.9", list(reversed(titles))) == "0.10.0"


def test_breaking_change_from_zero_major():
    assert bump("0.4.2", ["feat!: new api"]) == "1.0.0"
    assert bump("0.0.0", ["fix: a"]) == "0.0.1"


@pytest.mark.parametrize("titles", [[], (), ["docs: a", "chore: b", "ci: c"]])
def test_no_releasable_commits_keeps_version(titles):
    result = next_version("1.2.3-rc.1+b5", titles)
    assert result.bump == "none"
    assert result.next == result.current == parse_version("1.2.3-rc.1+b5")


def test_accepts_version_instance_and_drops_build():
    assert bump(Version(1, 0, 0, build=("sha", "abc")), ["fix: a"]) == "1.0.1"


# --- next_version: prereleases ------------------------------------------------


@pytest.mark.parametrize(
    "current, titles, label, expected",
    [
        ("1.2.3", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("1.2.3", ["fix: a"], "beta", "1.2.4-beta.1"),
        ("1.2.3", ["fix!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-rc.1", ["feat!: a"], "rc", "2.0.0-rc.1"),
        ("1.2.4-rc.1", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("2.0.0-rc.3", ["feat!: a"], "rc", "2.0.0-rc.4"),
        ("1.3.0-alpha.4", ["fix: a"], "beta", "1.3.0-beta.1"),
        ("1.3.0-alpha", ["fix: a"], "alpha", "1.3.0-alpha.1"),
        ("1.3.0-rc.1+b7", ["fix: a"], "rc", "1.3.0-rc.2"),
    ],
)
def test_prerelease_bumps(current, titles, label, expected):
    assert bump(current, titles, prerelease=label) == expected


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.3.0-rc.2", ["fix: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat!: a"], "2.0.0"),
        ("1.2.4-beta.1", ["feat: a"], "1.3.0"),
        ("2.0.0-alpha", ["feat!: a"], "2.0.0"),
    ],
)
def test_finalizing_prerelease(current, titles, expected):
    assert bump(current, titles) == expected


@pytest.mark.parametrize(
    "current, label",
    [
        ("1.3.0-beta.2", "alpha"),
        ("1.3.0-rc.1.5", "rc"),
    ],
)
def test_rejects_non_increasing_prerelease(current, label):
    with pytest.raises(SemverBumpError, match="would not be greater"):
        next_version(current, ["fix: a"], prerelease=label)


# --- next_version: invalid input ----------------------------------------------


@pytest.mark.parametrize("label", ["", "1", "007", "rc.1", "rc 1", "rc_1", "rc\n", " rc", "ré"])
def test_rejects_invalid_prerelease_labels(label):
    with pytest.raises(SemverBumpError, match="prerelease label"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


def test_rejects_non_string_prerelease_label():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)


@pytest.mark.parametrize("titles", ["fix: a", b"fix: a", None, 3, {"fix: a"}])
def test_rejects_non_sequence_titles(titles):
    with pytest.raises(TypeError):
        next_version("1.0.0", titles)


def test_malformed_title_reports_index():
    with pytest.raises(SemverBumpError, match="commit #1"):
        next_version("1.0.0", ["fix: a", "oops", "feat: b"])
    with pytest.raises(TypeError, match="commit #0"):
        next_version("1.0.0", [None])


def test_rejects_malformed_current_version():
    with pytest.raises(SemverBumpError):
        next_version("1.0", ["fix: a"])
    with pytest.raises(TypeError):
        next_version(100, ["fix: a"])
