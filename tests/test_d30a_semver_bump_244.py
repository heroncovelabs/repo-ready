import pytest

from repo_ready.d30a_semver_bump_244 import (
    MAX_VERSION_LENGTH,
    Bump,
    CommitTitle,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["docs: a"], "1.2.4"),
        ("1.2.3", ["fix: a", "feat(api): b"], "1.3.0"),
        ("1.2.3", ["feat: a", "fix(api)!: b"], "2.0.0"),
        ("0.4.1", ["feat!: a"], "1.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("1.2.3+build.01", ["fix: a"], "1.2.4"),
        ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),
        ("1.3.0-rc.1", ["feat: a"], "1.3.0"),
        ("1.2.4-rc.1", ["fix: a"], "1.2.4"),
        ("1.2.4-rc.1", ["feat: a"], "1.3.0"),
        ("1.3.0-rc.1", ["feat!: a"], "2.0.0"),
    ],
)
def test_stable_bumps(current, titles, expected):
    assert next_version(current, titles) == expected
    assert next_version(current, titles[::-1]) == expected


@pytest.mark.parametrize(
    ("current", "channel", "expected"),
    [
        ("1.2.3", "rc", "1.2.4-rc.1"),
        ("1.2.4-rc.1", "rc", "1.2.4-rc.2"),
        ("1.2.4-rc.9", "rc", "1.2.4-rc.10"),
        ("1.2.4-rc", "rc", "1.2.4-rc.1"),
        ("1.2.4-alpha.3", "beta", "1.2.4-beta.1"),
    ],
)
def test_prerelease_bumps(current, channel, expected):
    assert next_version(current, ["fix: a"], prerelease=channel) == expected


def test_prerelease_restarts_when_core_moves():
    assert next_version("1.2.4-rc.3", ["feat: a"], prerelease="rc") == "1.3.0-rc.1"


def test_prerelease_cannot_go_backwards():
    with pytest.raises(SemverBumpError):
        next_version("1.2.4-rc.1", ["fix: a"], prerelease="alpha")


@pytest.mark.parametrize("current", ["1.2.3", "1.2.3-rc.1+sha.5"])
def test_no_titles_keeps_current(current):
    assert next_version(current, []) == current
    assert next_version(current, (), prerelease="rc") == current
    assert determine_bump([]) is Bump.NONE


def test_parse_commit_title():
    assert parse_commit_title("Feat(core api)!: add x") == CommitTitle("feat", "add x", "core api", True)


@pytest.mark.parametrize(
    "title",
    [
        "", " ", "update readme", "feat:x", "feat:  x", "feat: ", " feat: x", "feat: x ", "feat(): x",
        "feat( ): x", "feat!(api): x", "feat: x\n\nBREAKING CHANGE: y", "feat: x\n",
        "BREAKING CHANGE: x", "BREAKING-CHANGE: x", None, 1,
    ],
)
def test_malformed_titles(title):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["feat!: valid", title])


@pytest.mark.parametrize("titles", [None, "fix: a", b"fix: a", {"fix: a"}, 3])
def test_titles_must_be_a_sequence(titles):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", titles)


@pytest.mark.parametrize(
    "version",
    ["", "1", "1.2", "v1.2.3", "01.2.3", "1.2.3-01", "1.2.3-", "1.2.3+", "1.2.3-a..b", " 1.2.3",
     "1.2.3\n", "-1.2.3", "\u0661.2.3", None],
)
def test_malformed_versions(version):
    with pytest.raises(SemverBumpError):
        next_version(version, [])


@pytest.mark.parametrize("channel", ["", "rc.", "01", "rc_1", "rc+1", 1])
def test_malformed_channel(channel):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", [], prerelease=channel)


def test_length_boundary():
    longest = "1.0.0-" + "a" * (MAX_VERSION_LENGTH - 6)
    assert str(parse_version(longest)) == longest
    with pytest.raises(SemverBumpError):
        parse_version(longest + "a")
    with pytest.raises(SemverBumpError):
        next_version("1.0." + "9" * (MAX_VERSION_LENGTH - 4), ["fix: a"])


@pytest.mark.parametrize(
    "args",
    [(-1, 0, 0), (True, 0, 0), (1, 0, 0, ("01",)), (1, 0, 0, ["rc"]), (1, 0, 0, (), ("",)), (10**5000, 0, 0)],
)
def test_version_validates_fields(args):
    with pytest.raises(SemverBumpError):
        Version(*args)


def test_precedence_matches_specification():
    ordered = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
        "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
    ]
    assert sorted(ordered[::-1], key=lambda text: parse_version(text).precedence_key()) == ordered
