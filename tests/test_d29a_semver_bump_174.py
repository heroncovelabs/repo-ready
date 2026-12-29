import pytest

from repo_ready.d29a_semver_bump_174 import (
    BumpLevel,
    Commit,
    CommitParseError,
    SemVer,
    SemverBumpError,
    highest_bump,
    next_version,
    parse_commit,
    parse_version,
)


# --- parse_version -----------------------------------------------------------

def test_parse_version_plain():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_version_zero_and_large_boundaries():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)
    big = str(10**30)
    assert parse_version(f"{big}.0.0").major == 10**30


def test_parse_version_prerelease_and_build_metadata_dropped():
    parsed = parse_version("1.0.0-rc.1+build.5")
    assert parsed == SemVer(1, 0, 0, ("rc", "1"))
    assert str(parsed) == "1.0.0-rc.1"


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3", " 1.2.3",
     "1.2.3 ", "1.2.-3", "1.2.3-", "1.2.3-01", "1.2.3-rc..1", "1.2.3+", "1.2.3-a_b"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


def test_parse_version_rejects_non_str():
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]


# --- parse_commit ------------------------------------------------------------

def test_parse_commit_feat_with_scope():
    assert parse_commit("feat(api): add endpoint") == Commit("feat", "api", False, "add endpoint")


def test_parse_commit_without_scope_and_uppercase_type():
    commit = parse_commit("FIX: correct typo")
    assert commit == Commit("fix", None, False, "correct typo")
    assert commit.level is BumpLevel.PATCH


def test_parse_commit_breaking_marker():
    commit = parse_commit("feat(api)!: drop v1")
    assert commit.breaking is True
    assert commit.level is BumpLevel.MAJOR


def test_parse_commit_breaking_on_any_type_is_major():
    assert parse_commit("chore!: drop py3.8").level is BumpLevel.MAJOR


@pytest.mark.parametrize(
    "title, level",
    [
        ("feat: x", BumpLevel.MINOR),
        ("fix: x", BumpLevel.PATCH),
        ("perf: x", BumpLevel.PATCH),
        ("docs: x", BumpLevel.NONE),
        ("chore: x", BumpLevel.NONE),
        ("refactor: x", BumpLevel.NONE),
        ("whatever: x", BumpLevel.NONE),
    ],
)
def test_commit_levels(title, level):
    assert parse_commit(title).level is level


@pytest.mark.parametrize(
    "title",
    [
        "",
        "feat",
        "feat:",
        "feat: ",
        "feat:x",
        "feat(): x",
        "feat(api:x",
        "feat(api)x: y",
        ": no type",
        "1feat: x",
        "feat: line\nbreak",
        "feat: x\n",
        " feat: x",
        "feat!! : x",
    ],
)
def test_parse_commit_rejects_malformed(title):
    with pytest.raises(CommitParseError):
        parse_commit(title)


def test_parse_commit_error_is_semver_bump_error():
    with pytest.raises(SemverBumpError):
        parse_commit("nope")


def test_parse_commit_rejects_non_str():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


# --- highest_bump ------------------------------------------------------------

def test_highest_bump_empty_is_none():
    assert highest_bump([]) is BumpLevel.NONE


def test_highest_bump_is_order_independent():
    titles = ["fix: a", "feat: b", "docs: c"]
    assert highest_bump(titles) is BumpLevel.MINOR
    assert highest_bump(reversed(titles)) is BumpLevel.MINOR


def test_highest_bump_breaking_dominates():
    assert highest_bump(["feat: a", "fix!: b", "fix: c"]) is BumpLevel.MAJOR


def test_highest_bump_accepts_generator():
    assert highest_bump(t for t in ["fix: a"]) is BumpLevel.PATCH


def test_highest_bump_rejects_bare_string():
    with pytest.raises(TypeError):
        highest_bump("feat: a")


def test_highest_bump_raises_on_any_malformed_title():
    with pytest.raises(CommitParseError):
        highest_bump(["feat: a", "bad title"])


# --- next_version ------------------------------------------------------------

@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["perf: a", "fix: b"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat(x)!: a"], "2.0.0"),
        ("1.2.3", ["fix!: a"], "2.0.0"),
        ("0.1.0", ["feat!: a"], "1.0.0"),
        ("0.1.0", ["feat: a"], "0.2.0"),
        ("0.0.1", ["fix: a"], "0.0.2"),
        ("1.2.3", ["docs: a", "chore: b"], "1.2.3"),
        ("1.2.3", [], "1.2.3"),
        ("1.2.3+meta", [], "1.2.3"),
        ("1.2.3-rc.1", [], "1.2.3-rc.1"),
        ("1.2.3", [], "1.2.3"),
    ],
)
def test_next_version_stable(current, titles, expected):
    assert next_version(current, titles) == expected


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.0.0-rc.1", ["fix: a"], "1.0.0"),
        ("1.0.0-rc.1", ["feat: a"], "1.0.0"),
        ("1.0.0-rc.1", ["feat!: a"], "1.0.0"),
        ("1.0.1-rc.1", ["fix: a"], "1.0.1"),
        ("1.0.1-rc.1", ["feat: a"], "1.1.0"),
        ("1.0.1-rc.1", ["feat!: a"], "2.0.0"),
        ("1.2.0-rc.2", ["feat: a"], "1.2.0"),
        ("2.0.0-beta", ["fix!: a"], "2.0.0"),
        ("2.1.0-beta", ["fix!: a"], "3.0.0"),
    ],
)
def test_next_version_finalises_prerelease(current, titles, expected):
    assert next_version(current, titles) == expected


def test_next_version_prerelease_starts_line():
    assert next_version("1.2.3", ["fix: a"], prerelease="rc") == "1.2.4-rc.1"
    assert next_version("1.2.3", ["feat: a"], prerelease="beta") == "1.3.0-beta.1"


def test_next_version_prerelease_increments_counter_for_same_target():
    assert next_version("1.2.4-rc.1", ["fix: a"], prerelease="rc") == "1.2.4-rc.2"
    assert next_version("1.2.4-rc.9", ["fix: a"], prerelease="rc") == "1.2.4-rc.10"


def test_next_version_prerelease_resets_for_different_target_or_identifier():
    assert next_version("1.2.4-rc.3", ["feat: a"], prerelease="rc") == "1.3.0-rc.1"
    assert next_version("1.2.4-beta.3", ["fix: a"], prerelease="rc") == "1.2.4-rc.1"
    assert next_version("1.2.4-rc.3.1", ["fix: a"], prerelease="rc") == "1.2.4-rc.1"
    assert next_version("1.2.4-rc.x", ["fix: a"], prerelease="rc") == "1.2.4-rc.1"


def test_next_version_prerelease_without_releasable_titles_is_unchanged():
    assert next_version("1.2.3", ["docs: a"], prerelease="rc") == "1.2.3"
    assert next_version("1.2.4-rc.1", [], prerelease="rc") == "1.2.4-rc.1"


@pytest.mark.parametrize("identifier", ["rc", "beta-2", "x-y", "a1"])
def test_next_version_accepts_valid_prerelease_identifiers(identifier):
    assert next_version("1.0.0", ["fix: a"], prerelease=identifier) == f"1.0.1-{identifier}.1"


@pytest.mark.parametrize("identifier", ["", "123", "rc.1", "rc!", " rc", "rc "])
def test_next_version_rejects_invalid_prerelease_identifier(identifier):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a"], prerelease=identifier)


def test_next_version_rejects_non_str_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


def test_next_version_rejects_malformed_current():
    with pytest.raises(SemverBumpError):
        next_version("1.2", ["fix: a"])


def test_next_version_rejects_non_str_current():
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]


def test_next_version_rejects_malformed_title():
    with pytest.raises(CommitParseError):
        next_version("1.0.0", ["fix: a", "not conventional"])


def test_next_version_is_order_independent():
    titles = ["docs: a", "fix: b", "feat(x): c"]
    assert next_version("1.0.0", titles) == next_version("1.0.0", list(reversed(titles))) == "1.1.0"


def test_semver_str_round_trip():
    assert str(SemVer(1, 2, 3)) == "1.2.3"
    assert str(SemVer(1, 2, 3, ("alpha", "1"))) == "1.2.3-alpha.1"
