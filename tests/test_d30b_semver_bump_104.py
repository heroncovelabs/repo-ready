import pytest

from repo_ready.d30b_semver_bump_104 import (
    BumpLevel,
    CommitParseError,
    ConventionalCommit,
    InvalidVersionError,
    SemVer,
    SemverBumpError,
    bump_level,
    next_version,
    parse_commit,
    parse_semver,
)


# --- parse_semver -----------------------------------------------------------

def test_parse_plain_version():
    v = parse_semver("1.2.3")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.prerelease == () and v.build == ()
    assert str(v) == "1.2.3"


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("exp", "sha", "5114f85")
    assert str(v) == "1.0.0-alpha.1+exp.sha.5114f85"


def test_parse_zero_boundary_values():
    assert parse_semver("0.0.0").core == (0, 0, 0)


def test_parse_large_components_are_exact():
    big = 10**30
    assert parse_semver(f"{big}.0.1").major == big


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3\n", "01.2.3", "1.02.3",
     "1.2.3-01", "1.2.3-", "1.2.3+", "1.2.3-a..b", "1.2.3-α", "a.b.c", "1.2.-3"],
)
def test_parse_rejects_malformed_versions(text):
    with pytest.raises(InvalidVersionError):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.2.3", ["1.2.3"], ("1", "2", "3")])
def test_parse_rejects_wrong_types(value):
    with pytest.raises(TypeError):
        parse_semver(value)


def test_semver_constructor_validates_fields():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)
    with pytest.raises(InvalidVersionError):
        SemVer(-1, 0, 0)
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["rc"])
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=(["rc"],))
    with pytest.raises(InvalidVersionError):
        SemVer(1, 0, 0, prerelease=("01",))
    with pytest.raises(InvalidVersionError):
        SemVer(1, 0, 0, build=("",))


def test_semver_build_metadata_may_have_leading_zeros():
    assert str(SemVer(1, 0, 0, build=("001",))) == "1.0.0+001"


# --- precedence ordering ----------------------------------------------------

def test_spec_precedence_chain_is_strictly_increasing():
    chain = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        "2.0.0", "2.1.0", "2.1.1",
    ]
    versions = [parse_semver(t) for t in chain]
    for lower, higher in zip(versions, versions[1:]):
        assert lower < higher
        assert higher > lower
        assert lower <= higher and higher >= lower


def test_numeric_prerelease_compares_as_integer():
    assert parse_semver("1.0.0-2") < parse_semver("1.0.0-10")


def test_numeric_identifier_sorts_before_alphanumeric():
    assert parse_semver("1.0.0-9") < parse_semver("1.0.0-a")


def test_build_metadata_ignored_for_precedence():
    assert not parse_semver("1.0.0+a") < parse_semver("1.0.0+b")
    assert not parse_semver("1.0.0+a") > parse_semver("1.0.0+b")
    assert parse_semver("1.0.0+a") == parse_semver("1.0.0+a")


def test_semver_comparison_with_non_version_returns_not_implemented():
    assert SemVer(1, 0, 0).__lt__("1.0.0") is NotImplemented
    assert SemVer(1, 0, 0).__ge__(None) is NotImplemented


# --- parse_commit -----------------------------------------------------------

def test_parse_simple_feat():
    c = parse_commit("feat: add exporter")
    assert c == ConventionalCommit(type="feat", scope=None, description="add exporter", breaking=False)
    assert c.level is BumpLevel.MINOR


def test_parse_scope_and_type_is_lowercased():
    c = parse_commit("FIX(parser): handle empty input")
    assert c.type == "fix" and c.scope == "parser"
    assert c.level is BumpLevel.PATCH


def test_parse_perf_bumps_patch():
    assert parse_commit("perf: faster").level is BumpLevel.PATCH


def test_non_bumping_type_has_no_level():
    assert parse_commit("docs: readme").level is None
    assert parse_commit("chore(ci): pin").level is None


def test_bang_marks_breaking_change():
    c = parse_commit("refactor(api)!: drop v1 routes")
    assert c.breaking is True
    assert c.level is BumpLevel.MAJOR


def test_breaking_footer_in_body():
    body = "Some details.\n\nBREAKING CHANGE: config keys were renamed"
    c = parse_commit("fix: rename keys", body)
    assert c.breaking is True and c.level is BumpLevel.MAJOR


def test_breaking_hyphen_footer_in_body():
    c = parse_commit("docs: x", "BREAKING-CHANGE: removed flag")
    assert c.breaking is True


def test_lowercase_breaking_footer_is_not_breaking():
    assert parse_commit("fix: x", "breaking change: nope").breaking is False


def test_breaking_footer_must_have_text():
    assert parse_commit("fix: x", "BREAKING CHANGE: ").breaking is False


def test_body_footer_on_own_line_only():
    assert parse_commit("fix: x", "see BREAKING CHANGE: nope").breaking is False


@pytest.mark.parametrize(
    "title",
    ["", "feat", "feat:", "feat: ", "feat:x", "feat : x", "1feat: x", "feat(): x",
     "feat(a: x", "Update readme", "feat: x\nfix: y", "feat(a)(b): x", " feat: x"],
)
def test_parse_commit_rejects_malformed_titles(title):
    with pytest.raises(CommitParseError):
        parse_commit(title)


def test_parse_commit_rejects_trailing_newline():
    with pytest.raises(CommitParseError):
        parse_commit("feat: x\n")


@pytest.mark.parametrize("title", [None, 1, b"feat: x", ["feat: x"]])
def test_parse_commit_rejects_wrong_title_type(title):
    with pytest.raises(TypeError):
        parse_commit(title)


@pytest.mark.parametrize("body", [None, 0, False, ["BREAKING CHANGE: x"]])
def test_parse_commit_rejects_wrong_body_type(body):
    with pytest.raises(TypeError):
        parse_commit("fix: x", body)


def test_commit_error_is_semver_bump_error():
    assert issubclass(CommitParseError, SemverBumpError)
    assert issubclass(SemverBumpError, ValueError)


# --- bump_level -------------------------------------------------------------

def test_empty_commits_have_no_bump():
    assert bump_level([]) is None
    assert bump_level(()) is None


def test_bump_level_is_highest_across_commits():
    assert bump_level(["fix: a", "feat: b"]) is BumpLevel.MINOR
    assert bump_level(["fix: a", "feat!: b"]) is BumpLevel.MAJOR


def test_bump_level_ignores_non_bumping_commits():
    assert bump_level(["docs: a", "chore: b"]) is None


def test_bump_level_is_order_independent():
    a = ["fix: a", "feat: b", "docs: c"]
    assert bump_level(a) is bump_level(list(reversed(a)))


def test_bump_level_accepts_parsed_commits():
    assert bump_level([parse_commit("feat: a")]) is BumpLevel.MINOR


def test_bump_level_rejects_malformed_commit_records():
    with pytest.raises(CommitParseError):
        bump_level(["not conventional"])
    with pytest.raises(TypeError):
        bump_level([42])
    with pytest.raises(TypeError):
        bump_level([["feat: x"]])
    with pytest.raises(TypeError):
        bump_level([None])


def test_bump_level_rejects_non_iterable_input():
    with pytest.raises(TypeError):
        bump_level("feat: x")
    with pytest.raises(TypeError):
        bump_level(b"feat: x")
    with pytest.raises(TypeError):
        bump_level(None)
    with pytest.raises(TypeError):
        bump_level(3)


# --- next_version: stable -----------------------------------------------------

@pytest.mark.parametrize(
    "commits, expected",
    [
        (["fix: a"], "1.2.4"),
        (["feat: a"], "1.3.0"),
        (["feat!: a"], "2.0.0"),
        (["fix: a", "feat: b", "fix: c"], "1.3.0"),
        (["perf: a", "fix: b"], "1.2.4"),
    ],
)
def test_next_version_stable_bumps(commits, expected):
    assert str(next_version("1.2.3", commits)) == expected


def test_next_version_breaking_footer_bumps_major():
    c = parse_commit("fix: x", "BREAKING CHANGE: gone")
    assert str(next_version("1.2.3", [c])) == "2.0.0"


def test_next_version_resets_lower_components():
    assert str(next_version("1.9.9", ["feat: a"])) == "1.10.0"
    assert str(next_version("1.9.9", ["feat!: a"])) == "2.0.0"


def test_next_version_from_zero_boundary():
    assert str(next_version("0.0.0", ["fix: a"])) == "0.0.1"
    assert str(next_version("0.0.0", ["feat!: a"])) == "1.0.0"


def test_next_version_no_bumpable_commits_returns_none():
    assert next_version("1.2.3", []) is None
    assert next_version("1.2.3", ["docs: a", "chore: b"]) is None


def test_next_version_accepts_semver_instance():
    assert str(next_version(SemVer(1, 2, 3), ["fix: a"])) == "1.2.4"


def test_next_version_drops_build_metadata():
    assert str(next_version("1.2.3+build.9", ["fix: a"])) == "1.2.4"


def test_next_version_is_order_independent():
    a = ["fix: a", "feat: b"]
    assert next_version("1.0.0", a) == next_version("1.0.0", list(reversed(a)))


def test_next_version_accepts_parsed_commits():
    assert str(next_version("1.0.0", [parse_commit("feat: a")])) == "1.1.0"


def test_next_version_returns_semver_instance():
    assert isinstance(next_version("1.0.0", ["fix: a"]), SemVer)


# --- next_version: pre-releases ----------------------------------------------

def test_prerelease_started_from_stable():
    assert str(next_version("1.2.3", ["feat: a"], prerelease="rc")) == "1.3.0-rc.1"
    assert str(next_version("1.2.3", ["feat!: a"], prerelease="beta")) == "2.0.0-beta.1"


def test_prerelease_increments_same_identifier():
    assert str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")) == "1.3.0-rc.2"


def test_prerelease_increments_from_nine_to_ten():
    assert str(next_version("1.3.0-rc.9", ["fix: a"], prerelease="rc")) == "1.3.0-rc.10"


def test_prerelease_switching_identifier_restarts_at_one():
    assert str(next_version("1.3.0-rc.4", ["fix: a"], prerelease="beta")) == "1.3.0-beta.1"


def test_prerelease_identifier_without_number_starts_at_one():
    assert str(next_version("1.3.0-rc", ["fix: a"], prerelease="rc")) == "1.3.0-rc.1"


def test_prerelease_on_prerelease_keeps_core():
    assert str(next_version("2.0.0-rc.1", ["feat!: a"], prerelease="rc")) == "2.0.0-rc.2"


def test_prerelease_without_bumpable_commits_returns_none():
    assert next_version("1.2.3", ["docs: a"], prerelease="rc") is None
    assert next_version("1.3.0-rc.1", [], prerelease="rc") is None


def test_promotion_drops_prerelease_without_extra_bump():
    assert str(next_version("1.3.0-rc.2", ["fix: a"])) == "1.3.0"
    assert str(next_version("2.0.0-rc.1", ["fix: a"])) == "2.0.0"


def test_promotion_requires_bumpable_commits():
    assert next_version("1.3.0-rc.2", ["docs: a"]) is None


def test_prerelease_result_is_valid_semver():
    result = next_version("1.2.3", ["feat: a"], prerelease="rc")
    assert parse_semver(str(result)) == result
    assert result < next_version("1.2.3", ["feat: a"])


def test_prerelease_none_means_stable():
    assert str(next_version("1.2.3", ["fix: a"], prerelease=None)) == "1.2.4"


# --- next_version: invalid input ----------------------------------------------

@pytest.mark.parametrize("current", [None, 1, b"1.0.0", ["1.0.0"], 1.0])
def test_next_version_rejects_wrong_current_type(current):
    with pytest.raises(TypeError):
        next_version(current, ["fix: a"])


@pytest.mark.parametrize("current", ["", "1.0", "v1.0.0", "1.0.0 ", "1.0.0\n"])
def test_next_version_rejects_malformed_current(current):
    with pytest.raises(InvalidVersionError):
        next_version(current, ["fix: a"])


@pytest.mark.parametrize("prerelease", ["", "rc.1", "1", "r c", "rc\n", 5, b"rc"])
def test_next_version_rejects_bad_prerelease(prerelease):
    with pytest.raises((InvalidVersionError, TypeError)):
        next_version("1.0.0", ["fix: a"], prerelease=prerelease)


def test_next_version_rejects_numeric_prerelease_identifier():
    with pytest.raises(InvalidVersionError):
        next_version("1.0.0", ["fix: a"], prerelease="7")


def test_next_version_rejects_bool_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=True)


@pytest.mark.parametrize("commits", [None, 0, False, "fix: a", b"fix: a"])
def test_next_version_rejects_non_iterable_commits(commits):
    with pytest.raises(TypeError):
        next_version("1.0.0", commits)


def test_next_version_rejects_malformed_commit_title():
    with pytest.raises(CommitParseError):
        next_version("1.0.0", ["fix: a", "Merge branch main"])


def test_next_version_rejects_non_string_commit_record():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a", None])
    with pytest.raises(TypeError):
        next_version("1.0.0", [{"title": "fix: a"}])


def test_next_version_validates_current_before_commits():
    with pytest.raises(InvalidVersionError):
        next_version("bad", ["fix: a"])


def test_next_version_is_keyword_only_for_prerelease():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], "rc")
