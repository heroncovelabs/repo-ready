import pytest

from repo_ready.changelog_builder_d25o1_124 import (
    ParsedCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_bang_commit():
    assert parse_commit("Feat(api)!: drop v1") == ParsedCommit(
        subject="drop v1", type="feat", scope="api", breaking=True
    )


def test_parse_plain_and_blank_scope():
    assert parse_commit("fix: a bug") == ParsedCommit(subject="a bug", type="fix")
    assert parse_commit("fix(): a bug").scope is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token):
    message = f"fix: x\n\nBody text.\n\n{token}: config\nkey renamed\nRefs: #1"
    commit = parse_commit(message)
    assert commit.breaking is True
    assert commit.breaking_notes == ("config key renamed",)


def test_breaking_footer_after_other_footer_and_crlf():
    commit = parse_commit("fix: x\r\n\r\nRefs #12\r\nBREAKING CHANGE: gone\r\n")
    assert commit.breaking_notes == ("gone",)


@pytest.mark.parametrize(
    "message",
    [
        "fix: x\n\nThis is not a\nBREAKING CHANGE: mid paragraph",
        "fix: x\nBREAKING CHANGE: no blank line",
        "fix: x\n\nbreaking change: lower case",
    ],
)
def test_text_that_is_not_a_breaking_footer(message):
    assert parse_commit(message).breaking is False


@pytest.mark.parametrize("header", ["Update readme", "feat:no space", "Merge branch 'x'"])
def test_non_conventional(header):
    commit = parse_commit(header)
    assert commit == ParsedCommit(subject=header)
    assert commit.conventional is False


def test_non_conventional_with_breaking_footer():
    assert parse_commit("Rework\n\nBREAKING CHANGE: all").breaking is True


@pytest.mark.parametrize("bad, error", [("", ValueError), (" \n ", ValueError), (None, TypeError)])
def test_parse_errors(bad, error):
    with pytest.raises(error):
        parse_commit(bad)


@pytest.mark.parametrize(
    "base, commits, expected",
    [
        ("1.2.3", ["fix!: x", "feat: y"], "2.0.0"),
        ("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"], "2.0.0"),
        ("1.2.3", ["fix: x", "feat(ui): y"], "1.3.0"),
        ("1.2.3", ["fix: x"], "1.2.4"),
        ("1.2.3", ["docs: x"], "1.2.4"),
        ("1.2.3", ["Update readme"], "1.2.4"),
        ("0.4.2", ["feat!: x"], "0.5.0"),
        ("0.4.2", ["feat: x"], "0.5.0"),
        ("0.4.2", ["fix: x"], "0.4.3"),
        ("0.0.1", ["fix: x\n\nBREAKING CHANGE: y"], "0.1.0"),
        ("v1.2.3-rc.1+build", [], "1.2.3"),
    ],
)
def test_next_version(base, commits, expected):
    assert next_version(base, commits) == expected


@pytest.mark.parametrize("base", ["1.2", "01.2.3", "1.2.3\n", "latest"])
def test_invalid_version(base):
    with pytest.raises(ValueError):
        next_version(base, [])


@pytest.mark.parametrize("base, commits", [(1, []), ("1.0.0", "fix: x"), ("1.0.0", [1])])
def test_wrong_types(base, commits):
    with pytest.raises(TypeError):
        next_version(base, commits)


def test_render_groups_in_order():
    commits = [
        "Update readme",
        "fix(db): close handle",
        "feat: add export",
        "refactor!: new api\n\nBREAKING CHANGE: call\nchanged",
        "chore: tidy",
    ]
    assert render_release_notes("2.0.0", commits) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- new api\n  - call changed\n\n"
        "### Features\n\n- add export\n\n"
        "### Fixes\n\n- **db:** close handle\n\n"
        "### Other Changes\n\n- Update readme\n- tidy\n"
    )


def test_render_empty_and_blank_version():
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No changes._\n"
    with pytest.raises(ValueError):
        render_release_notes(" ", [])


def test_build_release_consumes_generator_once():
    release = build_release("0.1.0", (m for m in ["feat: x"]))
    assert release.version == "0.2.0"
    assert release.notes == "## 0.2.0\n\n### Features\n\n- x\n"
