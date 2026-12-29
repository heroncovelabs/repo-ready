import pytest

from repo_ready.d29a_semver_bump_144 import (
    BumpLevel,
    ParsedCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


# --- parse_version -------------------------------------------------------

def test_parse_plain_version():
    v = parse_version("1.2.3")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.prerelease == () and v.build == ()
    assert str(v) == "1.2.3"


def test_parse_prerelease_and_build():
    v = parse_version("1.0.0-alpha.1+build.5")
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("build", "5")
    assert str(v) == "1.0.0-alpha.1+build.5"


def test_parse_zero_version_is_valid():
    assert parse_version("0.0.0") == Version(0, 0, 0)


def test_parse_large_integers_are_exact():
    big = 10**40
    v = parse_version(f"{big}.0.0")
    assert v.major == big


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03", "1.2.3-", "1.2.3-01",
     "1.2.3+", "1.2.3-a..b", " 1.2.3", "1.2.3\n", "1.-2.3", "a.b.c"],
)
def test_parse_rejects_malformed_versions(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


@pytest.mark.parametrize("bad", [None, 1, 1.0, b"1.2.3", ["1.2.3"], ("1", "2", "3")])
def test_parse_rejects_wrong_types(bad):
    with pytest.raises(TypeError):
        parse_version(bad)


# --- Version validation --------------------------------------------------

def test_version_rejects_negative_component():
    with pytest.raises(SemverBumpError):
        Version(-1, 0, 0)


def test_version_rejects_bool_component():
    with pytest.raises(TypeError):
        Version(True, 0, 0)


def test_version_rejects_float_component():
    with pytest.raises(TypeError):
        Version(1.0, 0, 0)


def test_version_rejects_list_prerelease():
    with pytest.raises(TypeError):
        Version(1, 0, 0, prerelease=["alpha"])


def test_version_rejects_non_str_identifier():
    with pytest.raises(TypeError):
        Version(1, 0, 0, prerelease=(["nested"],))


def test_version_rejects_invalid_identifier_characters():
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, build=("bad id",))


def test_version_rejects_leading_zero_numeric_prerelease():
    with pytest.raises(SemverBumpError):
        Version(1, 0, 0, prerelease=("01",))


# --- ordering and equality -----------------------------------------------

def test_precedence_matches_semver_spec_example():
    texts = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
             "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    versions = [parse_version(t) for t in texts]
    assert list(sort_versions(list(reversed(versions)))) == versions


def test_numeric_identifiers_compare_numerically_not_lexically():
    assert parse_version("1.0.0-2") < parse_version("1.0.0-10")


def test_numeric_identifier_lower_than_alphanumeric():
    assert parse_version("1.0.0-1") < parse_version("1.0.0-alpha")


def test_build_metadata_ignored_for_equality_and_hash():
    a = parse_version("1.0.0+a")
    b = parse_version("1.0.0+b")
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_comparison_with_non_version_is_not_implemented():
    assert Version(1, 0, 0).__eq__("1.0.0") is NotImplemented
    with pytest.raises(TypeError):
        _ = Version(1, 0, 0) < "1.0.0"


def test_comparison_operators_all_work():
    lo, hi = parse_version("1.0.0-rc.1"), parse_version("1.0.0")
    assert lo < hi and lo <= hi and hi > lo and hi >= lo and lo <= lo and hi >= hi


def test_sort_versions_rejects_non_sequence():
    with pytest.raises(TypeError):
        sort_versions({Version(1, 0, 0)})


def test_sort_versions_rejects_non_version_items():
    with pytest.raises(TypeError):
        sort_versions([Version(1, 0, 0), "2.0.0"])


def test_sort_versions_empty_is_empty_tuple():
    assert sort_versions([]) == ()


# --- parse_commit_title --------------------------------------------------

def test_parse_feat_title():
    parsed = parse_commit_title("feat(api): add export endpoint")
    assert isinstance(parsed, ParsedCommit)
    assert parsed.type == "feat"
    assert parsed.scope == "api"
    assert parsed.breaking is False
    assert parsed.description == "add export endpoint"
    assert parsed.level is BumpLevel.MINOR


def test_parse_title_without_scope():
    parsed = parse_commit_title("fix: handle empty input")
    assert parsed.scope is None
    assert parsed.level is BumpLevel.PATCH


def test_parse_perf_is_patch():
    assert parse_commit_title("perf: cache lookups").level is BumpLevel.PATCH


def test_parse_breaking_bang_is_major():
    parsed = parse_commit_title("feat(core)!: drop legacy api")
    assert parsed.breaking is True
    assert parsed.level is BumpLevel.MAJOR


def test_parse_breaking_bang_without_scope():
    assert parse_commit_title("refactor!: rename module").level is BumpLevel.MAJOR


def test_non_bumping_type_has_no_level():
    assert parse_commit_title("docs: update readme").level is BumpLevel.NONE
    assert parse_commit_title("chore: bump tooling").level is BumpLevel.NONE


def test_type_is_normalized_to_lowercase():
    assert parse_commit_title("FEAT: loud").type == "feat"


@pytest.mark.parametrize(
    "title",
    ["", "feat add thing", "feat:add", "feat:  two spaces", "feat: ", "feat: trailing ",
     "feat(): empty scope", "(api): no type", "feat(api: unclosed", "feat: a\nb",
     " feat: lead space", "1feat: digit type", "feat!:"],
)
def test_parse_title_rejects_malformed(title):
    with pytest.raises(SemverBumpError):
        parse_commit_title(title)


@pytest.mark.parametrize("bad", [None, 3, b"feat: x", ["feat: x"]])
def test_parse_title_rejects_wrong_type(bad):
    with pytest.raises(TypeError):
        parse_commit_title(bad)


# --- bump_level ----------------------------------------------------------

def test_bump_level_empty_is_none():
    assert bump_level([]) is BumpLevel.NONE


def test_bump_level_takes_highest():
    assert bump_level(["fix: a", "feat: b", "docs: c"]) is BumpLevel.MINOR


def test_bump_level_breaking_beats_everything():
    assert bump_level(["feat: a", "fix!: b"]) is BumpLevel.MAJOR


def test_bump_level_order_does_not_matter():
    a = ["fix: a", "feat: b", "chore: c"]
    assert bump_level(a) == bump_level(list(reversed(a)))


def test_bump_level_accepts_tuple():
    assert bump_level(("fix: a",)) is BumpLevel.PATCH


def test_bump_level_rejects_string_instead_of_list():
    with pytest.raises(TypeError):
        bump_level("feat: a")


def test_bump_level_rejects_non_str_record():
    with pytest.raises(TypeError):
        bump_level(["fix: a", ["feat: b"]])


def test_bump_level_rejects_malformed_record_even_if_non_bumping():
    with pytest.raises(SemverBumpError):
        bump_level(["docs: fine", "not a commit"])


def test_bump_level_ordering_values():
    assert BumpLevel.NONE < BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


# --- next_version: release bumps -----------------------------------------

def test_next_patch_from_fix():
    assert str(next_version("1.2.3", ["fix: a"])) == "1.2.4"


def test_next_minor_resets_patch():
    assert str(next_version("1.2.3", ["feat: a", "fix: b"])) == "1.3.0"


def test_next_major_resets_minor_and_patch():
    assert str(next_version("1.2.3", ["feat!: a"])) == "2.0.0"


def test_next_version_from_zero():
    assert str(next_version("0.0.0", ["fix: a"])) == "0.0.1"


def test_next_version_accepts_version_object():
    assert str(next_version(Version(2, 0, 9), ["feat: x"])) == "2.1.0"


def test_next_version_no_bumping_titles_returns_current():
    assert str(next_version("1.2.3", ["docs: a", "chore: b"])) == "1.2.3"


def test_next_version_empty_titles_returns_current():
    assert str(next_version("1.2.3", [])) == "1.2.3"


def test_next_version_drops_build_metadata_on_bump():
    assert str(next_version("1.2.3+meta", ["fix: a"])) == "1.2.4"


def test_next_version_handles_huge_components():
    big = 10**30
    assert next_version(f"{big}.0.0", ["feat!: x"]).major == big + 1


def test_next_version_result_is_a_version():
    assert isinstance(next_version("1.0.0", ["fix: a"]), Version)


# --- next_version: prerelease handling -----------------------------------

def test_prerelease_label_starts_at_one():
    assert str(next_version("1.2.3", ["feat: a"], prerelease="rc")) == "1.3.0-rc.1"


def test_prerelease_increments_existing_counter():
    assert str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")) == "1.3.0-rc.2"


def test_prerelease_different_label_restarts_counter():
    assert str(next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc")) == "1.3.0-rc.1"


def test_prerelease_different_label_after_release_bumps_core():
    assert str(next_version("1.3.0", ["fix: a"], prerelease="rc")) == "1.3.1-rc.1"


def test_prerelease_counter_absent_appends_one():
    assert str(next_version("1.0.0-rc", ["fix: a"], prerelease="rc")) == "1.0.0-rc.1"


def test_bumping_prerelease_drops_pre_when_core_already_pending():
    assert str(next_version("1.2.0-rc.1", ["fix: a"])) == "1.2.0"


def test_minor_on_prerelease_with_zero_patch_keeps_core():
    assert str(next_version("1.2.0-rc.1", ["feat: a"])) == "1.2.0"


def test_minor_on_prerelease_with_nonzero_patch_bumps_minor():
    assert str(next_version("1.2.1-rc.1", ["feat: a"])) == "1.3.0"


def test_major_on_prerelease_with_zero_minor_patch_keeps_core():
    assert str(next_version("2.0.0-beta.1", ["feat!: a"])) == "2.0.0"


def test_major_on_prerelease_with_nonzero_minor_bumps_major():
    assert str(next_version("2.1.0-beta.1", ["feat!: a"])) == "3.0.0"


def test_prerelease_result_precedes_release():
    assert next_version("1.2.3", ["feat: a"], prerelease="rc") < next_version("1.2.3", ["feat: a"])


def test_prerelease_with_no_bump_returns_current():
    assert str(next_version("1.2.3", ["docs: a"], prerelease="rc")) == "1.2.3"


@pytest.mark.parametrize("label", ["", "rc.1", "a b", "1", "01", "rc!"])
def test_invalid_prerelease_label_rejected(label):
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a"], prerelease=label)


@pytest.mark.parametrize("label", [5, b"rc", ["rc"], True])
def test_prerelease_label_wrong_type_rejected(label):
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=label)


# --- next_version: input validation --------------------------------------

def test_current_wrong_type_rejected():
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])


def test_current_malformed_string_rejected():
    with pytest.raises(SemverBumpError):
        next_version("v1.2", ["fix: a"])


def test_titles_string_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")


def test_malformed_title_rejected_during_bump():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a", "oops"])


def test_non_str_title_rejected_during_bump():
    with pytest.raises(TypeError):
        next_version("1.0.0", [None])


def test_malformed_title_rejected_even_without_bump():
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["docs: ok", "bad title"])


def test_error_class_is_value_error():
    assert issubclass(SemverBumpError, ValueError)


# --- determinism ---------------------------------------------------------

def test_results_are_deterministic_across_calls():
    titles = ["feat(a): x", "fix: y", "docs: z"]
    assert next_version("3.4.5", titles) == next_version("3.4.5", titles)
    assert str(next_version("3.4.5", titles)) == "3.5.0"
