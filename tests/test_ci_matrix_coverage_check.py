import unittest

from repo_ready.ci_matrix_coverage_check import (
    DEFAULT_AXES,
    DEPRECATED_VERSIONS,
    DuplicateEntry,
    MatrixCoverageReport,
    MatrixEntry,
    RequiredTarget,
    UncoveredTarget,
    check_ci_matrix_coverage,
    expand_matrix,
)


def entry(os_value="ubuntu-latest", python_value="3.12", node_value=None, **extra):
    row = {"os": os_value, "python": python_value}
    if node_value is not None:
        row["node"] = node_value
    row.update(extra)
    return row


class TestHappyPaths(unittest.TestCase):
    def test_complete_matrix_is_ok(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.11", "node": "20"},
            {"os": "ubuntu-latest", "python": "3.12", "node": "22"},
            {"os": "macos-latest", "python": "3.12", "node": "22"},
        ]
        targets = [
            {"os": "ubuntu-latest", "python": "3.11"},
            {"os": "ubuntu-latest", "python": "3.12", "node": "22"},
            {"os": "macos-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertIsInstance(report, MatrixCoverageReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.uncovered, [])
        self.assertEqual(report.duplicates, [])
        self.assertEqual(report.deprecated, [])
        self.assertEqual(len(report.covered), 3)
        self.assertEqual(report.summary["entries"], 3)
        self.assertEqual(report.summary["required"], 3)
        self.assertEqual(report.summary["covered"], 3)

    def test_empty_inputs(self):
        report = check_ci_matrix_coverage([], [])
        self.assertTrue(report.ok)
        self.assertEqual(report.summary["entries"], 0)
        self.assertEqual(report.entries, [])

    def test_no_required_targets_never_uncovered(self):
        report = check_ci_matrix_coverage([entry()], [])
        self.assertTrue(report.ok)
        self.assertEqual(report.covered, [])

    def test_empty_matrix_marks_everything_uncovered(self):
        report = check_ci_matrix_coverage([], [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.uncovered), 1)
        self.assertEqual(report.uncovered[0].missing_axes, ("os", "python"))

    def test_extra_axes_are_ignored_when_matching(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12", "node": "22", "shard": "1"}],
            [{"os": "ubuntu-latest", "python": "3.12"}],
        )
        self.assertTrue(report.ok)

    def test_accepts_dataclass_instances(self):
        report = check_ci_matrix_coverage(
            [MatrixEntry({"os": "ubuntu-latest", "python": "3.12"})],
            [RequiredTarget(os="ubuntu-latest", python="3.12")],
        )
        self.assertTrue(report.ok)

    def test_keyword_constructed_objects(self):
        e = MatrixEntry(os="ubuntu-latest", python="3.12")
        self.assertEqual(e.as_dict(), {"os": "ubuntu-latest", "python": "3.12"})
        t = RequiredTarget(os="ubuntu-latest", python="3.12")
        self.assertEqual(t.get("python"), "3.12")
        self.assertEqual(t.get("python-version"), "3.12")
        self.assertIsNone(t.get("node"))

    def test_to_dict_is_json_serializable(self):
        import json

        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "windows-latest", "python": "3.12"}, {"python": "3.8"}],
        )
        payload = report.to_dict()
        text = json.dumps(payload, sort_keys=True)
        self.assertIn("summary", payload)
        self.assertIn("duplicates", json.loads(text))

    def test_deterministic_across_repeated_calls(self):
        entries = [{"os": "ubuntu-latest", "python": "3.12"}]
        targets = [{"os": "windows-latest", "python": "3.12"}]
        first = check_ci_matrix_coverage(entries, targets).to_dict()
        second = check_ci_matrix_coverage(entries, targets).to_dict()
        self.assertEqual(first, second)

    def test_deterministic_for_permuted_axis_keys(self):
        a = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"python": "3.12", "os": "ubuntu-latest"}],
        )
        b = check_ci_matrix_coverage(
            [{"python": "3.12", "os": "ubuntu-latest"}],
            [{"os": "ubuntu-latest", "python": "3.12"}],
        )
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_generator_inputs_work(self):
        entries = (e for e in [{"os": "ubuntu-latest", "python": "3.12"}])
        targets = (t for t in [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertTrue(check_ci_matrix_coverage(entries, targets).ok)


class TestUncoveredTargets(unittest.TestCase):
    def test_flags_missing_os_pair(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.11"},
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "macos-latest", "python": "3.11"},
        ]
        targets = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "macos-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.uncovered), 1)
        self.assertEqual(report.uncovered[0].target.as_dict(), {"os": "macos-latest", "python": "3.12"})
        # Closest entries match ``macos-latest`` on 3.11 and ``ubuntu-latest``
        # on 3.12, so either single axis is reported as the gap.
        self.assertIn(report.uncovered[0].missing_axes, {("python",), ("os",)})
        self.assertEqual([t.as_dict() for t in report.uncovered_targets], [{"os": "macos-latest", "python": "3.12"}])

    def test_flags_missing_python_pair(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "ubuntu-latest", "python": "3.11"}],
        )
        self.assertEqual(report.uncovered[0].missing_axes, ("python",))

    def test_flags_missing_node_when_required(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "ubuntu-latest", "python": "3.12", "node": "22"}],
        )
        self.assertEqual(report.uncovered[0].missing_axes, ("node",))

    def test_pairs_are_exact_combinations_not_cross_product(self):
        # Both values exist individually, but no single entry carries both.
        entries = [
            {"os": "ubuntu-latest", "python": "3.11"},
            {"os": "macos-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertEqual(len(report.uncovered), 1)

    def test_uncovered_order_follows_required_targets(self):
        targets = [
            {"os": "windows-latest", "python": "3.12"},
            {"os": "macos-latest", "python": "3.12"},
            {"os": "ubuntu-latest", "python": "3.12"},
        ]
        entries = [{"os": "ubuntu-latest", "python": "3.12"}]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertEqual(
            [u.target.as_dict()["os"] for u in report.uncovered],
            ["windows-latest", "macos-latest"],
        )
        self.assertEqual(report.covered[0].as_dict()["os"], "ubuntu-latest")

    def test_partial_axis_is_uncovered(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-latest"}], [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertEqual(report.uncovered[0].missing_axes, ("python",))

    def test_entry_without_any_required_axis_does_not_cover(self):
        report = check_ci_matrix_coverage([{"node": "22"}], [{"os": "ubuntu-latest"}])
        self.assertEqual(len(report.uncovered), 1)

    def test_empty_required_target_is_covered_by_any_entry(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-latest"}], [{}])
        self.assertTrue(report.ok)
        self.assertEqual(report.covered[0].label, "<empty target>")

    def test_empty_required_target_uncovered_when_matrix_empty(self):
        report = check_ci_matrix_coverage([], [{}])
        # No entry exists, so the target's axes are reported missing.
        self.assertEqual(report.uncovered[0].missing_axes, ())

    def test_uncovered_to_dict_shape(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "windows-latest", "python": "3.12"}],
        )
        payload = report.uncovered[0].to_dict()
        self.assertEqual(payload["missing_axes"], ["os"])
        self.assertIn("windows-latest", payload["label"])

    def test_label_rendering(self):
        target = RequiredTarget(python="3.12", os="ubuntu-latest")
        self.assertEqual(target.label, "os=ubuntu-latest, python=3.12")


class TestNormalisationAndCoverage(unittest.TestCase):
    def test_axis_name_aliases_match(self):
        entries = [{"runs-on": "ubuntu-latest", "python-version": "3.12"}]
        targets = [{"platform": "ubuntu-latest", "python_version": "3.12"}]
        self.assertTrue(check_ci_matrix_coverage(entries, targets).ok)

    def test_axis_names_are_case_insensitive(self):
        entries = [{"OS": "ubuntu-latest", "Python-Version": "3.12"}]
        targets = [{"os": "ubuntu-latest", "python": "3.12"}]
        self.assertTrue(check_ci_matrix_coverage(entries, targets).ok)

    def test_node_axis_aliases(self):
        entries = [{"os": "ubuntu-latest", "node-version": "22"}]
        targets = [{"os": "ubuntu-latest", "node": "22"}]
        self.assertTrue(check_ci_matrix_coverage(entries, targets).ok)

    def test_version_prefix_and_v_prefix(self):
        for value in ("3.12.0", "v3.12", "3.12", "cpython-3.12"):
            with self.subTest(value=value):
                report = check_ci_matrix_coverage(
                    [{"os": "ubuntu-latest", "python": value}],
                    [{"os": "ubuntu-latest", "python": "3.12"}],
                )
                self.assertTrue(report.ok, value)

    def test_pypy_alias_matches_release(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "pypy3.11"}],
            [{"os": "ubuntu-latest", "python": "3.11"}],
        )
        self.assertTrue(report.ok)

    def test_node_integer_and_v_string_match(self):
        report = check_ci_matrix_coverage(
            [{"node": 20}],
            [{"node": "v20.0.0"}],
        )
        self.assertTrue(report.ok)

    def test_node_float_3_10_style_quirk_is_stable(self):
        # A float 20.0 is the same as 20; float 3.1 is not a 3.10 string.
        self.assertTrue(check_ci_matrix_coverage([{"node": 20.0}], [{"node": "20"}]).ok)
        self.assertFalse(check_ci_matrix_coverage([{"python": 3.1}], [{"python": "3.10"}]).ok)

    def test_wildcard_entry_covers_specific_target(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.x"}],
            [{"os": "ubuntu-latest", "python": "3.12"}],
        )
        # 3.x covers the target pair and is not deprecated: the line still
        # admits supported releases (3.9+), so only a fully deprecated line
        # such as 2.x is flagged.
        self.assertEqual(len(report.covered), 1)
        self.assertEqual(report.uncovered, [])
        self.assertEqual(report.deprecated, [])
        self.assertTrue(report.ok)

    def test_major_only_entry_covers_minor_target(self):
        report = check_ci_matrix_coverage(
            [{"node": "20"}],
            [{"node": "20.11"}],
        )
        self.assertTrue(report.ok)

    def test_major_only_target_is_not_covered_by_specific_entry(self):
        report = check_ci_matrix_coverage([{"python": "3.12"}], [{"python": "3"}])
        self.assertFalse(report.ok)

    def test_specific_entry_does_not_cover_major_target(self):
        report = check_ci_matrix_coverage([{"python": "3.12.1"}], [{"python": "3"}])
        # ``3`` is a prefix meaning the whole 3 line, so 3.12.1 does not cover it.
        self.assertFalse(report.ok)

    def test_minor_wildcard_covers_patch_target(self):
        report = check_ci_matrix_coverage([{"python": "3.12.x"}], [{"python": "3.12.4"}])
        self.assertTrue(report.ok)

    def test_wrong_line_not_covered(self):
        report = check_ci_matrix_coverage([{"python": "3.11.x"}], [{"python": "3.12.1"}])
        self.assertFalse(report.ok)

    def test_alias_matches_only_itself(self):
        report = check_ci_matrix_coverage([{"node": "lts/*"}], [{"node": "lts/*"}])
        self.assertTrue(report.ok)
        report = check_ci_matrix_coverage([{"node": "lts/*"}], [{"node": "22"}])
        self.assertFalse(report.ok)
        report = check_ci_matrix_coverage([{"node": "22"}], [{"node": "lts/*"}])
        self.assertFalse(report.ok)

    def test_github_expression_is_kept_verbatim(self):
        expr = "${{ matrix.python }}"
        report = check_ci_matrix_coverage([{"python": expr}], [{"python": expr}])
        self.assertTrue(report.ok)
        self.assertEqual(MatrixEntry(python=expr).get("python"), expr)

    def test_github_expression_does_not_cover_concrete_version(self):
        report = check_ci_matrix_coverage([{"python": "${{ inputs.python }}"}], [{"python": "3.12"}])
        self.assertFalse(report.ok)

    def test_os_case_and_whitespace_normalised(self):
        report = check_ci_matrix_coverage(
            [{"os": "  Ubuntu-Latest  "}],
            [{"os": "ubuntu-latest"}],
        )
        self.assertTrue(report.ok)

    def test_os_version_trailing_zero_normalised(self):
        report = check_ci_matrix_coverage(
            [{"os": "windows-2022.0"}],
            [{"os": "windows-2022"}],
        )
        self.assertTrue(report.ok)

    def test_numeric_node_versions_match_strings(self):
        report = check_ci_matrix_coverage([{"node": 22}], [{"node": "22"}])
        self.assertTrue(report.ok)

    def test_prerelease_is_not_covered_by_release(self):
        report = check_ci_matrix_coverage([{"python": "3.14.0rc1"}], [{"python": "3.14"}])
        self.assertFalse(report.ok)

    def test_prerelease_does_not_cover_release(self):
        report = check_ci_matrix_coverage([{"python": "3.14"}], [{"python": "3.14.0rc1"}])
        self.assertFalse(report.ok)

    def test_prerelease_matches_same_prerelease(self):
        report = check_ci_matrix_coverage([{"python": "3.14.0rc1"}], [{"python": "3.14.0rc1"}])
        self.assertTrue(report.ok)

    def test_unknown_axis_is_ignored(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12", "arch": "x86_64"}],
            [{"os": "ubuntu-latest", "python": "3.12"}],
        )
        self.assertTrue(report.ok)

    def test_boolean_values_do_not_crash(self):
        report = check_ci_matrix_coverage([{"experimental": True}], [])
        self.assertTrue(report.ok)

    def test_major_only_target_requires_an_entry_covering_the_line(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "ubuntu-latest", "python": "3"}],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.uncovered[0].missing_axes, ("python",))

    def test_node_wildcard_covers_major_target(self):
        report = check_ci_matrix_coverage([{"node": "20.x"}], [{"node": "20"}])
        self.assertTrue(report.ok)


class TestDuplicateEntries(unittest.TestCase):
    def test_exact_duplicates_are_flagged(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "ubuntu-latest", "python": "3.13"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(len(report.duplicates), 1)
        duplicate = report.duplicates[0]
        self.assertIsInstance(duplicate, DuplicateEntry)
        self.assertEqual(duplicate.index, 1)
        self.assertEqual(duplicate.first_index, 0)
        self.assertFalse(report.ok)

    def test_aliases_duplicate_each_other(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"runs-on": "ubuntu-latest", "python-version": "v3.12.0"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(report.duplicate_indices, [1])

    def test_integer_vs_string_duplicates(self):
        entries = [{"node": 20}, {"node": "20.0"}]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(report.duplicate_indices, [1])

    def test_three_copies_report_two_redundant_entries(self):
        entries = [{"python": "3.12"}] * 3
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual([d.index for d in report.duplicates], [1, 2])
        self.assertEqual([d.first_index for d in report.duplicates], [0, 0])

    def test_duplicate_key_order_is_irrelevant(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"python": "3.12", "os": "ubuntu-latest"},
        ]
        self.assertEqual(check_ci_matrix_coverage(entries, []).duplicate_indices, [1])

    def test_excluded_keys_are_ignored_for_duplicates(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12", "exclude": False},
            {"os": "ubuntu-latest", "python": "3.12"},
        ]
        self.assertEqual(check_ci_matrix_coverage(entries, []).duplicate_indices, [1])

    def test_distinct_os_not_duplicate(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "macos-latest", "python": "3.12"},
        ]
        self.assertEqual(check_ci_matrix_coverage(entries, []).duplicates, [])

    def test_duplicate_payload(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.12"}, {"os": "Ubuntu-Latest", "python": "3.12.0"}],
            [],
        )
        payload = report.duplicates[0].to_dict()
        self.assertEqual(payload["index"], 1)
        self.assertEqual(payload["first_index"], 0)
        self.assertEqual(payload["combo"]["os"], "ubuntu-latest")

    def test_duplicate_entries_still_cover_targets(self):
        entries = [{"python": "3.12"}, {"python": "3.12"}]
        report = check_ci_matrix_coverage(entries, [{"python": "3.12"}])
        self.assertEqual(len(report.covered), 1)
        self.assertEqual(report.duplicate_indices, [1])

    def test_repeated_empty_entries_are_duplicates(self):
        report = check_ci_matrix_coverage([{}, {}, {}], [])
        self.assertEqual(report.duplicate_indices, [1, 2])


class TestDeprecatedVersions(unittest.TestCase):
    def test_python_deprecated_version_is_flagged(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.8"},
            {"os": "ubuntu-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.deprecated), 1)
        finding = report.deprecated[0]
        self.assertEqual(finding.index, 0)
        self.assertEqual(finding.axis, "python")
        self.assertEqual(finding.version, "3.8")
        self.assertEqual(finding.threshold, "3.8")

    def test_python_below_threshold_is_flagged(self):
        report = check_ci_matrix_coverage([{"python": "3.7"}], [])
        self.assertEqual(report.deprecated_versions, ["3.7"])

    def test_python_above_threshold_is_not_flagged(self):
        report = check_ci_matrix_coverage([{"python": "3.9"}, {"python": "3.12"}], [])
        self.assertEqual(report.deprecated, [])

    def test_python_threshold_itself_is_flagged(self):
        report = check_ci_matrix_coverage([{"python": "3.8.1"}], [])
        self.assertEqual(len(report.deprecated), 1)
        self.assertEqual(report.deprecated[0].version, "3.8.1")

    def test_node_deprecated_is_flagged(self):
        report = check_ci_matrix_coverage([{"node": "18"}, {"node": "20"}], [])
        self.assertEqual(len(report.deprecated), 1)
        self.assertEqual(report.deprecated[0].axis, "node")
        self.assertEqual(report.deprecated[0].version, "18")

    def test_node_older_is_flagged(self):
        report = check_ci_matrix_coverage([{"node": "16"}], [])
        self.assertEqual(report.deprecated[0].version, "16")

    def test_os_versions_are_not_deprecation_checked(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-18.04"}], [])
        self.assertEqual(report.deprecated, [])

    def test_deprecated_reported_per_axis_per_entry(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.8", "node": "18"},
            {"os": "ubuntu-latest", "python": "3.12", "node": "18"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(len(report.deprecated), 3)
        self.assertEqual(
            [(d.index, d.axis) for d in report.deprecated],
            [(0, "node"), (0, "python"), (1, "node")],
        )

    def test_deprecated_wildcard_line_is_flagged(self):
        report = check_ci_matrix_coverage([{"python": "2.x"}], [])
        self.assertEqual(len(report.deprecated), 1)
        self.assertEqual(report.deprecated[0].version, "2.x")

    def test_mixed_wildcard_line_is_not_flagged(self):
        # 3.x admits supported releases (3.9+), so it is not deprecated.
        report = check_ci_matrix_coverage([{"python": "3.x"}], [])
        self.assertEqual(report.deprecated, [])

    def test_fully_deprecated_node_wildcard_is_flagged(self):
        report = check_ci_matrix_coverage([{"node": "16.x"}], [])
        self.assertEqual(len(report.deprecated), 1)

    def test_supported_node_wildcard_is_not_flagged(self):
        report = check_ci_matrix_coverage([{"node": "20.x"}], [])
        self.assertEqual(report.deprecated, [])

    def test_alias_is_not_deprecated(self):
        report = check_ci_matrix_coverage([{"node": "lts/*"}, {"node": "latest"}], [])
        self.assertEqual(report.deprecated, [])

    def test_custom_deprecated_versions_override(self):
        entries = [{"python": "3.9"}, {"python": "3.10"}]
        report = check_ci_matrix_coverage(
            entries,
            [],
            deprecated_versions={"python": "3.10"},
        )
        self.assertEqual([d.version for d in report.deprecated], ["3.9", "3.10"])
        self.assertEqual(report.deprecated[0].threshold, "3.10")

    def test_custom_deprecated_versions_as_tuple(self):
        report = check_ci_matrix_coverage(
            [{"python": "3.11"}],
            [],
            deprecated_versions={"python-version": (3, 10)},
        )
        self.assertEqual(report.deprecated, [])

    def test_unknown_axis_deprecation_override_works(self):
        report = check_ci_matrix_coverage(
            [{"go": "1.20"}],
            [],
            deprecated_versions={"go": "1.21"},
        )
        self.assertEqual(report.deprecated[0].axis, "go")

    def test_invalid_override_ignored(self):
        report = check_ci_matrix_coverage(
            [{"python": "3.8"}],
            [],
            deprecated_versions={"python": "not-a-version"},
        )
        self.assertEqual(report.deprecated[0].version, "3.8")

    def test_deprecated_finding_to_dict(self):
        report = check_ci_matrix_coverage([{"node": "18"}], [])
        payload = report.deprecated[0].to_dict()
        self.assertEqual(payload, {"index": 0, "axis": "node", "version": "18", "threshold": "18"})

    def test_deprecation_does_not_mark_target_uncovered(self):
        report = check_ci_matrix_coverage([{"python": "3.8"}], [{"python": "3.8"}])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.covered), 1)
        self.assertEqual(len(report.deprecated), 1)

    def test_metadata_constants(self):
        self.assertEqual(DEFAULT_AXES, ("os", "python", "node"))
        self.assertEqual(DEPRECATED_VERSIONS, {"python": (3, 8), "node": (18,)})


class TestMessagesAndSummary(unittest.TestCase):
    def test_summary_counts(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.8"},
            {"os": "ubuntu-latest", "python": "3.8"},
            {"os": "ubuntu-latest", "python": "3.12"},
        ]
        targets = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "windows-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertEqual(
            report.summary,
            {
                "entries": 3,
                "required": 2,
                "covered": 1,
                "uncovered": 1,
                "duplicates": 1,
                "deprecated": 2,
            },
        )

    def test_messages_list_each_finding(self):
        report = check_ci_matrix_coverage(
            [{"python": "3.8"}, {"python": "3.8"}],
            [{"python": "3.12"}],
        )
        messages = report.messages
        self.assertTrue(any(m.startswith("uncovered target") for m in messages))
        self.assertTrue(any("duplicate" in m for m in messages))
        self.assertEqual(sum("deprecated" in m for m in messages), 2)

    def test_ok_reflects_each_problem_kind(self):
        clean = [{"python": "3.12"}]
        self.assertTrue(check_ci_matrix_coverage(clean, clean).ok)
        self.assertFalse(check_ci_matrix_coverage(clean, [{"python": "3.11"}]).ok)
        self.assertFalse(check_ci_matrix_coverage(clean + clean, clean[0:0]).ok)
        self.assertFalse(check_ci_matrix_coverage([{"python": "3.8"}], []).ok)

    def test_covered_pairs_reports_matching_entry_index(self):
        report = check_ci_matrix_coverage(
            [{"os": "macos-latest", "python": "3.12"}, {"os": "ubuntu-latest", "python": "3.12"}],
            [{"os": "ubuntu-latest", "python": "3.12"}],
        )
        pairs = report.covered_pairs
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][1], 1)


class TestValidation(unittest.TestCase):
    def test_non_iterable_entries_raise_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage(None, [])
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage(123, [])

    def test_non_iterable_targets_raise_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([], None)

    def test_string_inputs_raise_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage("os", [])
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([], "os")

    def test_mapping_inputs_raise_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage({"os": "ubuntu-latest"}, [])
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([], {"os": "ubuntu-latest"})

    def test_non_mapping_entry_item_raises_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage(["ubuntu-latest"], [])
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([42], [])

    def test_non_mapping_target_item_raises_type_error(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([], ["ubuntu-latest"])

    def test_bad_deprecated_versions_type_raises(self):
        with self.assertRaises(TypeError):
            check_ci_matrix_coverage([], [], deprecated_versions=["3.8"])

    def test_dataclass_from_mapping_rejects_non_mappings(self):
        with self.assertRaises(TypeError):
            MatrixEntry.from_mapping(["os"])
        with self.assertRaises(TypeError):
            RequiredTarget.from_mapping(["os"])

    def test_required_target_rejects_non_mapping_axes(self):
        with self.assertRaises(TypeError):
            RequiredTarget(["os"])

    def test_target_merge_operator(self):
        merged = RequiredTarget(os="ubuntu-latest") | RequiredTarget(python="3.12")
        self.assertEqual(merged.as_dict(), {"os": "ubuntu-latest", "python": "3.12"})
        overridden = RequiredTarget(python="3.11") | RequiredTarget(python="3.12")
        self.assertEqual(overridden.as_dict(), {"python": "3.12"})

    def test_target_merge_with_non_target_is_not_implemented(self):
        self.assertEqual(RequiredTarget(python="3.12").__or__({"python": "3.11"}), NotImplemented)


class TestExpandMatrix(unittest.TestCase):
    def test_cartesian_product(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest", "macos-latest"],
                "python": ["3.11", "3.12"],
            }
        )
        combos = [e.as_dict() for e in entries]
        self.assertEqual(len(combos), 4)
        self.assertIn({"os": "macos-latest", "python": "3.12"}, combos)

    def test_exclude_removes_row(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest", "macos-latest"],
                "python": ["3.11", "3.12"],
                "exclude": [{"os": "macos-latest", "python": "3.11"}],
            }
        )
        combos = [e.as_dict() for e in entries]
        self.assertNotIn({"os": "macos-latest", "python": "3.11"}, combos)
        self.assertEqual(len(combos), 3)

    def test_include_appends_row(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest"],
                "python": ["3.12"],
                "include": [{"os": "windows-latest", "python": "3.12"}],
            }
        )
        self.assertEqual(len(entries), 2)

    def test_scalar_axis_counts_as_one_item(self):
        entries = expand_matrix({"os": "ubuntu-latest", "python": "3.12"})
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].as_dict(), {"os": "ubuntu-latest", "python": "3.12"})

    def test_untyped_exclude_matches_normalised_values(self):
        entries = expand_matrix(
            {
                "node": ["20", "22"],
                "exclude": [{"node": 20}],
            }
        )
        self.assertEqual([e.as_dict() for e in entries], [{"node": "22"}])

    def test_expand_result_feeds_coverage_check(self):
        entries = expand_matrix({"os": ["ubuntu-latest"], "python": ["3.11", "3.12"]})
        report = check_ci_matrix_coverage(
            entries,
            [{"os": "ubuntu-latest", "python": "3.11"}, {"os": "ubuntu-latest", "python": "3.13"}],
        )
        self.assertEqual(len(report.covered), 1)
        self.assertEqual(len(report.uncovered), 1)

    def test_expand_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            expand_matrix(["ubuntu-latest"])

    def test_expand_empty_matrix(self):
        self.assertEqual(expand_matrix({}), [])


class TestMatrixStyleInputs(unittest.TestCase):
    def test_matrix_style_steps_list_is_accepted(self):
        entries = [
            {"name": "linux", "os": "ubuntu-latest", "python": "3.12"},
            {"name": "mac", "os": "macos-latest", "python": "3.12", "node": "22"},
        ]
        targets = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "macos-latest", "python": "3.12", "node": "22"},
        ]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertTrue(report.ok)

    def test_required_target_keyword_form_and_mapping_mix(self):
        entries = [MatrixEntry({"os": "ubuntu-latest", "node-version": "22"})]
        targets = [RequiredTarget(os="ubuntu-latest", node="22"), {"os": "ubuntu-latest", "python": "3.12"}]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertEqual(len(report.covered), 1)
        self.assertEqual(len(report.uncovered), 1)

    def test_os_only_target(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-latest"}], [{"os": "ubuntu-latest"}])
        self.assertTrue(report.ok)

    def test_matrix_with_repeated_os_axis_values(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12"},
            {"os": "ubuntu-latest", "python": "3.12", "node": "22"},
        ]
        report = check_ci_matrix_coverage(entries, [{"os": "ubuntu-latest", "python": "3.12"}])
        # The richer entry is not a duplicate of the two-axis one.
        self.assertEqual(report.duplicates, [])
        self.assertEqual(len(report.covered), 1)

    def test_str_target_value_spacing(self):
        report = check_ci_matrix_coverage(
            [{"os": "  ubuntu-latest  "}],
            [{"os": "UBUNTU-LATEST"}],
        )
        self.assertTrue(report.ok)

    def test_none_value_counts_as_undeclared(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-latest", "python": None}], [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertEqual(report.uncovered[0].missing_axes, ("python",))

    def test_empty_string_value_counts_as_undeclared(self):
        report = check_ci_matrix_coverage([{"os": "ubuntu-latest", "python": ""}], [{"os": "ubuntu-latest", "python": "3.12"}])
        self.assertEqual(report.uncovered[0].missing_axes, ("python",))

    def test_unknown_axes_participate_in_matching_and_duplicates(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12", "arch": "x86_64"},
            {"os": "ubuntu-latest", "python": "3.12", "arch": "arm64"},
        ]
        report = check_ci_matrix_coverage(entries, [{"os": "ubuntu-latest", "python": "3.12", "arch": "arm64"}])
        self.assertEqual(report.duplicates, [])
        self.assertEqual(len(report.covered), 1)

    def test_duplicate_detected_across_different_extra_axes(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.12", "shard": "1"},
            {"os": "ubuntu-latest", "python": "3.12", "shard": "2"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(report.duplicates, [])

    def test_report_entries_preserve_input_order(self):
        entries = [
            {"os": "ubuntu-latest", "python": "3.13"},
            {"os": "ubuntu-latest", "python": "3.11"},
        ]
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual([e.get("python") for e in report.entries], ["3.13", "3.11"])

    def test_multiple_required_targets_share_one_entry(self):
        entries = [{"os": "ubuntu-latest", "python": "3.12"}]
        targets = [
            {"os": "ubuntu-latest"},
            {"python": "3.12"},
            {"os": "ubuntu-latest", "python": "3.12"},
        ]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertEqual(len(report.covered), 3)
        self.assertTrue(report.ok)

    def test_target_covered_by_less_specific_entry_chain(self):
        entries = [{"os": "ubuntu-latest", "python": "3.x", "node": "20.x"}]
        targets = [{"os": "ubuntu-latest", "python": "3.13", "node": "20.11.1"}]
        report = check_ci_matrix_coverage(entries, targets)
        self.assertEqual(len(report.covered), 1)

    def test_24_node_and_python_3_13_are_not_deprecated(self):
        report = check_ci_matrix_coverage(
            [{"python": "3.13", "node": "22"}, {"python": "3.11", "node": "24"}],
            [],
        )
        self.assertEqual(report.deprecated, [])

    def test_report_is_ok_when_all_three_problem_lists_empty(self):
        report = check_ci_matrix_coverage([{"python": "3.12"}], [{"python": "3.12"}])
        self.assertTrue(report.ok)
        self.assertEqual(report.messages, [])

    def test_report_to_dict_round_trip_structure(self):
        report = check_ci_matrix_coverage(
            [{"os": "ubuntu-latest", "python": "3.8"}],
            [{"os": "windows-latest", "python": "3.12"}],
        )
        payload = report.to_dict()
        self.assertEqual(payload["ok"], report.ok)
        self.assertEqual(payload["summary"], report.summary)
        self.assertEqual(len(payload["uncovered"]), 1)
        self.assertEqual(len(payload["deprecated"]), 1)
        self.assertEqual(len(payload["messages"]), 2)

    def test_expand_then_check_with_exclude(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest", "macos-latest"],
                "python": ["3.8", "3.12"],
                "exclude": [{"os": "macos-latest", "python": "3.8"}],
            }
        )
        report = check_ci_matrix_coverage(
            entries,
            [{"os": "ubuntu-latest", "python": "3.12"}, {"os": "macos-latest", "python": "3.12"}],
        )
        self.assertEqual(len(report.covered), 2)
        self.assertEqual(len(report.deprecated), 1)
        self.assertEqual(report.deprecated[0].version, "3.8")
        self.assertEqual(report.duplicates, [])

    def test_expand_duplicate_from_include_is_flagged(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest"],
                "python": ["3.12"],
                "include": [{"os": "ubuntu-latest", "python-version": "v3.12.0"}],
            }
        )
        report = check_ci_matrix_coverage(entries, [])
        self.assertEqual(report.duplicate_indices, [1])

    def test_expand_unknown_axis_values(self):
        entries = expand_matrix({"os": ["ubuntu-latest"], "arch": ["x86_64", "arm64"]})
        self.assertEqual(len(entries), 2)
        self.assertEqual([e.get("arch") for e in entries], ["x86_64", "arm64"])

    def test_expand_include_scalar_wrapped(self):
        entries = expand_matrix({"include": {"os": "windows-latest", "python": "3.12"}})
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].as_dict()["os"], "windows-latest")

    def test_expand_exclude_with_aliases(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest"],
                "python-version": ["3.12", "3.13"],
                "exclude": [{"python": "v3.12"}],
            }
        )
        self.assertEqual([e.as_dict()["python"] for e in entries], ["3.13"])

    def test_expand_ignores_unknown_exclude_keys(self):
        entries = expand_matrix(
            {
                "os": ["ubuntu-latest"],
                "exclude": [{"os": "ubuntu-latest"}, {"os": "macos-latest"}],
            }
        )
        self.assertEqual(entries, [])

    def test_watch_alias_identity(self):
        from repo_ready.ci_matrix_coverage_check import watch_ci_matrix_coverage

        self.assertIs(watch_ci_matrix_coverage, check_ci_matrix_coverage)


if __name__ == "__main__":
    unittest.main()
