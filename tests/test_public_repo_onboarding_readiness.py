import unittest

from repo_ready.public_repo_onboarding_readiness import (
    FACT_NAMES,
    LEVELS,
    MAX_SCORE,
    MISSING,
    PARTIAL,
    POINTS_PER_FACT,
    READY,
    ReadinessGrade,
    RepoFacts,
    grade_readiness,
    grade_repositories,
    level_for_score,
)


def make(name: str = "acme/widget", **overrides: bool) -> RepoFacts:
    """Build RepoFacts with every fact present unless overridden."""
    values = {
        "has_readme": True,
        "has_license": True,
        "has_contributing": True,
        "has_ci": True,
        "has_tests": True,
    }
    values.update(overrides)
    return RepoFacts(name, **values)


def with_present_count(count: int, name: str = "acme/widget") -> RepoFacts:
    """Build RepoFacts where the first ``count`` facts are present."""
    flags = {fact: index < count for index, fact in enumerate(FACT_NAMES)}
    return RepoFacts(name, **flags)


class ConstantsTest(unittest.TestCase):
    def test_points_and_max_score(self) -> None:
        self.assertEqual(POINTS_PER_FACT, 20)
        self.assertEqual(MAX_SCORE, 100)
        self.assertEqual(MAX_SCORE, POINTS_PER_FACT * len(FACT_NAMES))

    def test_fact_names(self) -> None:
        self.assertEqual(
            FACT_NAMES,
            ("has_readme", "has_license", "has_contributing", "has_ci", "has_tests"),
        )

    def test_levels(self) -> None:
        self.assertEqual(LEVELS, ("ready", "partial", "missing"))
        self.assertEqual((READY, PARTIAL, MISSING), ("ready", "partial", "missing"))


class RepoFactsTest(unittest.TestCase):
    def test_fields_are_kept_as_given(self) -> None:
        facts = RepoFacts("acme/widget", True, False, True, False, True)
        self.assertEqual(facts.name, "acme/widget")
        self.assertEqual(facts.has_readme, True)
        self.assertEqual(facts.has_license, False)
        self.assertEqual(facts.has_contributing, True)
        self.assertEqual(facts.has_ci, False)
        self.assertEqual(facts.has_tests, True)

    def test_name_is_not_stripped(self) -> None:
        self.assertEqual(RepoFacts(" acme/widget ", True, True, True, True, True).name, " acme/widget ")

    def test_is_frozen(self) -> None:
        facts = make()
        with self.assertRaises(AttributeError):
            facts.has_ci = False  # type: ignore[misc]

    def test_rejects_non_string_name(self) -> None:
        for name in (None, 1, b"acme/widget", ["acme"]):
            with self.subTest(name=name), self.assertRaises(TypeError):
                RepoFacts(name, True, True, True, True, True)  # type: ignore[arg-type]

    def test_rejects_blank_name(self) -> None:
        for name in ("", "   ", "\t\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                RepoFacts(name, True, True, True, True, True)

    def test_rejects_non_bool_flags(self) -> None:
        for field in FACT_NAMES:
            for value in (1, 0, "true", None):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(TypeError):
                        make(**{field: value})

    def test_present_count_and_missing_facts(self) -> None:
        self.assertEqual(make().present_count(), 5)
        self.assertEqual(make().missing_facts(), ())
        bare = RepoFacts("acme/bare", False, False, False, False, False)
        self.assertEqual(bare.present_count(), 0)
        self.assertEqual(bare.missing_facts(), tuple(sorted(FACT_NAMES)))
        partial = RepoFacts("acme/x", False, True, False, True, False)
        self.assertEqual(partial.present_count(), 2)
        self.assertEqual(partial.missing_facts(), ("has_contributing", "has_readme", "has_tests"))


class LevelBoundaryTest(unittest.TestCase):
    def test_ready_threshold_79_80(self) -> None:
        self.assertEqual(level_for_score(79), PARTIAL)
        self.assertEqual(level_for_score(80), READY)

    def test_partial_threshold_39_40(self) -> None:
        self.assertEqual(level_for_score(39), MISSING)
        self.assertEqual(level_for_score(40), PARTIAL)

    def test_below_and_above_thresholds(self) -> None:
        self.assertEqual(level_for_score(0), MISSING)
        self.assertEqual(level_for_score(38), MISSING)
        self.assertEqual(level_for_score(41), PARTIAL)
        self.assertEqual(level_for_score(78), PARTIAL)
        self.assertEqual(level_for_score(81), READY)
        self.assertEqual(level_for_score(100), READY)

    def test_rejects_non_int_scores(self) -> None:
        for score in (40.0, "40", None, [40]):
            with self.subTest(score=score), self.assertRaises(TypeError):
                level_for_score(score)  # type: ignore[arg-type]
        for score in (True, False):
            with self.subTest(score=score), self.assertRaises(TypeError):
                level_for_score(score)  # type: ignore[arg-type]


class GradeReadinessScoringTest(unittest.TestCase):
    def test_all_facts_present(self) -> None:
        grade = grade_readiness(make("acme/widget"))
        self.assertIsInstance(grade, ReadinessGrade)
        self.assertEqual(grade.name, "acme/widget")
        self.assertEqual(grade.score, 100)
        self.assertEqual(grade.level, READY)
        self.assertEqual(grade.missing, [])

    def test_no_facts_present(self) -> None:
        grade = grade_readiness(RepoFacts("acme/bare", False, False, False, False, False))
        self.assertEqual(grade.score, 0)
        self.assertEqual(grade.level, MISSING)
        self.assertEqual(grade.missing, sorted(FACT_NAMES))

    def test_each_present_fact_is_worth_20_points(self) -> None:
        for count in range(len(FACT_NAMES) + 1):
            with self.subTest(count=count):
                grade = grade_readiness(with_present_count(count))
                self.assertEqual(grade.score, 20 * count)

    def test_flags_are_independent(self) -> None:
        baseline = grade_readiness(make())
        for index, missing_fact in enumerate(FACT_NAMES):
            with self.subTest(missing_fact=missing_fact):
                # Keep the remaining flags in place so only one fact flips.
                flags = dict.fromkeys(FACT_NAMES, True)
                flags[missing_fact] = False
                grade = grade_readiness(RepoFacts("acme/partial", **flags))
                self.assertEqual(grade.score, baseline.score - POINTS_PER_FACT)
                self.assertEqual(grade.missing, [missing_fact])

    def test_three_present_is_partial(self) -> None:
        grade = grade_readiness(with_present_count(3))
        self.assertEqual(grade.score, 60)
        self.assertEqual(grade.level, PARTIAL)

    def test_two_present_is_partial(self) -> None:
        grade = grade_readiness(with_present_count(2))
        self.assertEqual(grade.score, 40)
        self.assertEqual(grade.level, PARTIAL)

    def test_one_present_is_missing(self) -> None:
        grade = grade_readiness(with_present_count(1))
        self.assertEqual(grade.score, 20)
        self.assertEqual(grade.level, MISSING)

    def test_four_present_is_ready(self) -> None:
        grade = grade_readiness(with_present_count(4))
        self.assertEqual(grade.score, 80)
        self.assertEqual(grade.level, READY)

    def test_grade_boundaries_reachable_from_facts(self) -> None:
        # 2 present -> 40 (partial), 3 present -> 60 (partial),
        # 4 present -> 80 (ready); the adjacent multiples of 20 are 20 and 60
        # for the partial boundary and 60 and 100 for the ready boundary.
        levels = {count: grade_readiness(with_present_count(count)).level for count in range(6)}
        self.assertEqual(
            levels,
            {
                0: MISSING,
                1: MISSING,
                2: PARTIAL,
                3: PARTIAL,
                4: READY,
                5: READY,
            },
        )

    def test_grade_is_frozen(self) -> None:
        grade = grade_readiness(make())
        with self.assertRaises(AttributeError):
            grade.score = 0  # type: ignore[misc]

    def test_missing_list_is_not_shared_between_grades(self) -> None:
        facts = RepoFacts("acme/x", False, True, True, True, True)
        first = grade_readiness(facts)
        second = grade_readiness(facts)
        first.missing.append("mutated")
        self.assertEqual(second.missing, ["has_readme"])
        self.assertEqual(grade_readiness(facts).missing, ["has_readme"])

    def test_rejects_non_repo_facts(self) -> None:
        for value in (None, {}, "acme/widget", ("acme", True, True, True, True, True)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                grade_readiness(value)  # type: ignore[arg-type]

    def test_to_dict(self) -> None:
        grade = grade_readiness(RepoFacts("acme/x", False, True, True, True, False))
        self.assertEqual(
            grade.to_dict(),
            {
                "name": "acme/x",
                "score": 60,
                "level": "partial",
                "missing": ["has_readme", "has_tests"],
            },
        )
        self.assertEqual(grade.to_dict()["missing"], list(grade.missing))


class MissingOrderingTest(unittest.TestCase):
    def test_missing_items_are_sorted_alphabetically(self) -> None:
        grade = grade_readiness(RepoFacts("acme/x", False, False, False, False, False))
        self.assertEqual(grade.missing, sorted(grade.missing))
        self.assertEqual(
            grade.missing,
            ["has_ci", "has_contributing", "has_license", "has_readme", "has_tests"],
        )

    def test_missing_order_is_independent_of_flag_order(self) -> None:
        # Declare the same set of absent facts in opposite orders.
        grades = [
            grade_readiness(RepoFacts("acme/a", has_readme=False, has_license=True,
                                      has_contributing=False, has_ci=True, has_tests=False)),
            grade_readiness(RepoFacts("acme/b", has_tests=False, has_ci=True,
                                      has_contributing=False, has_license=True, has_readme=False)),
        ]
        for grade in grades:
            self.assertEqual(grade.missing, ["has_contributing", "has_readme", "has_tests"])

    def test_single_missing_item(self) -> None:
        for field in FACT_NAMES:
            with self.subTest(field=field):
                flags = dict.fromkeys(FACT_NAMES, True)
                flags[field] = False
                grade = grade_readiness(RepoFacts("acme/x", **flags))
                self.assertEqual(grade.missing, [field])
                self.assertEqual(grade.score, 80)
                self.assertEqual(grade.level, READY)

    def test_ready_repository_with_one_missing_item(self) -> None:
        # 4 of 5 facts present is 80 points, which is still "ready".
        grade = grade_readiness(with_present_count(4))
        self.assertEqual(grade.score, 80)
        self.assertEqual(grade.level, READY)
        self.assertEqual(grade.missing, ["has_tests"])

    def test_grades_are_deterministic(self) -> None:
        facts = RepoFacts("acme/x", True, False, True, False, True)
        results = [grade_readiness(facts) for _ in range(5)]
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(results[0].to_dict(), results[-1].to_dict())


class GradeRepositoriesTest(unittest.TestCase):
    def test_grades_are_sorted_by_name(self) -> None:
        facts = [
            make("zeta/repo"),
            make("Alpha/repo"),
            make("alpha/repo"),
            make("acme/zebra"),
            make("acme/apple"),
            make("beta/repo"),
        ]
        grades = grade_repositories(facts)
        self.assertEqual(
            [grade.name for grade in grades],
            [
                "Alpha/repo",
                "acme/apple",
                "acme/zebra",
                "alpha/repo",
                "beta/repo",
                "zeta/repo",
            ],
        )

    def test_sorting_is_independent_of_input_order(self) -> None:
        facts = [make("c"), make("a"), make("b"), make("d")]
        forward = grade_repositories(facts)
        backward = grade_repositories(reversed(facts))
        self.assertEqual(forward, backward)
        self.assertEqual([grade.name for grade in forward], ["a", "b", "c", "d"])

    def test_sorting_is_stable_and_does_not_reorder_by_score(self) -> None:
        facts = [
            with_present_count(0, "beta"),
            with_present_count(5, "alpha"),
            with_present_count(2, "gamma"),
            with_present_count(4, "delta"),
        ]
        grades = grade_repositories(facts)
        self.assertEqual([grade.name for grade in grades], ["alpha", "beta", "delta", "gamma"])
        by_name = {grade.name: grade for grade in grades}
        self.assertEqual(by_name["alpha"].score, 100)
        self.assertEqual(by_name["beta"].score, 0)
        self.assertEqual(by_name["delta"].score, 80)
        self.assertEqual(by_name["gamma"].score, 40)
        self.assertEqual(by_name["beta"].level, MISSING)
        self.assertEqual(by_name["gamma"].level, PARTIAL)
        self.assertEqual(by_name["delta"].level, READY)

    def test_empty_input(self) -> None:
        self.assertEqual(grade_repositories([]), [])
        self.assertEqual(grade_repositories(iter(())), [])

    def test_accepts_any_iterable_once(self) -> None:
        facts = [make("b"), make("a")]
        grades = grade_repositories(item for item in facts)
        self.assertEqual([grade.name for grade in grades], ["a", "b"])

    def test_each_grade_matches_individual_grade(self) -> None:
        facts = [
            RepoFacts("one", True, False, True, False, True),
            RepoFacts("two", False, False, False, False, False),
            RepoFacts("three", True, True, True, True, True),
        ]
        grades = {grade.name: grade for grade in grade_repositories(facts)}
        for item in facts:
            self.assertEqual(grades[item.name], grade_readiness(item))

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate repository name"):
            grade_repositories([make("acme/same"), make("acme/same")])

    def test_rejects_non_repo_facts_items(self) -> None:
        for bad in (None, "acme/widget", {"name": "acme/widget"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                grade_repositories([make("acme/ok"), bad])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            grade_repositories(None)  # type: ignore[arg-type]

    def test_is_deterministic(self) -> None:
        facts = [make("b"), make("a"), make("c")]
        self.assertEqual(grade_repositories(facts), grade_repositories(facts))


if __name__ == "__main__":
    unittest.main()
