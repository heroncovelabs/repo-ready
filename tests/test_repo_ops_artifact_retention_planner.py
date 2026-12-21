import unittest

from repo_ready.repo_ops_artifact_retention_planner import (
    ArtifactRetentionError,
    BuildArtifact,
    RetentionPlan,
    RetentionPolicy,
    plan_artifact_retention,
)

NOW = 1_700_000_000
DAY = 86_400


def temp(name: str, age: int, repo: str = "svc", **kwargs: object) -> BuildArtifact:
    return BuildArtifact(name=name, repo=repo, kind="temporary", created_at=NOW - age, **kwargs)


def release(name: str, age: int, repo: str = "svc", **kwargs: object) -> BuildArtifact:
    return BuildArtifact(name=name, repo=repo, kind="release", created_at=NOW - age, **kwargs)


def reasons(plan: RetentionPlan) -> dict[str, str]:
    return {d.artifact.name: d.reason for d in plan.decisions}


class TestPlanning(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetentionPolicy(temporary_ttl_seconds=7 * DAY)

    def test_expired_temporary_selected_fresh_retained(self) -> None:
        plan = plan_artifact_retention(
            [temp("old", 8 * DAY), temp("new", DAY)], NOW, self.policy
        )
        self.assertEqual(plan.reclaimed_names, ("old",))
        self.assertEqual(reasons(plan), {"new": "fresh", "old": "expired"})

    def test_age_equal_to_ttl_is_not_expired(self) -> None:
        plan = plan_artifact_retention([temp("edge", 7 * DAY)], NOW, self.policy)
        self.assertEqual(plan.reclaimed_names, ())
        self.assertEqual(plan.decisions[0].age_seconds, 7 * DAY)

    def test_zero_ttl_expires_everything_older_than_now(self) -> None:
        policy = RetentionPolicy(temporary_ttl_seconds=0)
        plan = plan_artifact_retention([temp("a", 1), temp("b", 0)], NOW, policy)
        self.assertEqual(plan.reclaimed_names, ("a",))

    def test_pinned_temporary_is_retained(self) -> None:
        plan = plan_artifact_retention([temp("keep", 30 * DAY, pinned=True)], NOW, self.policy)
        self.assertEqual(plan.reclaimed_names, ())
        self.assertEqual(reasons(plan), {"keep": "pinned"})

    def test_releases_are_never_deleted_and_latest_is_marked(self) -> None:
        plan = plan_artifact_retention(
            [release("v1", 90 * DAY), release("v2", 30 * DAY), release("v3", 10 * DAY)],
            NOW,
            self.policy,
        )
        self.assertEqual(plan.reclaimed_names, ())
        self.assertEqual(
            reasons(plan), {"v1": "release", "v2": "release", "v3": "latest-release"}
        )

    def test_keep_latest_releases_counts_per_repo(self) -> None:
        policy = RetentionPolicy(temporary_ttl_seconds=DAY, keep_latest_releases=2)
        plan = plan_artifact_retention(
            [
                release("v1", 30, repo="a"),
                release("v2", 20, repo="a"),
                release("v3", 10, repo="a"),
                release("v1", 50, repo="b"),
            ],
            NOW,
            policy,
        )
        result = {(d.artifact.repo, d.artifact.name): d.reason for d in plan.decisions}
        self.assertEqual(
            result,
            {
                ("a", "v1"): "release",
                ("a", "v2"): "latest-release",
                ("a", "v3"): "latest-release",
                ("b", "v1"): "latest-release",
            },
        )

    def test_latest_release_tie_breaks_on_name(self) -> None:
        plan = plan_artifact_retention(
            [release("v1.0.0", DAY), release("v1.0.1", DAY)], NOW, self.policy
        )
        self.assertEqual(reasons(plan), {"v1.0.0": "release", "v1.0.1": "latest-release"})

    def test_pinned_release_reports_pinned(self) -> None:
        plan = plan_artifact_retention(
            [release("v1", 90 * DAY, pinned=True), release("v2", DAY)], NOW, self.policy
        )
        self.assertEqual(reasons(plan), {"v1": "pinned", "v2": "latest-release"})

    def test_same_name_allowed_across_repos(self) -> None:
        plan = plan_artifact_retention(
            [temp("build", 8 * DAY, repo="a"), temp("build", DAY, repo="b")],
            NOW,
            self.policy,
        )
        self.assertEqual([a.repo for a in plan.to_delete], ["a"])
        self.assertEqual([a.repo for a in plan.to_retain], ["b"])

    def test_output_is_independent_of_input_order(self) -> None:
        artifacts = [
            temp("z", 9 * DAY, repo="b"),
            release("v1", DAY, repo="a"),
            temp("a", 2 * DAY, repo="b"),
            temp("m", 8 * DAY, repo="a"),
        ]
        forward = plan_artifact_retention(artifacts, NOW, self.policy)
        backward = plan_artifact_retention(list(reversed(artifacts)), NOW, self.policy)
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(d.artifact.repo, d.artifact.name) for d in forward.decisions],
            [("a", "m"), ("a", "v1"), ("b", "a"), ("b", "z")],
        )

    def test_empty_input(self) -> None:
        plan = plan_artifact_retention([], NOW, self.policy)
        self.assertEqual(plan.decisions, ())
        self.assertEqual(plan.to_dict()["delete_count"], 0)

    def test_accepts_generator(self) -> None:
        plan = plan_artifact_retention((a for a in [temp("x", 8 * DAY)]), NOW, self.policy)
        self.assertEqual(plan.reclaimed_names, ("x",))


class TestOutputs(unittest.TestCase):
    def setUp(self) -> None:
        policy = RetentionPolicy(temporary_ttl_seconds=DAY)
        self.plan = plan_artifact_retention(
            [
                temp("nightly", 2 * DAY, visibility="private repo"),
                release("v2", 3 * DAY),
            ],
            NOW,
            policy,
        )

    def test_to_dict(self) -> None:
        data = self.plan.to_dict()
        self.assertEqual(data["delete_count"], 1)
        self.assertEqual(data["retain_count"], 1)
        self.assertEqual(data["now"], NOW)
        self.assertEqual(
            data["decisions"][0],
            {
                "age_seconds": 2 * DAY,
                "created_at": NOW - 2 * DAY,
                "delete": True,
                "kind": "temporary",
                "name": "nightly",
                "pinned": False,
                "reason": "expired",
                "repo": "svc",
                "visibility": "private repo",
            },
        )

    def test_render_text(self) -> None:
        self.assertEqual(
            self.plan.render_text(),
            "\n".join(
                [
                    "Artifact retention plan: 1 to delete, 1 to retain.",
                    "public repo: 0 of 1 selected for cleanup",
                    "private repo: 1 of 1 selected for cleanup",
                    "  DELETE svc/nightly (expired, age 172800s)",
                    "  KEEP svc/v2 (latest-release, age 259200s)",
                    "-- The Ormas team",
                ]
            ),
        )


class TestValidation(unittest.TestCase):
    def test_invalid_artifact_fields(self) -> None:
        bad = [
            {"name": ""},
            {"name": "  "},
            {"repo": ""},
            {"kind": "nightly"},
            {"created_at": -1},
            {"created_at": 1.5},
            {"created_at": True},
            {"pinned": "yes"},
            {"visibility": "internal"},
        ]
        base = {"name": "a", "repo": "svc", "kind": "temporary", "created_at": 0}
        for override in bad:
            with self.subTest(override=override):
                with self.assertRaises(ArtifactRetentionError):
                    BuildArtifact(**{**base, **override})

    def test_invalid_policy(self) -> None:
        for kwargs in (
            {"temporary_ttl_seconds": -1},
            {"temporary_ttl_seconds": "7d"},
            {"temporary_ttl_seconds": False},
            {"temporary_ttl_seconds": 1, "keep_latest_releases": 0},
            {"temporary_ttl_seconds": 1, "keep_latest_releases": 1.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ArtifactRetentionError):
                    RetentionPolicy(**kwargs)

    def test_invalid_plan_inputs(self) -> None:
        policy = RetentionPolicy(temporary_ttl_seconds=DAY)
        cases = [
            ([], -1, policy),
            ([], "now", policy),
            ([], NOW, {"temporary_ttl_seconds": DAY}),
            ("artifact", NOW, policy),
            (None, NOW, policy),
            ([{"name": "a"}], NOW, policy),
            ([temp("a", 1), temp("a", 2)], NOW, policy),
            ([temp("future", -1)], NOW, policy),
        ]
        for artifacts, now, pol in cases:
            with self.subTest(artifacts=artifacts, now=now):
                with self.assertRaises(ArtifactRetentionError):
                    plan_artifact_retention(artifacts, now, pol)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ArtifactRetentionError, ValueError))


if __name__ == "__main__":
    unittest.main()
