import itertools
import json
import unittest

from repo_ready.swarm_utils_repair_lineage_walker import (
    RepairJob,
    RepairLineage,
    RepairLineageError,
    index_repair_jobs,
    trace_lineage,
    walk_repair_lineages,
)


def job(job_id, parent_id=None, wall_time_s=10.0, attempts=1):
    return RepairJob(job_id, parent_id, wall_time_s, attempts)


# A Graded job in a public repo repaired twice, with the first repair also
# spawning a sibling branch; plus an untouched Graded job in a private repo.
FIXTURE = (
    job("public-repo-graded", None, 120.0, 1),
    job("public-repo-repair-1", "public-repo-graded", 60.5, 2),
    job("public-repo-repair-2", "public-repo-repair-1", 30.25, 3),
    job("public-repo-repair-1b", "public-repo-repair-1", 5.0, 1),
    job("private-repo-graded", None, 45.0, 1),
)


class TestRepairJob(unittest.TestCase):
    def test_coerces_int_wall_time_to_float(self) -> None:
        record = job("a", wall_time_s=7)
        self.assertEqual(record.wall_time_s, 7.0)
        self.assertIsInstance(record.wall_time_s, float)

    def test_defaults_to_one_attempt(self) -> None:
        self.assertEqual(RepairJob("a", None, 1.0).attempts, 1)

    def test_rejects_invalid_job_id(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(RepairLineageError):
                job(bad)

    def test_rejects_invalid_parent_id(self) -> None:
        for bad in ("", "  ", 5):
            with self.subTest(bad=bad), self.assertRaises(RepairLineageError):
                job("a", parent_id=bad)

    def test_rejects_self_parent(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "repair itself"):
            job("a", parent_id="a")

    def test_rejects_invalid_wall_time(self) -> None:
        for bad in (-0.5, float("nan"), float("inf"), True, "10", None):
            with self.subTest(bad=bad), self.assertRaises(RepairLineageError):
                job("a", wall_time_s=bad)

    def test_accepts_zero_wall_time(self) -> None:
        self.assertEqual(job("a", wall_time_s=0).wall_time_s, 0.0)

    def test_rejects_invalid_attempts(self) -> None:
        for bad in (0, -1, 1.5, True, "2", None):
            with self.subTest(bad=bad), self.assertRaises(RepairLineageError):
                job("a", attempts=bad)


class TestIndexRepairJobs(unittest.TestCase):
    def test_indexes_by_job_id(self) -> None:
        index = index_repair_jobs(FIXTURE)
        self.assertEqual(sorted(index), sorted(record.job_id for record in FIXTURE))
        self.assertIs(index["public-repo-graded"], FIXTURE[0])

    def test_empty_input_gives_empty_index(self) -> None:
        self.assertEqual(index_repair_jobs([]), {})

    def test_rejects_non_job_items(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "expected RepairJob, got dict"):
            index_repair_jobs([{"job_id": "a"}])

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "duplicate job id: 'a'"):
            index_repair_jobs([job("a"), job("a", wall_time_s=1.0)])

    def test_rejects_unknown_parent(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "unknown parent 'missing'"):
            index_repair_jobs([job("a"), job("b", "missing")])

    def test_rejects_cycle(self) -> None:
        jobs = [job("a", "c"), job("b", "a"), job("c", "b"), job("root")]
        with self.assertRaisesRegex(RepairLineageError, "cycle: a -> c -> b -> a"):
            index_repair_jobs(jobs)

    def test_rejects_two_job_cycle_hanging_off_nothing(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "cycle"):
            index_repair_jobs([job("x", "y"), job("y", "x")])

    def test_accepts_generator_input(self) -> None:
        index = index_repair_jobs(record for record in FIXTURE)
        self.assertEqual(len(index), len(FIXTURE))


class TestTraceLineage(unittest.TestCase):
    def test_traces_parent_to_child_chain(self) -> None:
        lineage = trace_lineage(FIXTURE, "public-repo-repair-2")
        self.assertEqual(
            lineage.job_ids,
            ("public-repo-graded", "public-repo-repair-1", "public-repo-repair-2"),
        )
        self.assertEqual(lineage.wall_time_s, 210.75)
        self.assertEqual(lineage.attempts, 6)
        self.assertEqual(lineage.root_id, "public-repo-graded")
        self.assertEqual(lineage.leaf_id, "public-repo-repair-2")
        self.assertEqual(lineage.repair_count, 2)

    def test_traces_intermediate_job(self) -> None:
        lineage = trace_lineage(FIXTURE, "public-repo-repair-1")
        self.assertEqual(lineage.job_ids, ("public-repo-graded", "public-repo-repair-1"))
        self.assertEqual(lineage.wall_time_s, 180.5)
        self.assertEqual(lineage.attempts, 3)

    def test_traces_original_job(self) -> None:
        lineage = trace_lineage(FIXTURE, "private-repo-graded")
        self.assertEqual(lineage, RepairLineage(("private-repo-graded",), 45.0, 1))
        self.assertEqual(lineage.repair_count, 0)

    def test_rejects_unknown_job(self) -> None:
        with self.assertRaisesRegex(RepairLineageError, "unknown job id: 'nope'"):
            trace_lineage(FIXTURE, "nope")

    def test_validates_whole_input(self) -> None:
        with self.assertRaises(RepairLineageError):
            trace_lineage([job("a"), job("b", "missing")], "a")

    def test_wall_time_sum_is_exact(self) -> None:
        jobs = [job("j0", None, 0.1)] + [
            job(f"j{i}", f"j{i - 1}", 0.1) for i in range(1, 10)
        ]
        self.assertEqual(trace_lineage(jobs, "j9").wall_time_s, 1.0)


class TestWalkRepairLineages(unittest.TestCase):
    def test_one_lineage_per_leaf_sorted(self) -> None:
        lineages = walk_repair_lineages(FIXTURE)
        self.assertEqual(
            [lineage.job_ids for lineage in lineages],
            [
                ("private-repo-graded",),
                ("public-repo-graded", "public-repo-repair-1", "public-repo-repair-1b"),
                ("public-repo-graded", "public-repo-repair-1", "public-repo-repair-2"),
            ],
        )
        self.assertEqual(
            [(lineage.wall_time_s, lineage.attempts) for lineage in lineages],
            [(45.0, 1), (185.5, 4), (210.75, 6)],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(walk_repair_lineages([]), ())

    def test_independent_of_input_order(self) -> None:
        expected = walk_repair_lineages(FIXTURE)
        for order in itertools.permutations(FIXTURE):
            with self.subTest(order=[record.job_id for record in order]):
                self.assertEqual(walk_repair_lineages(order), expected)

    def test_rejects_invalid_lineage(self) -> None:
        with self.assertRaises(RepairLineageError):
            walk_repair_lineages([job("a", "b"), job("b", "a")])

    def test_to_dict_is_json_serializable(self) -> None:
        lineage = walk_repair_lineages(FIXTURE)[-1]
        payload = json.loads(json.dumps(lineage.to_dict(), sort_keys=True))
        self.assertEqual(
            payload,
            {
                "attempts": 6,
                "job_ids": [
                    "public-repo-graded",
                    "public-repo-repair-1",
                    "public-repo-repair-2",
                ],
                "leaf_id": "public-repo-repair-2",
                "repair_count": 2,
                "root_id": "public-repo-graded",
                "wall_time_s": 210.75,
            },
        )


if __name__ == "__main__":
    unittest.main()
