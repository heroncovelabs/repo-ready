import hashlib
import itertools
import json
import unittest

from repo_ready.swarm_wave_serializer import (
    SwarmTaskSpec,
    SwarmWaveConflictError,
    SwarmWaveError,
    SwarmWaveManifest,
    serialize_wave_jsonl,
    validate_disjoint_wave,
)


def task(task_id, targets, *, wave=0, allowed=(), immutable=(), commands=("pytest -q",)):
    return SwarmTaskSpec(
        task_id=task_id,
        target_files=targets,
        verification_commands=commands,
        allowed_paths=allowed,
        immutable_paths=immutable,
        wave=wave,
    )


class TestSwarmTaskSpec(unittest.TestCase):
    def test_normalizes_and_sorts_paths(self) -> None:
        spec = task(
            "a",
            ["src/b.py", "./src//a.py", "src\\a.py"],
            allowed=["tests/", "docs"],
            immutable=["pyproject.toml", "./pyproject.toml"],
        )
        self.assertEqual(spec.target_files, ("src/a.py", "src/b.py"))
        self.assertEqual(spec.allowed_paths, ("docs", "tests"))
        self.assertEqual(spec.immutable_paths, ("pyproject.toml",))

    def test_write_scope_is_union_of_targets_and_allowed(self) -> None:
        spec = task("a", ["src/a.py"], allowed=["tests/test_a.py", "src/a.py"])
        self.assertEqual(spec.write_scope, ("src/a.py", "tests/test_a.py"))

    def test_verification_commands_keep_order(self) -> None:
        spec = task("a", ["a.py"], commands=["ruff check", "pytest -q", "ruff check"])
        self.assertEqual(spec.verification_commands, ("ruff check", "pytest -q", "ruff check"))

    def test_rejects_invalid_task_id(self) -> None:
        for task_id in ("", "   ", None, 3):
            with self.subTest(task_id=task_id), self.assertRaises(SwarmWaveError):
                task(task_id, ["a.py"])

    def test_rejects_invalid_wave(self) -> None:
        for wave in (-1, True, 1.0, "0"):
            with self.subTest(wave=wave), self.assertRaises(SwarmWaveError):
                task("a", ["a.py"], wave=wave)

    def test_rejects_empty_targets(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "target_files"):
            task("a", [])

    def test_rejects_string_instead_of_sequence(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "target_files"):
            task("a", "src/a.py")
        with self.assertRaisesRegex(SwarmWaveError, "verification_commands"):
            task("a", ["a.py"], commands="pytest")
        with self.assertRaisesRegex(SwarmWaveError, "allowed_paths"):
            task("a", ["a.py"], allowed=5)

    def test_rejects_bad_paths(self) -> None:
        for path in ("/etc/passwd", "../outside.py", "", "C:\\x.py", 7):
            with self.subTest(path=path), self.assertRaises(SwarmWaveError):
                task("a", [path])

    def test_rejects_missing_or_blank_commands(self) -> None:
        for commands in ((), ("",), ("pytest", "  "), ("pytest", 3)):
            with self.subTest(commands=commands), self.assertRaises(SwarmWaveError):
                task("a", ["a.py"], commands=commands)

    def test_rejects_write_scope_touching_immutable_paths(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "immutable"):
            task("a", ["tests/test_smoke.py"], immutable=["tests/test_smoke.py"])
        with self.assertRaisesRegex(SwarmWaveError, "immutable"):
            task("a", ["a.py"], allowed=["tests"], immutable=["tests/test_smoke.py"])

    def test_immutable_paths_outside_write_scope_are_fine(self) -> None:
        spec = task("a", ["src/a.py"], immutable=["tests/test_smoke.py", "pyproject.toml"])
        self.assertEqual(spec.immutable_paths, ("pyproject.toml", "tests/test_smoke.py"))


class TestValidateDisjointWave(unittest.TestCase):
    def test_returns_tasks_sorted_by_wave_then_id(self) -> None:
        tasks = [
            task("c", ["c.py"], wave=1),
            task("b", ["b.py"]),
            task("a", ["a.py"], wave=1),
        ]
        ordered = validate_disjoint_wave(tasks)
        self.assertEqual([(t.wave, t.task_id) for t in ordered], [(0, "b"), (1, "a"), (1, "c")])

    def test_accepts_generator_input(self) -> None:
        ordered = validate_disjoint_wave(task(name, [f"{name}.py"]) for name in "ba")
        self.assertEqual([t.task_id for t in ordered], ["a", "b"])

    def test_same_file_in_different_waves_is_allowed(self) -> None:
        ordered = validate_disjoint_wave(
            [task("a", ["src/x.py"], wave=0), task("b", ["src/x.py"], wave=1)]
        )
        self.assertEqual(len(ordered), 2)

    def test_rejects_shared_target_file_in_same_wave(self) -> None:
        with self.assertRaises(SwarmWaveConflictError) as ctx:
            validate_disjoint_wave([task("b", ["src/x.py"]), task("a", ["./src/x.py"])])
        self.assertEqual(len(ctx.exception.conflicts), 1)
        wave, collision = ctx.exception.conflicts[0]
        self.assertEqual(wave, 0)
        self.assertEqual((collision.packet_a, collision.packet_b), ("a", "b"))
        self.assertEqual(collision.kind, "identical")
        self.assertIn("wave 0: a:src/x.py <-> b:src/x.py", str(ctx.exception))

    def test_rejects_allowed_directory_covering_other_target(self) -> None:
        with self.assertRaises(SwarmWaveConflictError) as ctx:
            validate_disjoint_wave(
                [task("a", ["src/a.py"], allowed=["src"]), task("b", ["src/b.py"])]
            )
        kinds = {collision.kind for _, collision in ctx.exception.conflicts}
        self.assertEqual(kinds, {"prefix"})

    def test_rejects_glob_overlap(self) -> None:
        with self.assertRaises(SwarmWaveConflictError):
            validate_disjoint_wave(
                [task("a", ["src/a.py"], allowed=["src/*.py"]), task("b", ["src/b.py"])]
            )

    def test_reports_conflicts_from_every_wave(self) -> None:
        with self.assertRaises(SwarmWaveConflictError) as ctx:
            validate_disjoint_wave(
                [
                    task("a", ["x.py"], wave=2),
                    task("b", ["x.py"], wave=2),
                    task("c", ["y.py"], wave=0),
                    task("d", ["y.py"], wave=0),
                    task("e", ["x.py"], wave=1),
                ]
            )
        self.assertEqual([wave for wave, _ in ctx.exception.conflicts], [0, 2])

    def test_conflict_is_a_swarm_wave_error(self) -> None:
        self.assertTrue(issubclass(SwarmWaveConflictError, SwarmWaveError))
        self.assertTrue(issubclass(SwarmWaveError, ValueError))

    def test_rejects_duplicate_task_ids(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "duplicate task id"):
            validate_disjoint_wave([task("a", ["a.py"]), task("a", ["b.py"], wave=1)])

    def test_rejects_non_spec_items(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "expected SwarmTaskSpec"):
            validate_disjoint_wave([{"task_id": "a"}])

    def test_rejects_empty_plan(self) -> None:
        with self.assertRaisesRegex(SwarmWaveError, "at least one task"):
            validate_disjoint_wave([])


class TestSerializeWaveJsonl(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [
            task(
                "docs",
                ["docs/guide.md"],
                wave=1,
                commands=["mkdocs build", "pytest -q tests/test_docs.py"],
            ),
            task(
                "core",
                ["src/core.py"],
                allowed=["tests/test_core.py"],
                immutable=["pyproject.toml"],
            ),
            task("cli", ["src/cli.py"], immutable=["tests/test_smoke.py"]),
        ]

    def test_returns_manifest(self) -> None:
        manifest = serialize_wave_jsonl(self.tasks)
        self.assertIsInstance(manifest, SwarmWaveManifest)
        self.assertEqual(manifest.task_count, 3)

    def test_jsonl_is_canonical(self) -> None:
        manifest = serialize_wave_jsonl(self.tasks)
        lines = manifest.jsonl.splitlines()
        self.assertTrue(manifest.jsonl.endswith("\n"))
        self.assertEqual(len(lines), 3)
        self.assertEqual(
            lines[0],
            '{"allowed_paths":[],"immutable_paths":["tests/test_smoke.py"],'
            '"target_files":["src/cli.py"],"task_id":"cli",'
            '"verification_commands":["pytest -q"],"wave":0}',
        )
        records = [json.loads(line) for line in lines]
        self.assertEqual([(r["wave"], r["task_id"]) for r in records], [(0, "cli"), (0, "core"), (1, "docs")])
        self.assertEqual(records[1]["allowed_paths"], ["tests/test_core.py"])
        self.assertEqual(
            records[2]["verification_commands"], ["mkdocs build", "pytest -q tests/test_docs.py"]
        )
        for line in lines:
            self.assertEqual(
                line, json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"))
            )

    def test_digests_are_sha256_of_jsonl(self) -> None:
        manifest = serialize_wave_jsonl(self.tasks)
        self.assertEqual(manifest.digest, hashlib.sha256(manifest.jsonl.encode()).hexdigest())
        lines = manifest.jsonl.splitlines(keepends=True)
        expected_waves = (
            (0, hashlib.sha256("".join(lines[:2]).encode()).hexdigest()),
            (1, hashlib.sha256(lines[2].encode()).hexdigest()),
        )
        self.assertEqual(manifest.wave_digests, expected_waves)

    def test_output_independent_of_input_order(self) -> None:
        manifests = {serialize_wave_jsonl(order) for order in itertools.permutations(self.tasks)}
        self.assertEqual(len(manifests), 1)

    def test_equivalent_path_spellings_serialize_identically(self) -> None:
        a = serialize_wave_jsonl([task("a", ["src/a.py", "src/b.py"])])
        b = serialize_wave_jsonl([task("a", ["./src\\b.py", "src//a.py", "src/a.py"])])
        self.assertEqual(a, b)

    def test_any_change_alters_digest(self) -> None:
        base = serialize_wave_jsonl([task("a", ["a.py"])])
        variants = [
            task("b", ["a.py"]),
            task("a", ["b.py"]),
            task("a", ["a.py"], wave=1),
            task("a", ["a.py"], allowed=["docs"]),
            task("a", ["a.py"], immutable=["docs"]),
            task("a", ["a.py"], commands=["pytest"]),
        ]
        digests = {serialize_wave_jsonl([variant]).digest for variant in variants}
        self.assertNotIn(base.digest, digests)
        self.assertEqual(len(digests), len(variants))

    def test_unchanged_wave_keeps_its_digest(self) -> None:
        before = serialize_wave_jsonl(self.tasks)
        changed = list(self.tasks)
        changed[0] = task("docs", ["docs/other.md"], wave=1, commands=["mkdocs build"])
        after = serialize_wave_jsonl(changed)
        self.assertEqual(before.wave_digests[0], after.wave_digests[0])
        self.assertNotEqual(before.wave_digests[1], after.wave_digests[1])
        self.assertNotEqual(before.digest, after.digest)

    def test_non_ascii_is_written_as_utf8(self) -> None:
        manifest = serialize_wave_jsonl([task("ünï", ["docs/café.md"])])
        self.assertIn('"task_id":"ünï"', manifest.jsonl)
        self.assertEqual(
            manifest.digest, hashlib.sha256(manifest.jsonl.encode("utf-8")).hexdigest()
        )

    def test_manifest_to_dict(self) -> None:
        manifest = serialize_wave_jsonl(self.tasks)
        payload = manifest.to_dict()
        self.assertEqual(payload["digest"], manifest.digest)
        self.assertEqual(payload["task_count"], 3)
        self.assertEqual(list(payload["wave_digests"]), ["0", "1"])
        json.dumps(payload)

    def test_rejects_overlapping_plan(self) -> None:
        with self.assertRaises(SwarmWaveConflictError):
            serialize_wave_jsonl(self.tasks + [task("dup", ["src/core.py"])])


if __name__ == "__main__":
    unittest.main()
