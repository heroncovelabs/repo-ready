import dataclasses
import textwrap
import unittest

from repo_ready.async_lock_leak_ast_scanner import (
    PARSE_ERROR,
    UNGUARDED_ACQUIRE,
    LockLeakFinding,
    scan_lock_leaks,
)


def scan(source: str, path: str = "mod.py") -> list[LockLeakFinding]:
    return scan_lock_leaks({path: textwrap.dedent(source)})


def receivers(findings: list[LockLeakFinding]) -> list[tuple[str, int]]:
    return [(f.receiver, f.line) for f in findings]


class TestUnguardedAcquire(unittest.TestCase):
    def test_bare_acquire_is_flagged_with_exact_span(self) -> None:
        findings = scan(
            """\
            def work(lock):
                lock.acquire()
                do_work()
                lock.release()
            """
        )
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule_id, UNGUARDED_ACQUIRE)
        self.assertEqual(finding.receiver, "lock")
        self.assertEqual(
            (finding.line, finding.column, finding.end_line, finding.end_column),
            (2, 5, 2, 19),
        )
        self.assertIn("lock.release()", finding.message)

    def test_awaited_semaphore_acquire_is_flagged(self) -> None:
        findings = scan(
            """\
            async def fetch(sem):
                await sem.acquire()
                return await download()
            """
        )
        self.assertEqual(receivers(findings), [("sem", 2)])

    def test_try_except_without_finally_is_flagged(self) -> None:
        findings = scan(
            """\
            def work(lock):
                lock.acquire()
                try:
                    do_work()
                except Exception:
                    lock.release()
                    raise
            """
        )
        self.assertEqual(receivers(findings), [("lock", 2)])

    def test_finally_releasing_other_receiver_is_flagged(self) -> None:
        findings = scan(
            """\
            def work(a, b):
                a.acquire()
                try:
                    do_work()
                finally:
                    b.release()
            """
        )
        self.assertEqual(receivers(findings), [("a", 2)])

    def test_try_finally_not_immediately_after_is_flagged(self) -> None:
        findings = scan(
            """\
            def work(lock):
                lock.acquire()
                prepare()
                try:
                    do_work()
                finally:
                    lock.release()
            """
        )
        self.assertEqual(receivers(findings), [("lock", 2)])

    def test_attribute_receivers_must_match_exactly(self) -> None:
        findings = scan(
            """\
            class Worker:
                def run(self):
                    self._lock.acquire()
                    try:
                        pass
                    finally:
                        self._other.release()
            """
        )
        self.assertEqual(receivers(findings), [("self._lock", 3)])

    def test_module_level_and_lambda_acquires_are_flagged(self) -> None:
        findings = scan(
            """\
            LOCK.acquire()
            grab = lambda: LOCK.acquire()
            """
        )
        self.assertEqual(receivers(findings), [("LOCK", 1), ("LOCK", 2)])

    def test_enclosing_finally_does_not_cross_function_scope(self) -> None:
        findings = scan(
            """\
            def outer(lock):
                try:
                    def inner():
                        lock.acquire()
                    inner()
                finally:
                    lock.release()
            """
        )
        self.assertEqual(receivers(findings), [("lock", 4)])

    def test_acquire_in_except_handler_of_releasing_try_is_flagged(
        self,
    ) -> None:
        findings = scan(
            """\
            def work(lock):
                try:
                    pass
                except Exception:
                    lock.acquire()
                finally:
                    lock.release()
            """
        )
        self.assertEqual(receivers(findings), [("lock", 5)])


class TestGuardedAcquire(unittest.TestCase):
    def test_acquire_followed_by_try_finally_is_clean(self) -> None:
        source = """\
            def work(lock):
                lock.acquire()
                try:
                    do_work()
                finally:
                    lock.release()
            """
        self.assertEqual(scan(source), [])

    def test_async_semaphore_with_try_finally_is_clean(self) -> None:
        source = """\
            async def fetch(self):
                await self.sem.acquire()
                try:
                    return await download()
                finally:
                    self.sem.release()
            """
        self.assertEqual(scan(source), [])

    def test_acquire_inside_releasing_try_body_is_clean(self) -> None:
        source = """\
            def work(lock):
                try:
                    if ready():
                        lock.acquire()
                    do_work()
                finally:
                    lock.release()
            """
        self.assertEqual(scan(source), [])

    def test_conditional_acquire_with_try_as_first_body_statement(
        self,
    ) -> None:
        source = """\
            def work(lock):
                if lock.acquire(blocking=False):
                    try:
                        do_work()
                    finally:
                        lock.release()
            """
        self.assertEqual(scan(source), [])

    def test_assigned_acquire_result_followed_by_try_finally(self) -> None:
        source = """\
            def work(lock):
                ok = lock.acquire(timeout=1)
                try:
                    do_work(ok)
                finally:
                    lock.release()
            """
        self.assertEqual(scan(source), [])

    def test_try_star_finally_is_recognised(self) -> None:
        source = """\
            def work(lock):
                lock.acquire()
                try:
                    do_work()
                except* ValueError:
                    pass
                finally:
                    lock.release()
            """
        self.assertEqual(scan(source), [])

    def test_with_statements_are_never_flagged(self) -> None:
        source = """\
            async def work(lock, sem):
                with lock:
                    pass
                async with sem:
                    pass
            """
        self.assertEqual(scan(source), [])

    def test_lock_wrapper_methods_are_skipped(self) -> None:
        source = """\
            class Guard:
                def __enter__(self):
                    self._lock.acquire()
                    return self

                async def __aenter__(self):
                    await self._sem.acquire()

                def acquire(self):
                    return self._lock.acquire()
            """
        self.assertEqual(scan(source), [])

    def test_acquire_attribute_reference_is_not_a_call(self) -> None:
        self.assertEqual(scan("grab = lock.acquire\n"), [])


class TestNestingAndOrdering(unittest.TestCase):
    def test_acquires_in_nested_blocks_are_visited(self) -> None:
        findings = scan(
            """\
            def work(lock, items):
                for item in items:
                    while item:
                        with ctx():
                            lock.acquire()
                match items:
                    case []:
                        lock.acquire()
            """
        )
        self.assertEqual(receivers(findings), [("lock", 5), ("lock", 8)])

    def test_output_is_sorted_by_path_then_position(self) -> None:
        findings = scan_lock_leaks(
            {
                "b.py": "x.acquire()\n",
                "a.py": "y.acquire(); z.acquire()\n",
            }
        )
        self.assertEqual(
            [(f.path, f.receiver, f.column) for f in findings],
            [("a.py", "y", 1), ("a.py", "z", 14), ("b.py", "x", 1)],
        )

    def test_results_are_deterministic(self) -> None:
        sources = {"m.py": "a.acquire()\nb.acquire()\n", "n.py": "c.acquire()\n"}
        self.assertEqual(scan_lock_leaks(sources), scan_lock_leaks(sources))

    def test_columns_count_characters_not_bytes(self) -> None:
        findings = scan('s = "é"; lock.acquire()\n')
        self.assertEqual(
            (findings[0].column, findings[0].end_column), (10, 24)
        )

    def test_findings_are_frozen(self) -> None:
        finding = scan("lock.acquire()\n")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.line = 9  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_empty_inputs_yield_nothing(self) -> None:
        self.assertEqual(scan_lock_leaks({}), [])
        self.assertEqual(scan(""), [])

    def test_syntax_error_yields_parse_error_finding(self) -> None:
        findings = scan("def broken(:\n    lock.acquire()\n", path="bad.py")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_id, PARSE_ERROR)
        self.assertEqual(findings[0].path, "bad.py")
        self.assertEqual(findings[0].line, 1)
        self.assertIn("could not parse source", findings[0].message)

    def test_null_byte_yields_parse_error_finding(self) -> None:
        findings = scan_lock_leaks({"nul.py": "x = 1\x00\n"})
        self.assertEqual([f.rule_id for f in findings], [PARSE_ERROR])

    def test_parse_error_does_not_abort_other_files(self) -> None:
        findings = scan_lock_leaks(
            {"bad.py": "(\n", "good.py": "lock.acquire()\n"}
        )
        self.assertEqual(
            [(f.path, f.rule_id) for f in findings],
            [("bad.py", PARSE_ERROR), ("good.py", UNGUARDED_ACQUIRE)],
        )

    def test_non_mapping_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan_lock_leaks(["lock.acquire()"])  # type: ignore[arg-type]

    def test_non_string_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan_lock_leaks({1: "pass\n"})  # type: ignore[dict-item]

    def test_non_string_source_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan_lock_leaks({"m.py": b"pass\n"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
