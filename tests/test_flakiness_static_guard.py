"""Unit tests for repo_ready.flakiness_static_guard.

The guard is a pure static analysis over an in-memory test inventory, so
every case is expressed as a record mapping; nothing touches the disk, the
clock or the network.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import textwrap
import unittest

from repo_ready.flakiness_static_guard import (
    CATEGORIES,
    CLOCK,
    FIXTURE_OBJECTS,
    HIGH,
    MEDIUM,
    NETWORK,
    RANDOM,
    RULES,
    SEVERITIES,
    SHARED_STATE,
    SHARED_STATE_NAMES,
    WAIT,
    FlakinessFinding,
    guardTestFlakiness,
)


def source(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def rules(findings: list[FlakinessFinding]) -> list[str]:
    return [finding.rule for finding in findings]


def categories(findings: list[FlakinessFinding]) -> list[str]:
    return [finding.category for finding in findings]


def guard(text: str, **record: object) -> list[FlakinessFinding]:
    return guardTestFlakiness([{"id": "tests/test_x.py::test_x", "source": source(text), **record}])


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self) -> None:
        import repo_ready.flakiness_static_guard as module

        self.assertEqual(
            set(module.__all__),
            {
                "CATEGORIES",
                "FIXTURE_OBJECTS",
                "FlakinessFinding",
                "RULES",
                "SHARED_STATE_NAMES",
                "SEVERITIES",
                "guardTestFlakiness",
            },
        )

    def test_signature_takes_records(self) -> None:
        params = list(inspect.signature(guardTestFlakiness).parameters)
        self.assertEqual(params, ["records"])

    def test_constants(self) -> None:
        self.assertEqual(CATEGORIES, ("wait", "random", "network", "clock", "shared_state"))
        self.assertEqual(SEVERITIES, ("high", "medium"))
        self.assertEqual(
            RULES,
            (
                "implicit-wait",
                "polling-loop",
                "random-source",
                "unseeded-random",
                "network-call",
                "network-address",
                "clock-read",
                "shared-state",
                "shared-mutation",
                "fixture-mutation",
            ),
        )
        self.assertIn("os.environ", SHARED_STATE_NAMES)
        self.assertIn("state", FIXTURE_OBJECTS)

    def test_finding_dataclass_fields(self) -> None:
        names = {field.name for field in dataclasses.fields(FlakinessFinding)}
        self.assertEqual(
            names,
            {
                "test_id",
                "category",
                "rule",
                "severity",
                "message",
                "line",
                "evidence",
                "file",
                "suggested_fix",
            },
        )

    def test_finding_is_frozen(self) -> None:
        (finding,) = guard("def test_x():\n    time.sleep(1)\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.rule = "polling-loop"  # type: ignore[misc]

    def test_to_dict_is_json_ready(self) -> None:
        (finding,) = guard("def test_x():\n    time.sleep(1)\n", file="tests/test_x.py")
        payload = finding.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(payload["test_id"], "tests/test_x.py::test_x")
        self.assertEqual(payload["category"], WAIT)
        self.assertEqual(payload["rule"], "implicit-wait")
        self.assertEqual(payload["severity"], HIGH)
        self.assertEqual(payload["line"], 2)
        self.assertEqual(payload["file"], "tests/test_x.py")
        self.assertEqual(payload["evidence"], ["time.sleep(1)"])
        self.assertTrue(payload["message"].endswith(payload["suggested_fix"] + "."))


class TestInventoryHandling(unittest.TestCase):
    def test_empty_inventory_is_clean(self) -> None:
        self.assertEqual(guardTestFlakiness([]), [])
        self.assertEqual(guardTestFlakiness(iter([])), [])

    def test_clean_test_has_no_findings(self) -> None:
        findings = guard(
            """
            def test_add():
                assert add(1, 2) == 3
            """
        )
        self.assertEqual(findings, [])

    def test_id_key_aliases(self) -> None:
        for key in ("id", "name", "test", "test_id"):
            with self.subTest(key=key):
                findings = guardTestFlakiness(
                    [{key: "t::x", "source": "time.sleep(1)"}]
                )
                self.assertEqual(findings[0].test_id, "t::x")

    def test_id_is_stripped(self) -> None:
        findings = guardTestFlakiness([{"id": "  t::x  ", "source": "time.sleep(1)"}])
        self.assertEqual(findings[0].test_id, "t::x")

    def test_source_key_aliases(self) -> None:
        for key in ("source", "code", "body", "text"):
            with self.subTest(key=key):
                findings = guardTestFlakiness([{"id": "t::x", key: "time.sleep(1)"}])
                self.assertEqual(rules(findings), ["implicit-wait"])

    def test_source_accepts_line_sequence(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": ["def test_x():", "    time.sleep(1)"]}]
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("implicit-wait", 2)])

    def test_source_accepts_bytes(self) -> None:
        findings = guardTestFlakiness([{"id": "t::x", "source": b"time.sleep(1)"}])
        self.assertEqual(rules(findings), ["implicit-wait"])

    def test_source_crlf_is_normalized(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": "a = 1\r\ntime.sleep(1)\r\nrandom.shuffle(x)\r\n"}]
        )
        self.assertEqual(
            [(f.rule, f.line) for f in findings],
            [("implicit-wait", 2), ("random-source", 3)],
        )

    def test_missing_source_is_empty_body(self) -> None:
        self.assertEqual(guardTestFlakiness([{"id": "t::x"}]), [])
        self.assertEqual(guardTestFlakiness([{"id": "t::x", "source": None}]), [])

    def test_file_and_config_keys_are_ignored(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": "time.sleep(1)", "unknown": {"a": 1}, "timeout": 10}]
        )
        self.assertEqual(rules(findings), ["implicit-wait"])

    def test_file_is_normalized_to_posix(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": "time.sleep(1)", "file": "./tests\\sub/test_x.py"}]
        )
        self.assertEqual(findings[0].file, "tests/sub/test_x.py")

    def test_file_key_aliases(self) -> None:
        for key in ("file", "path", "filename"):
            with self.subTest(key=key):
                findings = guardTestFlakiness(
                    [{"id": "t::x", "source": "time.sleep(1)", key: "tests/test_x.py"}]
                )
                self.assertEqual(findings[0].file, "tests/test_x.py")

    def test_line_key_is_validated_but_does_not_shift_body_lines(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": "def test_x():\n    time.sleep(1)", "line": 50}]
        )
        self.assertEqual(findings[0].line, 2)

    def test_fixtures_and_marks_accept_any_iterable(self) -> None:
        findings = guardTestFlakiness([{"id": "t::x", "marks": ("random",)}])
        self.assertEqual(rules(findings), ["unseeded-random"])
        findings = guardTestFlakiness([{"id": "t::x", "markers": ["random"]}])
        self.assertEqual(rules(findings), ["unseeded-random"])
        findings = guardTestFlakiness([{"id": "t::x", "tags": ["random"]}])
        self.assertEqual(rules(findings), ["unseeded-random"])

    def test_blank_fixtures_and_marks_are_dropped(self) -> None:
        self.assertEqual(guardTestFlakiness([{"id": "t::x", "marks": ["", "  "] }]), [])
        self.assertEqual(guardTestFlakiness([{"id": "t::x", "fixtures": [" ", ""]}]), [])

    def test_inventory_order_is_preserved(self) -> None:
        records = [
            {"id": "t::b", "source": "random.shuffle(x)"},
            {"id": "t::a", "source": "time.sleep(1)"},
        ]
        findings = guardTestFlakiness(records)
        self.assertEqual([f.test_id for f in findings], ["t::b", "t::a"])
        self.assertEqual(rules(findings), ["random-source", "implicit-wait"])


class TestTypeErrors(unittest.TestCase):
    def test_records_must_be_an_iterable_of_mappings(self) -> None:
        for value in (None, "abc", 42, {"id": "x"}, b"abc", [42], ["id"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    guardTestFlakiness(value)  # type: ignore[arg-type]

    def test_missing_or_non_string_id_raises_type_error(self) -> None:
        for record in ({}, {"source": "time.sleep(1)"}, {"id": 42}, {"name": None}):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    guardTestFlakiness([record])

    def test_malformed_file_raises(self) -> None:
        cases = (
            (1, TypeError),
            (b"x", TypeError),
            ("/abs.py", ValueError),
            ("../up.py", ValueError),
            (" ", ValueError),
        )
        for value, exc in cases:
            with self.subTest(value=value):
                with self.assertRaises(exc):
                    guardTestFlakiness([{"id": "t::x", "source": "time.sleep(1)", "file": value}])

    def test_malformed_line_raises(self) -> None:
        cases = (
            (True, TypeError),
            ("3", TypeError),
            (1.5, TypeError),
            (0, ValueError),
            (-1, ValueError),
        )
        for value, exc in cases:
            with self.subTest(value=value):
                with self.assertRaises(exc):
                    guardTestFlakiness([{"id": "t::x", "source": "time.sleep(1)", "line": value}])

    def test_malformed_source_raises(self) -> None:
        for value in (42, {"text": "x"}, ["ok", 3]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    guardTestFlakiness([{"id": "t::x", "source": value}])

    def test_malformed_fixtures_and_marks_raise(self) -> None:
        for key in ("fixtures", "marks"):
            for value in ("db", 42, [1, 2]):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(TypeError):
                        guardTestFlakiness([{"id": "t::x", key: value}])

    def test_blank_id_raises_value_error(self) -> None:
        for value in ("", "   ", "\t"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    guardTestFlakiness([{"id": value}])

    def test_duplicate_id_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as caught:
            guardTestFlakiness([{"id": "t::x"}, {"id": "t::x"}])
        self.assertIn("duplicate", str(caught.exception))


class TestWaitRules(unittest.TestCase):
    def test_time_sleep_is_implicit_wait(self) -> None:
        findings = guard(
            """
            def test_x():
                time.sleep(0.5)
            """
        )
        self.assertEqual(
            findings,
            [
                FlakinessFinding(
                    test_id="tests/test_x.py::test_x",
                    category=WAIT,
                    rule="implicit-wait",
                    severity=HIGH,
                    message=(
                        "tests/test_x.py::test_x: waits on wall-clock time via `time.sleep`. "
                        "Suggested fix: replace the sleep with an event, condition or explicit "
                        "synchronisation."
                    ),
                    line=2,
                    evidence=("time.sleep(0.5)",),
                    file=None,
                    suggested_fix=(
                        "replace the sleep with an event, condition or explicit "
                        "synchronisation"
                    ),
                )
            ],
        )

    def test_other_sleep_forms_are_flagged(self) -> None:
        for line in (
            "asyncio.sleep(1)",
            "await asyncio.sleep(0.1)",
            "gevent.sleep(2)",
            "eventlet.sleep(2)",
            "sleep(3)",
            "my_poller.sleep(0.01)",
        ):
            with self.subTest(line=line):
                self.assertEqual(rules(guard(f"def test_x():\n    {line}\n")), ["implicit-wait"])

    def test_unconditional_event_wait_is_flagged(self) -> None:
        findings = guard(
            """
            def test_x():
                ev = threading.Event()
                ev.wait(2)
            """
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("implicit-wait", 3)])

    def test_timed_wait_is_conditional_and_exempt(self) -> None:
        for line in ("ev.wait(timeout=2)", "q.get(timeout=1)", "event.wait(timeout=5)"):
            with self.subTest(line=line):
                self.assertEqual(guard(f"def test_x():\n    {line}\n"), [])

    def test_fresh_anonymous_event_wait_is_the_yield_idiom(self) -> None:
        for line in ("threading.Event().wait(2)", "Event().wait(0.01)"):
            with self.subTest(line=line):
                self.assertEqual(guard(f"def test_x():\n    {line}\n"), [])

    def test_polling_loop_with_sleep_reports_both_rules(self) -> None:
        findings = guard(
            """
            def test_x():
                while not worker.ready():
                    time.sleep(0.1)
            """
        )
        self.assertEqual(
            [(f.rule, f.line) for f in findings],
            [("implicit-wait", 3), ("polling-loop", 2)],
        )
        self.assertEqual(categories(findings), [WAIT, WAIT])

    def test_polling_loop_is_reported_without_a_sleep(self) -> None:
        for condition in (
            "while not is_ready():",
            "while ready is False:",
            "while status() != 'done':",
            "while wait_for_ready():",
            "while loop_until_done():",
            "while not event.is_set():",
        ):
            with self.subTest(condition=condition):
                findings = guard(f"def test_x():\n    {condition}\n        step()\n")
                self.assertEqual([(f.rule, f.line) for f in findings], [("polling-loop", 2)])

    def test_ordinary_loops_are_not_polling_loops(self) -> None:
        for loop in (
            "while True:\n        if done():\n            break",
            "while running:\n        step()",
            "while i < 10:\n        i += 1",
            "while n > 0:\n        n -= 1",
            "while retries != 0:\n        retries -= 1",
            "for attempt in range(3):\n        step()",
        ):
            with self.subTest(loop=loop):
                findings = guard(f"def test_x():\n    {loop}\n")
                self.assertEqual([f for f in findings if f.rule == "polling-loop"], [])

    def test_polling_loop_with_early_exit_condition_call_is_still_bounded(self) -> None:
        findings = guard(
            """
            def test_x():
                while ready() is not True:
                    resp = poll()
                    if resp:
                        return resp
                return None
            """
        )
        self.assertEqual(rules(findings), ["polling-loop"])


class TestRandomRules(unittest.TestCase):
    def test_random_generators_are_flagged(self) -> None:
        for line in (
            "random.shuffle(items)",
            "random.choice(items)",
            "random.choices(items, k=3)",
            "random.sample(items, 2)",
            "assert random.random() < 1",
            "n = random.randint(1, 10)",
            "n = random.randrange(10)",
            "choice = secrets.token_hex(8)",
            "ident = uuid.uuid4()",
        ):
            with self.subTest(line=line):
                findings = guard(f"def test_x():\n    {line}\n")
                self.assertEqual(rules(findings), ["random-source"])
                self.assertEqual(findings[0].category, RANDOM)

    def test_faker_and_numpy_random_are_flagged(self) -> None:
        for line in ("faker.name()", "faker.email()", "numpy.random.rand(3)", "np.random.normal()"):
            with self.subTest(line=line):
                self.assertEqual(rules(guard(f"def test_x():\n    {line}\n")), ["random-source"])

    def test_random_seed_is_not_a_smell(self) -> None:
        for line in ("random.seed(0)", "random.getstate()", "random.setstate(state)"):
            with self.subTest(line=line):
                self.assertEqual(guard(f"def test_x():\n    {line}\n"), [])

    def test_random_mark_without_seed_is_unseeded_random(self) -> None:
        findings = guardTestFlakiness([{"id": "t::x", "source": "assert 1", "marks": ["random"]}])
        self.assertEqual(rules(findings), ["unseeded-random"])
        self.assertEqual(findings[0].line, None)
        self.assertEqual(findings[0].evidence, ("marks: random",))

    def test_random_mark_with_seed_mark_is_clean(self) -> None:
        for marks in (["random", "seed"], ["random", "fixed_seed"], ["faker", "seed"]):
            with self.subTest(marks=marks):
                self.assertEqual(guardTestFlakiness([{"id": "t::x", "marks": marks}]), [])

    def test_faker_fixture_without_seed_is_flagged(self) -> None:
        findings = guardTestFlakiness([{"id": "t::x", "fixtures": ["faker"]}])
        self.assertEqual(rules(findings), ["unseeded-random"])
        self.assertEqual(findings[0].evidence, ("fixtures: faker",))
        self.assertEqual(findings[0].line, None)

    def test_faker_fixture_with_seed_is_clean(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "fixtures": ["faker", "seed_faker"]}]
        )
        self.assertEqual(findings, [])

    def test_seed_fixture_does_not_excuse_random_mark(self) -> None:
        findings = guardTestFlakiness(
            [{"id": "t::x", "source": "assert 1", "marks": ["random"], "fixtures": ["seed"]}]
        )
        self.assertEqual(rules(findings), ["unseeded-random"])


class TestNetworkRules(unittest.TestCase):
    def test_http_clients_are_network_calls(self) -> None:
        for line in (
            "requests.get(url)",
            "requests.post(url, json=payload)",
            "httpx.get(url)",
            "aiohttp.get(url)",
            "urllib3.PoolManager()",
            "http.client.HTTPConnection('h')",
            "urllib.request.urlopen(url)",
            "urlopen(url)",
            "socket.socket()",
            "socket.create_connection(('h', 80))",
        ):
            with self.subTest(line=line):
                findings = guard(f"def test_x():\n    {line}\n")
                self.assertIn("network-call", rules(findings))
                self.assertEqual(findings[0].category, NETWORK)

    def test_addresses_are_network_addresses(self) -> None:
        for line in (
            "url = 'http://api.example.com/users'",
            "url = 'https://192.0.2.10/x'",
            "host = 'localhost'",
            "host = '127.0.0.1'",
            "host = '0.0.0.0'",
            "host = 'service.example.com'",
        ):
            with self.subTest(line=line):
                findings = guard(f"def test_x():\n    {line}\n")
                self.assertIn("network-address", rules(findings))

    def test_request_to_localhost_reports_call_and_address(self) -> None:
        findings = guard("def test_x():\n    requests.get('http://localhost:8000/health')\n")
        self.assertEqual(rules(findings), ["network-call", "network-address"])
        self.assertEqual({f.line for f in findings}, {2})

    def test_non_network_urllib_is_clean(self) -> None:
        self.assertEqual(guard("def test_x():\n    urllib.parse.urlparse('a/b')\n"), [])

    def test_hostname_and_select_are_clean(self) -> None:
        for line in ("assert socket.gethostname()", "select.select([], [], [], 1.0)"):
            with self.subTest(line=line):
                self.assertEqual(guard(f"def test_x():\n    {line}\n"), [])

    def test_socketpair_is_flagged_as_local_network_call(self) -> None:
        findings = guard("def test_x():\n    a, b = socket.socketpair()\n")
        self.assertEqual(rules(findings), ["network-call"])


class TestClockRules(unittest.TestCase):
    def test_wall_clock_reads_are_flagged(self) -> None:
        for line in (
            "time.time()",
            "time.time_ns()",
            "time.monotonic()",
            "time.perf_counter()",
            "datetime.now()",
            "datetime.utcnow()",
            "datetime.today()",
            "datetime.datetime.now()",
            "datetime.datetime.utcnow()",
        ):
            with self.subTest(line=line):
                findings = guard(f"def test_x():\n    t = {line}\n")
                self.assertEqual(rules(findings), ["clock-read"])
                self.assertEqual(findings[0].category, CLOCK)

    def test_time_sleep_is_not_a_clock_read(self) -> None:
        findings = guard("def test_x():\n    time.sleep(1)\n")
        self.assertEqual(rules(findings), ["implicit-wait"])

    def test_date_today_and_calendar_helpers_are_clean(self) -> None:
        for line in ("date.today()", "calendar.monthrange(2026, 1)", "time.strftime('%Y', today)"):
            with self.subTest(line=line):
                findings = guard(f"def test_x():\n    {line}\n")
                self.assertNotIn("clock-read", rules(findings))


class TestSharedStateRules(unittest.TestCase):
    def test_shared_state_names_are_flagged(self) -> None:
        for name in sorted(SHARED_STATE_NAMES - {"global", "nonlocal"}):
            with self.subTest(name=name):
                findings = guard(f"def test_x():\n    touch({name})\n")
                self.assertIn("shared-state", rules(findings))

    def test_global_declarations_are_flagged(self) -> None:
        findings = guard(
            """
            def test_x():
                global COUNTER
                COUNTER += 1
            """
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("shared-state", 2)])
        self.assertEqual(findings[0].severity, MEDIUM)

    def test_module_level_container_mutation_is_flagged(self) -> None:
        for body in (
            "CACHE.append(1)",
            "CACHE.extend([1, 2])",
            "CACHE.pop()",
            "CACHE['k'] = 1",
            "CACHE[0] = 'x'",
            "CACHE.update({'a': 1})",
        ):
            with self.subTest(body=body):
                findings = guard(f"CACHE = []\n\ndef test_x():\n    {body}\n")
                self.assertEqual([(f.rule, f.line) for f in findings], [("shared-mutation", 4)])

    def test_module_container_assignment_forms(self) -> None:
        for header in (
            "CACHE = {}",
            "CACHE = defaultdict(list)",
            "CACHE = set()",
            "CACHE: dict = {}",
        ):
            with self.subTest(header=header):
                findings = guard(f"{header}\n\ndef test_x():\n    CACHE.append(1)\n")
                self.assertEqual(rules(findings), ["shared-mutation"])

    def test_local_copy_of_module_container_is_clean(self) -> None:
        findings = guard(
            """
            CACHE = []

            def test_x():
                local = list(CACHE)
                local.append(1)
            """
        )
        self.assertEqual(findings, [])

    def test_container_only_read_is_clean(self) -> None:
        findings = guard(
            """
            CACHE = []

            def test_x():
                assert CACHE == []
                assert len(CACHE) == 0
            """
        )
        self.assertEqual(findings, [])

    def test_fixture_object_mutation_is_flagged(self) -> None:
        for name in ("state", "db", "client", "session", "cache", "store"):
            with self.subTest(name=name):
                findings = guard(
                    f"def test_x():\n    {name}.append(1)\n",
                    fixtures=[name],
                )
                self.assertEqual(rules(findings), ["fixture-mutation"])

    def test_fixture_object_mutation_through_alias_is_flagged(self) -> None:
        findings = guard(
            """
            def test_x():
                s = state
                s.append(1)
            """,
            fixtures=["state"],
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("fixture-mutation", 3)])
        self.assertIn("alias", findings[0].message)

    def test_mutating_a_fresh_copy_of_fixture_is_clean(self) -> None:
        findings = guard(
            """
            def test_x():
                c = list(state)
                c.append(1)
            """,
            fixtures=["state"],
        )
        self.assertEqual(findings, [])

    def test_fixture_read_operations_are_clean(self) -> None:
        findings = guard(
            """
            def test_x():
                assert state[0] == 1
                assert state.get('a') is None
            """,
            fixtures=["state"],
        )
        self.assertEqual(findings, [])

    def test_exempt_fixtures_are_not_flagged(self) -> None:
        for fixture, body in (
            ("monkeypatch", "monkeypatch.setenv('X', '1')"),
            ("tmp_path", "p = tmp_path / 'x'"),
        ):
            with self.subTest(fixture=fixture):
                findings = guard(f"def test_x():\n    {body}\n", fixtures=[fixture])
                self.assertEqual(findings, [])

    def test_non_object_fixtures_are_not_flagged(self) -> None:
        findings = guard("def test_x():\n    assert seed == 1\n", fixtures=["seed"])
        self.assertEqual(findings, [])


class TestLineNumbersAndEvidence(unittest.TestCase):
    def test_line_numbers_are_one_based_within_the_body(self) -> None:
        findings = guard(
            """
            import random

            def test_x():
                items = []
                random.shuffle(items)
            """
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("random-source", 5)])
        self.assertEqual(findings[0].evidence, ("random.shuffle(items)",))

    def test_evidence_is_the_stripped_source_line(self) -> None:
        findings = guard("def test_x():\n        requests.get(url)   # comment\n")
        self.assertEqual(findings[0].evidence, ("requests.get(url)   # comment",))

    def test_commented_out_code_is_not_a_smell(self) -> None:
        findings = guard(
            """
            def test_x():
                # time.sleep(1)
                # random.shuffle(items)
                assert 1
            """
        )
        self.assertEqual(findings, [])

    def test_docstrings_and_triple_quoted_strings_are_not_code(self) -> None:
        findings = guard(
            '''
            def test_x():
                """Calls time.sleep(1) and random.shuffle when run."""
                sample = """
                requests.get("http://localhost")
                """
                assert 1
            '''
        )
        self.assertEqual(findings, [])

    def test_inline_comment_after_code_does_not_hide_the_smell(self) -> None:
        findings = guard("def test_x():\n    time.sleep(1)  # noqa: E501\n")
        self.assertEqual(rules(findings), ["implicit-wait"])

    def test_metadata_findings_have_no_line(self) -> None:
        findings = guardTestFlakiness([{"id": "t::x", "source": "", "marks": ["random"]}])
        self.assertEqual(findings[0].line, None)


class TestCommentHints(unittest.TestCase):
    def test_flaky_comment_is_reported(self) -> None:
        findings = guard(
            """
            def test_x():
                # flaky: time.sleep
                assert 1
            """
        )
        self.assertEqual(
            [(f.rule, f.line, f.category) for f in findings],
            [("implicit-wait", None, WAIT)],
        )
        self.assertEqual(findings[0].evidence, ("# flaky: time.sleep",))

    def test_flaky_comment_without_a_named_category_defaults_to_wait(self) -> None:
        findings = guard(
            """
            def test_x():
                # flaky: seen failing once in CI
                assert 1
            """
        )
        self.assertEqual(categories(findings), [WAIT])

    def test_flaky_comment_points_at_its_category(self) -> None:
        for comment, category in (
            ("# flaky: random order", RANDOM),
            ("# flaky: talks to localhost", NETWORK),
            ("# flaky: clock", CLOCK),
            ("# flaky: shared state", SHARED_STATE),
        ):
            with self.subTest(comment=comment):
                findings = guard(f"def test_x():\n    {comment}\n    assert 1\n")
                self.assertEqual(categories(findings), [category])
                self.assertEqual(findings[0].line, None)

    def test_ordinary_comment_is_not_reported(self) -> None:
        findings = guard(
            """
            def test_x():
                # time.sleep is deliberately not used here
                assert 1
            """
        )
        self.assertEqual(findings, [])


class TestPollingEdgeCases(unittest.TestCase):
    def test_for_loop_is_never_a_polling_loop(self) -> None:
        findings = guard("def test_x():\n    for item in items:\n        step(item)\n")
        self.assertEqual(findings, [])

    def test_polling_loop_inside_a_helper_is_still_reported(self) -> None:
        findings = guard(
            """
            def test_x():
                def _wait():
                    while not is_done():
                        pass
                _wait()
            """
        )
        self.assertEqual([(f.rule, f.line) for f in findings], [("polling-loop", 3)])

    def test_polling_condition_with_trailing_comment(self) -> None:
        findings = guard("def test_x():\n    while not is_ready():  # wait\n        pass\n")
        self.assertEqual(rules(findings), ["polling-loop"])

    def test_test_function_definition_line_is_never_a_polling_loop(self) -> None:
        findings = guard("def test_ready():\n    assert ready()\n")
        self.assertNotIn("polling-loop", rules(findings))


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_are_identical(self) -> None:
        records = [
            {
                "id": "tests/test_mix.py::test_mix",
                "source": source(
                    """
                    def test_mix():
                        time.sleep(1)
                        random.shuffle(xs)
                        requests.get('http://localhost:8000')
                        os.environ['A'] = '1'
                    """
                ),
                "file": "tests/test_mix.py",
            }
        ]
        first = guardTestFlakiness(records)
        for _ in range(5):
            self.assertEqual(guardTestFlakiness([dict(records[0])]), first)
        self.assertEqual(
            rules(first),
            ["implicit-wait", "random-source", "network-call", "network-address", "shared-state"],
        )

    def test_within_a_test_findings_follow_rule_order_then_line(self) -> None:
        findings = guard(
            """
            def test_mix():
                os.environ['A'] = '1'
                time.sleep(1)
                time.sleep(2)
                random.shuffle(xs)
            """
        )
        self.assertEqual(
            [(f.rule, f.line) for f in findings],
            [("implicit-wait", 3), ("implicit-wait", 4), ("random-source", 5), ("shared-state", 2)],
        )

    def test_duplicate_hits_on_one_line_are_coalesced(self) -> None:
        findings = guard("def test_x():\n    time.sleep(random.random())\n")
        self.assertEqual(
            [(f.rule, f.line) for f in findings],
            [("implicit-wait", 2), ("random-source", 2)],
        )

    def test_each_finding_reports_its_rule_severity(self) -> None:
        findings = guard(
            """
            def test_mix():
                time.sleep(1)
                random.shuffle(xs)
                requests.get('http://example.com')
                os.environ['A'] = '1'
            """
        )
        severities = {f.rule: f.severity for f in findings}
        self.assertEqual(severities["implicit-wait"], HIGH)
        self.assertEqual(severities["random-source"], HIGH)
        self.assertEqual(severities["network-call"], HIGH)
        self.assertEqual(severities["network-address"], HIGH)
        self.assertEqual(severities["shared-state"], MEDIUM)


if __name__ == "__main__":
    unittest.main()
