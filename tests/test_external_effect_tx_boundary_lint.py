import textwrap
import unittest

from repo_ready.external_effect_tx_boundary_lint import (
    RULE_NETWORK,
    RULE_PARSE_ERROR,
    RULE_SUBPROCESS,
    ExternalEffectFinding,
    lint_external_effects,
    lint_source,
)


def lint(source: str, path: str = "mod.py") -> list[ExternalEffectFinding]:
    return lint_external_effects({path: textwrap.dedent(source)})


class TestWithBlocks(unittest.TestCase):
    def test_requests_in_with_block(self) -> None:
        hits = lint(
            """
            import requests
            with db.transaction(isolation="serializable"):
                requests.post("https://example.test")
            """
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual((hits[0].line, hits[0].column), (4, 5))
        self.assertEqual(hits[0].rule, RULE_NETWORK)
        self.assertEqual(hits[0].call, "requests.post")

    def test_subprocess_in_with_block(self) -> None:
        hits = lint(
            """
            import subprocess
            with db.atomic(isolation_level="SERIALIZABLE"):
                subprocess.run(["ls"])
            """
        )
        self.assertEqual([h.rule for h in hits], [RULE_SUBPROCESS])

    def test_non_serializable_transaction_ignored(self) -> None:
        self.assertEqual(
            lint(
                """
                import requests
                with db.transaction(isolation="read_committed"):
                    requests.get("u")
                """
            ),
            [],
        )

    def test_call_outside_transaction_ignored(self) -> None:
        self.assertEqual(
            lint(
                """
                import requests
                with db.transaction(isolation="serializable"):
                    pass
                requests.get("u")
                """
            ),
            [],
        )

    def test_enum_style_isolation(self) -> None:
        hits = lint(
            """
            import os
            with db.begin(Isolation.SERIALIZABLE):
                os.system("x")
            """
        )
        self.assertEqual(len(hits), 1)

    def test_async_with(self) -> None:
        hits = lint(
            """
            import httpx
            async def f():
                async with db.transaction(isolation="serializable"):
                    httpx.get("u")
            """
        )
        self.assertEqual([h.call for h in hits], ["httpx.get"])


class TestCallbacks(unittest.TestCase):
    def test_named_callback(self) -> None:
        hits = lint(
            """
            import requests
            def work(tx):
                requests.get("u")
            db.run_in_transaction(work, isolation="serializable")
            """
        )
        self.assertEqual([(h.line, h.rule) for h in hits], [(4, RULE_NETWORK)])

    def test_lambda_callback(self) -> None:
        hits = lint(
            """
            import os
            db.transact(lambda tx: os.popen("x"), isolation="serializable")
            """
        )
        self.assertEqual([h.call for h in hits], ["os.popen"])

    def test_decorated_function(self) -> None:
        hits = lint(
            """
            import subprocess
            @db.transaction(isolation="serializable")
            def work():
                subprocess.check_output(["x"])
            """
        )
        self.assertEqual([h.call for h in hits], ["subprocess.check_output"])

    def test_nested_function_scanned(self) -> None:
        hits = lint(
            """
            import requests
            def work(tx):
                def inner():
                    requests.get("u")
                inner()
            db.run_transaction(work, isolation="serializable")
            """
        )
        self.assertEqual(len(hits), 1)

    def test_unserializable_callback_ignored(self) -> None:
        self.assertEqual(
            lint(
                """
                import requests
                def work(tx):
                    requests.get("u")
                db.run_in_transaction(work)
                """
            ),
            [],
        )

    def test_unknown_callback_name_ignored(self) -> None:
        self.assertEqual(
            lint('db.run_in_transaction(missing, isolation="serializable")'), []
        )


class TestResolution(unittest.TestCase):
    def test_alias_import(self) -> None:
        hits = lint(
            """
            import requests as r
            with db.transaction(isolation="serializable"):
                r.get("u")
            """
        )
        self.assertEqual([h.call for h in hits], ["requests.get"])

    def test_from_import(self) -> None:
        hits = lint(
            """
            from subprocess import run as go
            from urllib.request import urlopen
            with db.transaction(isolation="serializable"):
                go(["x"])
                urlopen("u")
            """
        )
        self.assertEqual(
            [(h.call, h.rule) for h in hits],
            [("subprocess.run", RULE_SUBPROCESS), ("urllib.request.urlopen", RULE_NETWORK)],
        )

    def test_dotted_import(self) -> None:
        hits = lint(
            """
            import urllib.request
            with db.transaction(isolation="serializable"):
                urllib.request.urlopen("u")
            """
        )
        self.assertEqual(len(hits), 1)

    def test_unimported_name_ignored(self) -> None:
        self.assertEqual(
            lint(
                """
                with db.transaction(isolation="serializable"):
                    requests.get("u")
                """
            ),
            [],
        )

    def test_relative_import_ignored(self) -> None:
        self.assertEqual(
            lint(
                """
                from .requests import get
                with db.transaction(isolation="serializable"):
                    get("u")
                """
            ),
            [],
        )


class TestOutputAndErrors(unittest.TestCase):
    def test_sorted_across_paths(self) -> None:
        src = textwrap.dedent(
            """
            import requests
            with db.transaction(isolation="serializable"):
                requests.get("a")
                requests.get("b")
            """
        )
        hits = lint_external_effects({"b.py": src, "a.py": src})
        self.assertEqual(
            [(h.path, h.line) for h in hits],
            [("a.py", 4), ("a.py", 5), ("b.py", 4), ("b.py", 5)],
        )

    def test_deterministic(self) -> None:
        src = 'import os\nwith db.atomic("serializable"):\n    os.system("x")\n'
        self.assertEqual(lint_source(src), lint_source(src))

    def test_parse_error(self) -> None:
        hits = lint("def (:\n")
        self.assertEqual([h.rule for h in hits], [RULE_PARSE_ERROR])

    def test_message_mentions_call(self) -> None:
        hits = lint('import os\nwith db.atomic("serializable"):\n    os.system("x")\n')
        self.assertIn("os.system", hits[0].message)

    def test_empty_mapping(self) -> None:
        self.assertEqual(lint_external_effects({}), [])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            lint_external_effects(["x"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_external_effects({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            lint_source(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
