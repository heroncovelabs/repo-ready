import os
import tempfile
import unittest

from repo_ready.pytest_marker_inventory import classify, scan_repo, scan_source

SRC = '''
import pytest

pytestmark = pytest.mark.integration

@pytest.fixture(scope="session", autouse=True)
def base(): ...

@pytest.fixture(name="renamed")
def _impl(base): ...

@pytest.mark.slow
@pytest.mark.parametrize("x", [1])
def test_a(x, network_client): ...

@pytest.mark.usefixtures("live_server")
async def test_b(): ...

def helper(): ...

@pytest.mark.network
class TestK:
    pytestmark = [pytest.mark.slow]
    def test_m(self, tmp_path): ...
    def not_a_test(self): ...

class Helper:
    def test_ignored(self): ...
'''


class TestScanSource(unittest.TestCase):
    def setUp(self) -> None:
        self.res = scan_source(SRC, "t.py")
        self.tests = {t["name"]: t for t in self.res["tests"]}

    def test_collects_only_tests(self) -> None:
        self.assertEqual(sorted(self.tests), ["test_a", "test_b", "test_m"])

    def test_function_markers_and_module_mark(self) -> None:
        self.assertEqual(self.tests["test_a"]["markers"], ["integration", "parametrize", "slow"])
        self.assertEqual(self.tests["test_a"]["custom_markers"], ["integration", "slow"])

    def test_fixture_hint_categories(self) -> None:
        self.assertEqual(self.tests["test_a"]["categories"], ["integration", "network", "slow"])
        self.assertEqual(self.tests["test_b"]["fixtures"], ["live_server"])
        self.assertEqual(self.tests["test_b"]["categories"], ["integration", "network"])

    def test_class_marks_inherited(self) -> None:
        m = self.tests["test_m"]
        self.assertEqual(m["class"], "TestK")
        self.assertEqual(m["markers"], ["integration", "network", "slow"])
        self.assertEqual(m["fixtures"], ["tmp_path"])

    def test_fixtures(self) -> None:
        fx = {f["name"]: f for f in self.res["fixtures"]}
        self.assertEqual(sorted(fx), ["base", "renamed"])
        self.assertEqual(fx["base"]["scope"], "session")
        self.assertTrue(fx["base"]["autouse"])
        self.assertEqual(fx["renamed"]["requires"], ["base"])
        self.assertFalse(fx["renamed"]["autouse"])

    def test_syntax_error(self) -> None:
        r = scan_source("def (:", "bad.py")
        self.assertIn("SyntaxError", r["error"])
        self.assertEqual(r["tests"], [])

    def test_deterministic(self) -> None:
        self.assertEqual(scan_source(SRC, "t.py"), self.res)

    def test_bare_fixture(self) -> None:
        r = scan_source("from pytest import fixture\n@fixture\ndef f(): ...\n", "c.py")
        self.assertEqual([f["name"] for f in r["fixtures"]], ["f"])


class TestClassify(unittest.TestCase):
    def test_markers(self) -> None:
        self.assertEqual(
            classify(["e2e", "internet", "slow", "x"]), ["integration", "network", "slow"]
        )

    def test_none(self) -> None:
        self.assertEqual(classify([], ["tmp_path"]), [])


class TestScanRepo(unittest.TestCase):
    def test_repo(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "tests"))
            os.makedirs(os.path.join(root, ".venv"))
            files = {
                "tests/test_x.py": "import pytest\n@pytest.mark.slow\ndef test_s(): ...\n",
                "tests/conftest.py": "import pytest\n@pytest.fixture\ndef network_stub(): ...\n",
                "tests/test_bad.py": "def (:\n",
                "tests/helper.py": "def test_no(): ...\n",
                ".venv/test_v.py": "def test_v(): ...\n",
            }
            for rel, text in files.items():
                with open(os.path.join(root, rel), "w", encoding="utf-8") as fh:
                    fh.write(text)
            r = scan_repo(root)
        self.assertEqual(
            [f["path"] for f in r["files"]],
            ["tests/conftest.py", "tests/test_bad.py", "tests/test_x.py"],
        )
        self.assertEqual(r["test_count"], 1)
        self.assertEqual(r["fixture_count"], 1)
        self.assertEqual(r["marker_counts"], {"slow": 1})
        self.assertEqual(r["category_counts"], {"integration": 0, "network": 0, "slow": 1})
        self.assertEqual(r["category_tests"]["slow"], ["tests/test_x.py::test_s"])
        self.assertEqual(r["errors"], ["tests/test_bad.py"])


if __name__ == "__main__":
    unittest.main()
