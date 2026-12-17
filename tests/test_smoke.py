import unittest

import repo_ready


class TestSmoke(unittest.TestCase):
    def test_version_defined(self) -> None:
        self.assertEqual(repo_ready.__version__, "0.4.0")
