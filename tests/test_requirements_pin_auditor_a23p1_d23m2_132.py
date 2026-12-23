import unittest

from repo_ready.requirements_pin_auditor_a23p1_d23m2_132 import (
    RequirementsError,
    audit_requirements,
    parse_requirements,
)

H = "sha256:" + "a" * 64


def rules(text, **kw):
    return [(f.line, f.rule) for f in audit_requirements(text, **kw)]


class TestParse(unittest.TestCase):
    def test_basic(self):
        r = parse_requirements("# c\n\nFoo_Bar[b,a]==1.0 ; python_version<'3.9' # x\n")[0]
        self.assertEqual((r.line, r.name, r.extras), (3, "foo-bar", ("a", "b")))
        self.assertEqual(r.specifiers, ("==1.0",))
        self.assertEqual(r.marker, "python_version<'3.9'")

    def test_continuation_hashes(self):
        text = f"pkg==1.0 \\\n    --hash={H} \\\n    --hash=sha512:{'b' * 128}\n"
        r = parse_requirements(text)
        self.assertEqual(len(r), 1)
        self.assertEqual(len(r[0].hashes), 2)
        self.assertEqual(audit_requirements(text, require_hashes=True), [])

    def test_global_options_skipped(self):
        self.assertEqual(parse_requirements("-r other.txt\n--index-url=http://x\n"), [])

    def test_unknown_option_raises(self):
        with self.assertRaises(RequirementsError):
            parse_requirements("--bogus\n")

    def test_malformed_raises(self):
        for bad in ["pkg>=", "pkg==1.0,,<2", "pkg[a,,b]==1", "==1.0", "pkg --foo"]:
            with self.assertRaises(RequirementsError, msg=bad):
                parse_requirements(bad)

    def test_non_string(self):
        with self.assertRaises(RequirementsError):
            parse_requirements(None)  # type: ignore[arg-type]


class TestAudit(unittest.TestCase):
    def test_exact_ok(self):
        self.assertEqual(rules("a==1.2.3\nb==2.0rc1\nc==1!0" if False else "a==1.2.3\nb==2.0rc1\nc==1.0+local.1"), [])

    def test_unpinned(self):
        text = "a\nb>=1\nc~=1.0\nd==1.*\ne==1,!=2\nf===1.0\ng<2\nh==abc"
        self.assertEqual(
            rules(text), [(i, "unpinned") for i in range(1, 9)]
        )

    def test_hashes(self):
        text = f"a==1 --hash={H}\nb==1 --hash=md5:abc\nc==1 --hash=sha256:{'A' * 64}\nd==1"
        self.assertEqual(rules(text), [(2, "invalid_hash"), (3, "invalid_hash")])
        self.assertEqual(
            rules(text, require_hashes=True),
            [(2, "invalid_hash"), (3, "invalid_hash"), (4, "missing_hash")],
        )

    def test_non_registry(self):
        text = "-e .\npkg @ https://x/y.whl\nhttps://x/z.tar.gz\n./local\n"
        self.assertEqual(rules(text), [(i, "non_registry") for i in range(1, 5)])

    def test_deterministic_and_sorted(self):
        text = "z\na==1\nb"
        self.assertEqual(audit_requirements(text), audit_requirements(text))
        self.assertEqual([f.line for f in audit_requirements(text)], [1, 3])

    def test_empty(self):
        self.assertEqual(audit_requirements(""), [])


if __name__ == "__main__":
    unittest.main()
