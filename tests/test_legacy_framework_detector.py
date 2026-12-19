import json
import unittest

from repo_ready.legacy_framework_detector import (
    FrameworkFinding,
    detect_legacy_frameworks,
    summarize_legacy_risk,
)


def _pairs(findings):
    return [(f.framework, f.cycle) for f in findings]


POM = """<?xml version="1.0"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <properties>
    <java.version>1.8</java.version>
    <maven.compiler.source>1.8</maven.compiler.source>
  </properties>
  <build>
    <plugins>
      <plugin>
        <artifactId>maven-compiler-plugin</artifactId>
        <configuration>
          <release>11</release>
        </configuration>
      </plugin>
      <plugin>
        <artifactId>maven-surefire-plugin</artifactId>
        <configuration>
          <release>8</release>
        </configuration>
      </plugin>
    </plugins>
  </build>
</project>
"""


class TestManifestParsing(unittest.TestCase):
    def test_requirements_txt_django_and_flask(self) -> None:
        text = "# pinned\nDjango==2.2.28\nflask>=1.1,<2  # old\n-r base.txt\nrequests==2.31.0\n"
        findings = detect_legacy_frameworks({"requirements.txt": text})
        self.assertEqual(_pairs(findings), [("django", "2"), ("flask", "1")])
        django = findings[0]
        self.assertEqual(django.version, "2.2.28")
        self.assertEqual(django.severity, "critical")
        self.assertEqual(django.target, "Django 5.2 LTS")
        self.assertEqual(django.effort, "large")
        self.assertEqual(django.source, "requirements.txt")

    def test_requirements_variants_and_nested_paths(self) -> None:
        findings = detect_legacy_frameworks({"backend/requirements-prod.txt": "django[argon2]~=3.2\n"})
        self.assertEqual(_pairs(findings), [("django", "3")])
        self.assertEqual(findings[0].severity, "high")
        self.assertEqual(findings[0].source, "backend/requirements-prod.txt")

    def test_pyproject_pep621_and_poetry(self) -> None:
        text = """
[project]
requires-python = ">=3.8"
dependencies = ["Django>=3.2,<4"]

[project.optional-dependencies]
web = ["Flask==1.1.4"]

[tool.poetry.dependencies]
python = "^3.9"
django = {version = "^2.2"}
"""
        findings = detect_legacy_frameworks({"pyproject.toml": text})
        self.assertEqual(
            _pairs(findings),
            [("django", "2"), ("python", "3.8"), ("django", "3"), ("flask", "1"), ("python", "3.9")],
        )

    def test_pyproject_accepts_parsed_dict(self) -> None:
        data = {"project": {"requires-python": ">=3.9"}}
        findings = detect_legacy_frameworks({"pyproject.toml": data})
        self.assertEqual(_pairs(findings), [("python", "3.9")])
        self.assertEqual(findings[0].effort, "small")
        self.assertEqual(findings[0].target, "Python 3.13")

    def test_package_json_react_angularjs_express(self) -> None:
        data = {
            "dependencies": {"react": "^16.14.0", "angular": "~1.8.2", "lodash": "^4.0.0"},
            "devDependencies": {"express": "3.21.2"},
            "peerDependencies": {"react": "^17.0.0"},
        }
        findings = detect_legacy_frameworks({"web/package.json": json.dumps(data)})
        self.assertEqual(
            _pairs(findings),
            [("angularjs", "1"), ("express", "3"), ("react", "16"), ("react", "17")],
        )
        angular = findings[0]
        self.assertEqual((angular.severity, angular.effort), ("critical", "xlarge"))
        self.assertEqual(angular.target, "Angular 21 LTS")
        self.assertEqual(findings[3].severity, "medium")

    def test_pom_properties_and_compiler_plugin(self) -> None:
        findings = detect_legacy_frameworks({"pom.xml": POM})
        self.assertEqual(_pairs(findings), [("java", "8"), ("java", "11")])
        self.assertEqual(findings[0].version, "1.8")
        self.assertEqual(findings[0].target, "Java 25 LTS")
        self.assertEqual(findings[1].severity, "medium")

    def test_pom_ignores_property_references(self) -> None:
        pom = "<project><properties><java.version>${jdk}</java.version></properties></project>"
        self.assertEqual(detect_legacy_frameworks({"pom.xml": pom}), [])

    def test_gemfile_rails(self) -> None:
        text = "source 'https://rubygems.org'\ngem 'rails', '~> 5.2.0'\ngem \"puma\", \"~> 4.0\"\n"
        findings = detect_legacy_frameworks({"Gemfile": text})
        self.assertEqual(_pairs(findings), [("rails", "5")])
        self.assertEqual((findings[0].severity, findings[0].effort), ("critical", "xlarge"))

    def test_gemfile_rails_multiple_constraints(self) -> None:
        findings = detect_legacy_frameworks({"Gemfile": 'gem "rails", ">= 6.1", "< 7"\n'})
        self.assertEqual(_pairs(findings), [("rails", "6")])
        self.assertEqual(findings[0].target, "Rails 8.1")


class TestEdgeCases(unittest.TestCase):
    def test_modern_versions_are_not_reported(self) -> None:
        manifests = {
            "requirements.txt": "django==5.2\nflask==3.0\n",
            "package.json": json.dumps({"dependencies": {"react": "^19.0.0", "express": "^4.21.0"}}),
            "pom.xml": "<project><properties><java.version>21</java.version></properties></project>",
            "Gemfile": "gem 'rails', '~> 8.0'\n",
            "pyproject.toml": '[project]\nrequires-python = ">=3.12"\n',
        }
        self.assertEqual(detect_legacy_frameworks(manifests), [])

    def test_unversioned_and_unknown_inputs_are_ignored(self) -> None:
        manifests = {
            "requirements.txt": "django\nflask @ https://example.invalid/flask.tar.gz\n",
            "Gemfile": "gem 'rails'\n",
            "README.md": "Django 2 and React 16",
            "package.json": json.dumps({"dependencies": {"react": "latest"}}),
        }
        self.assertEqual(detect_legacy_frameworks(manifests), [])

    def test_malformed_manifests_yield_no_findings(self) -> None:
        manifests = {
            "pyproject.toml": "[project\nrequires-python = '>=3.8'",
            "package.json": "{not json",
            "pom.xml": "<project><properties>",
            "other/package.json": "[1, 2]",
        }
        self.assertEqual(detect_legacy_frameworks(manifests), [])

    def test_empty_input(self) -> None:
        self.assertEqual(detect_legacy_frameworks({}), [])

    def test_duplicates_within_a_manifest_are_collapsed(self) -> None:
        findings = detect_legacy_frameworks({"requirements.txt": "django==2.2\nDjango>=2.0\n"})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].version, "2.2")

    def test_same_framework_in_different_manifests_is_kept(self) -> None:
        manifests = {"a/requirements.txt": "django==2.2\n", "b/requirements.txt": "django==2.1\n"}
        findings = detect_legacy_frameworks(manifests)
        self.assertEqual([f.source for f in findings], ["a/requirements.txt", "b/requirements.txt"])

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        items = [
            ("Gemfile", "gem 'rails', '6.0.3'\n"),
            ("requirements.txt", "flask==1.0\n"),
            ("pom.xml", "<project><properties><java.version>11</java.version></properties></project>"),
        ]
        forward = detect_legacy_frameworks(dict(items))
        backward = detect_legacy_frameworks(dict(reversed(items)))
        self.assertEqual(forward, backward)
        self.assertEqual(_pairs(forward), [("flask", "1"), ("rails", "6"), ("java", "11")])

    def test_finding_is_immutable(self) -> None:
        finding = detect_legacy_frameworks({"requirements.txt": "flask==1.1\n"})[0]
        self.assertIsInstance(finding, FrameworkFinding)
        with self.assertRaises(AttributeError):
            finding.severity = "low"  # type: ignore[misc]


class TestSummary(unittest.TestCase):
    def test_summary_aggregates_findings(self) -> None:
        findings = detect_legacy_frameworks(
            {
                "requirements.txt": "django==3.2\n",
                "package.json": json.dumps({"dependencies": {"react": "17.0.2", "angular": "1.5.0"}}),
            }
        )
        summary = summarize_legacy_risk(findings)
        self.assertEqual(
            summary,
            {
                "total": 3,
                "by_severity": {"critical": 1, "high": 1, "medium": 1},
                "highest_severity": "critical",
                "overall_effort": "xlarge",
                "frameworks": ["angularjs", "django", "react"],
                "targets": {
                    "angularjs": "Angular 21 LTS",
                    "django": "Django 5.2 LTS",
                    "react": "React 19",
                },
            },
        )
        json.dumps(summary)

    def test_summary_of_no_findings(self) -> None:
        summary = summarize_legacy_risk([])
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["by_severity"], {"critical": 0, "high": 0, "medium": 0})
        self.assertIsNone(summary["highest_severity"])
        self.assertEqual(summary["overall_effort"], "none")
        self.assertEqual(summary["frameworks"], [])

    def test_summary_accepts_iterators(self) -> None:
        findings = detect_legacy_frameworks({"requirements.txt": "flask==1.1\n"})
        summary = summarize_legacy_risk(iter(findings))
        self.assertEqual(summary["highest_severity"], "high")
        self.assertEqual(summary["overall_effort"], "medium")


if __name__ == "__main__":
    unittest.main()
