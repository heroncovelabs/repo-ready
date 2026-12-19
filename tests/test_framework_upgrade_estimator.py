import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.framework_upgrade_estimator import (
    FRAMEWORKS,
    MILESTONES,
    effort_band,
    estimate,
    estimate_framework_upgrades,
    parse_version_spec,
    plan_waves,
    scan_js_source,
    scan_python_source,
)

ESTIMATE_KEYS = {
    "framework",
    "current_version",
    "target_version",
    "major_hops",
    "files_using",
    "breaking_files",
    "breaking_hits",
    "signals",
    "score",
    "band",
    "waves",
}


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip()


class TestParseVersionSpec(unittest.TestCase):
    def test_pins_and_lower_bounds(self) -> None:
        self.assertEqual(parse_version_spec("==3.2.18"), (3, 2, 18))
        self.assertEqual(parse_version_spec(">=3.2,<4"), (3, 2))
        self.assertEqual(parse_version_spec("~=4.1"), (4, 1))
        self.assertEqual(parse_version_spec("^17.0.2"), (17, 0, 2))
        self.assertEqual(parse_version_spec("~12.3.0"), (12, 3, 0))
        self.assertEqual(parse_version_spec("18.2.0"), (18, 2, 0))
        self.assertEqual(parse_version_spec("v14.1.0"), (14, 1, 0))

    def test_upper_bound_only_reads_just_below(self) -> None:
        self.assertEqual(parse_version_spec("<2"), (1,))
        self.assertEqual(parse_version_spec("<2.0.0"), (1,))
        self.assertEqual(parse_version_spec("<4.2"), (4, 1))
        self.assertEqual(parse_version_spec("<=1.10"), (1, 10))

    def test_unusable_specs(self) -> None:
        for spec in ("", "*", "latest", "<0", "!=2.0"):
            with self.subTest(spec=spec):
                self.assertIsNone(parse_version_spec(spec))


class TestEstimate(unittest.TestCase):
    def test_up_to_date_without_signals_needs_nothing(self) -> None:
        result = estimate("django", (5, 0, 3), files_using=12)
        self.assertEqual(result.major_hops, 0)
        self.assertEqual(result.score, 0)
        self.assertEqual(result.band, "none")
        self.assertEqual(result.waves, 0)
        self.assertEqual(result.target_version, "5")

    def test_multi_hop_django(self) -> None:
        result = estimate("django", (2, 2), {"url-removed": 4}, files_using=10, breaking_files=3)
        self.assertEqual(result.major_hops, 3)
        self.assertEqual(result.breaking_hits, 4)
        self.assertEqual(result.score, 3 * 5 + 4 * 3 + 3 * 2 + 10)
        self.assertEqual(result.band, "L")
        self.assertEqual(result.waves, 3)

    def test_unknown_version_assumes_one_hop(self) -> None:
        result = estimate("react", None)
        self.assertIsNone(result.current_version)
        self.assertEqual(result.major_hops, 1)
        self.assertEqual(result.band, "S")
        self.assertEqual(result.waves, 1)

    def test_fastapi_milestone_is_minor_boundary(self) -> None:
        self.assertEqual(estimate("fastapi", (0, 95, 2)).major_hops, 1)
        self.assertEqual(estimate("fastapi", (0, 110)).major_hops, 0)
        self.assertEqual(estimate("fastapi", (0, 100)).target_version, "0.100")

    def test_pydantic_v1_to_v2(self) -> None:
        self.assertEqual(estimate("pydantic", (1, 10, 13)).major_hops, 1)
        current = estimate("pydantic", (2, 5))
        self.assertEqual((current.major_hops, current.band), (0, "none"))

    def test_signals_on_current_version_still_need_a_wave(self) -> None:
        result = estimate("pydantic", (2, 5), {"dict-renamed": 2, "zero": 0}, 1, 1)
        self.assertEqual(result.signals, {"dict-renamed": 2})
        self.assertEqual(result.waves, 1)
        self.assertNotEqual(result.band, "none")

    def test_large_codebase_adds_remediation_waves(self) -> None:
        result = estimate("nextjs", (12, 3), {"get-initial-props": 40}, 60, 35)
        self.assertEqual(result.major_hops, 3)
        self.assertEqual(result.waves, 3 + 3)
        self.assertEqual(result.band, "XL")

    def test_unknown_framework_rejected(self) -> None:
        with self.assertRaises(ValueError):
            estimate("flask", (2,))

    def test_to_dict_keys_and_sorted_signals(self) -> None:
        data = estimate("react", (16, 14), {"b": 1, "a": 2}).to_dict()
        self.assertEqual(set(data), ESTIMATE_KEYS)
        self.assertEqual(list(data["signals"]), ["a", "b"])
        self.assertEqual(data["current_version"], "16.14")

    def test_every_framework_has_milestones(self) -> None:
        self.assertEqual(set(FRAMEWORKS), set(MILESTONES))


class TestBandsAndWaves(unittest.TestCase):
    def test_band_boundaries(self) -> None:
        cases = {0: "none", -3: "none", 1: "S", 15: "S", 16: "M", 40: "M",
                 41: "L", 100: "L", 101: "XL"}
        for score, band in cases.items():
            with self.subTest(score=score):
                self.assertEqual(effort_band(score), band)

    def test_wave_planning(self) -> None:
        self.assertEqual(plan_waves(0, 0), 0)
        self.assertEqual(plan_waves(0, 1), 1)
        self.assertEqual(plan_waves(2, 10), 2)
        self.assertEqual(plan_waves(2, 11), 3)
        self.assertEqual(plan_waves(1, 31), 4)


class TestScanPythonSource(unittest.TestCase):
    def test_django_signals(self) -> None:
        source = _src(
            """
            from django.conf.urls import url
            from django.utils.translation import ugettext_lazy as _
            from django.utils import six

            default_app_config = "app.apps.AppConfig"

            def view(request):
                if request.is_ajax():
                    return _("hi")
            """
        )
        counter = scan_python_source(source)["django"]
        self.assertEqual(counter["uses"], 1)
        self.assertEqual(counter["url-removed"], 1)
        self.assertEqual(counter["ugettext-removed"], 1)
        self.assertEqual(counter["six-removed"], 1)
        self.assertEqual(counter["default-app-config-removed"], 1)
        self.assertEqual(counter["is-ajax-removed"], 1)

    def test_pydantic_v1_signals(self) -> None:
        source = _src(
            """
            from pydantic import BaseModel, BaseSettings, validator

            class User(BaseModel):
                name: str

                class Config:
                    orm_mode = True

                @validator("name")
                def check(cls, value):
                    return value

            user = User.parse_obj({"name": "a"})
            payload = user.dict()
            """
        )
        counter = scan_python_source(source)["pydantic"]
        self.assertEqual(counter["basesettings-moved"], 1)
        self.assertEqual(counter["validator-renamed"], 1)
        self.assertEqual(counter["class-config-renamed"], 1)
        self.assertEqual(counter["parse-obj-renamed"], 1)
        self.assertEqual(counter["dict-renamed"], 1)

    def test_fastapi_signals_and_alias_resolution(self) -> None:
        source = _src(
            """
            import fastapi as fa
            from fastapi import Query

            app = fa.FastAPI()

            @app.on_event("startup")
            def boot():
                pass

            @app.get("/")
            def read(q: str = Query(None, regex="^a"), p: str = fa.Path(..., regex="b")):
                return q
            """
        )
        counter = scan_python_source(source)["fastapi"]
        self.assertEqual(counter["on-event-deprecated"], 1)
        self.assertEqual(counter["regex-to-pattern"], 2)

    def test_method_rules_ignored_without_framework_import(self) -> None:
        self.assertEqual(scan_python_source("data = obj.dict()\nr.is_ajax()\n"), {})

    def test_modern_code_has_only_usage(self) -> None:
        source = "from django.urls import path\nfrom pydantic import field_validator\n"
        result = scan_python_source(source)
        self.assertEqual(dict(result["django"]), {"uses": 1})
        self.assertEqual(dict(result["pydantic"]), {"uses": 1})

    def test_relative_imports_are_not_frameworks(self) -> None:
        self.assertEqual(scan_python_source("from .django import url\n"), {})

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            scan_python_source("def broken(:\n")


class TestScanJsSource(unittest.TestCase):
    def test_react_legacy_signals(self) -> None:
        source = _src(
            """
            import React from "react";
            import ReactDOM from "react-dom";

            class Old extends React.Component {
              componentWillMount() {}
              UNSAFE_componentWillReceiveProps() {}
              render() { return <div ref="box" />; }
            }
            Old.defaultProps = {};
            ReactDOM.render(<Old />, document.getElementById("root"));
            """
        )
        counter = scan_js_source(source)["react"]
        self.assertEqual(counter["legacy-lifecycle"], 2)
        self.assertEqual(counter["string-ref"], 1)
        self.assertEqual(counter["default-props"], 1)
        self.assertEqual(counter["reactdom-render"], 1)

    def test_nextjs_pages_router_signals(self) -> None:
        source = _src(
            """
            const { useRouter } = require("next/router");
            import Head from 'next/head';
            import Image from "next/legacy/image";
            export async function getServerSideProps() { return { props: {} }; }
            Page.getInitialProps = async () => ({});
            """
        )
        result = scan_js_source(source)
        counter = result["nextjs"]
        self.assertEqual(counter["next-router"], 1)
        self.assertEqual(counter["next-head"], 1)
        self.assertEqual(counter["legacy-image"], 1)
        self.assertEqual(counter["pages-data-fetching"], 1)
        self.assertEqual(counter["get-initial-props"], 1)
        self.assertNotIn("react", result)

    def test_signals_ignored_without_import(self) -> None:
        self.assertEqual(scan_js_source("ReactDOM.render(x, y); getInitialProps();"), {})

    def test_modern_react_has_only_usage(self) -> None:
        source = 'import { createRoot } from "react-dom/client";\n'
        self.assertEqual(dict(scan_js_source(source)["react"]), {"uses": 1})


class TestEstimateFrameworkUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_src(text), encoding="utf-8")

    def _by_framework(self, report: dict) -> dict:
        return {item["framework"]: item for item in report["frameworks"]}

    def test_empty_directory(self) -> None:
        report = estimate_framework_upgrades(self.root)
        self.assertEqual(
            report,
            {"files_scanned": 0, "frameworks": [], "total_waves": 0,
             "overall_band": "none", "parse_errors": []},
        )

    def test_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            estimate_framework_upgrades(self.root / "missing")

    def test_mixed_repository(self) -> None:
        self._write(
            "requirements.txt",
            """
            # web stack
            Django[argon2]>=2.2,<3.0  ; python_version >= "3.8"
            pydantic<2
            -r requirements-dev.txt
            """,
        )
        self._write("requirements-dev.txt", "fastapi==0.95.2\n")
        self._write(
            "frontend/package.json",
            json.dumps({"dependencies": {"react": "^17.0.2", "next": "~12.3.0"},
                        "devDependencies": {"typescript": "^5"}}),
        )
        self._write("app/urls.py", "from django.conf.urls import url\nurlpatterns = [url('x', v)]\n")
        self._write("app/models.py", "from django.db import models\n")
        self._write("api/schemas.py", "from pydantic import validator\n")
        self._write("api/main.py", "from fastapi import FastAPI\napp = FastAPI()\n")
        self._write("frontend/pages/index.jsx", 'import Head from "next/head";\nimport React from "react";\n')
        self._write("node_modules/react/index.js", 'import React from "react";\nReactDOM.render(a, b);\n')

        report = estimate_framework_upgrades(self.root)
        self.assertEqual([item["framework"] for item in report["frameworks"]], list(FRAMEWORKS))
        for item in report["frameworks"]:
            self.assertEqual(set(item), ESTIMATE_KEYS)
        by_fw = self._by_framework(report)

        django = by_fw["django"]
        self.assertEqual(django["current_version"], "2.2")
        self.assertEqual(django["major_hops"], 3)
        self.assertEqual(django["files_using"], 2)
        self.assertEqual(django["breaking_files"], 1)
        self.assertEqual(django["signals"], {"url-removed": 1})
        self.assertEqual(django["waves"], 3)

        self.assertEqual(by_fw["pydantic"]["current_version"], "1")
        self.assertEqual(by_fw["pydantic"]["major_hops"], 1)
        self.assertEqual(by_fw["fastapi"]["current_version"], "0.95.2")
        self.assertEqual(by_fw["fastapi"]["breaking_hits"], 0)
        self.assertEqual(by_fw["react"]["current_version"], "17.0.2")
        self.assertEqual(by_fw["react"]["major_hops"], 2)
        self.assertEqual(by_fw["react"]["breaking_hits"], 0)
        self.assertEqual(by_fw["nextjs"]["signals"], {"next-head": 1})

        self.assertEqual(report["files_scanned"], 5)
        self.assertEqual(report["total_waves"], sum(i["waves"] for i in report["frameworks"]))
        self.assertEqual(report["overall_band"], "M")

    def test_pyproject_pep621_and_poetry(self) -> None:
        self._write(
            "pyproject.toml",
            """
            [project]
            dependencies = ["Django>=4.2"]

            [project.optional-dependencies]
            api = ["pydantic>=1.10"]

            [tool.poetry.dependencies]
            fastapi = {version = "^0.110"}

            [tool.poetry.group.dev.dependencies]
            django = "^3.2"
            """,
        )
        by_fw = self._by_framework(estimate_framework_upgrades(self.root))
        self.assertEqual(by_fw["django"]["current_version"], "3.2")
        self.assertEqual(by_fw["pydantic"]["current_version"], "1.10")
        self.assertEqual(by_fw["fastapi"]["current_version"], "0.110")
        self.assertEqual(by_fw["fastapi"]["band"], "none")

    def test_known_version_beats_unpinned_manifest(self) -> None:
        self._write("requirements.txt", "django\n")
        self._write("sub/requirements.txt", "django==4.1\n")
        by_fw = self._by_framework(estimate_framework_upgrades(self.root))
        self.assertEqual(by_fw["django"]["current_version"], "4.1")
        self.assertEqual(by_fw["django"]["major_hops"], 1)

    def test_import_only_detection_has_unknown_version(self) -> None:
        self._write("main.py", "import pydantic\nclass M(pydantic.BaseModel):\n    class Config:\n        pass\n")
        item = self._by_framework(estimate_framework_upgrades(self.root))["pydantic"]
        self.assertIsNone(item["current_version"])
        self.assertEqual(item["major_hops"], 1)
        self.assertEqual(item["signals"], {"class-config-renamed": 1})

    def test_parse_errors_are_reported(self) -> None:
        self._write("bad.py", "def broken(:\n")
        self._write("package.json", "{not json")
        self._write("pyproject.toml", "[project\n")
        (self.root / "latin.py").write_bytes(b"x = '\xff'\n")
        report = estimate_framework_upgrades(self.root)
        self.assertEqual(
            [error["path"] for error in report["parse_errors"]],
            ["bad.py", "latin.py", "package.json", "pyproject.toml"],
        )
        self.assertEqual(report["files_scanned"], 0)
        self.assertEqual(report["frameworks"], [])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        Path(outside.name, "views.py").write_text("from django.conf.urls import url\n")
        try:
            os.symlink(outside.name, self.root / "linked")
            os.symlink(Path(outside.name, "views.py"), self.root / "views.py")
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual(estimate_framework_upgrades(self.root)["frameworks"], [])

    def test_deterministic(self) -> None:
        self._write("a.py", "from pydantic import validator\n")
        self._write("b/c.tsx", 'import React from "react";\nReactDOM.render(a, b);\n')
        self._write("package.json", '{"dependencies": {"react": "16.8.0"}}')
        first = estimate_framework_upgrades(str(self.root))
        second = estimate_framework_upgrades(self.root)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
