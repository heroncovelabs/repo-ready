import unittest

from repo_ready.repo_ops_config_precedence_resolver import (
    ConfigError,
    ConfigKey,
    Layer,
    ResolvedValue,
    cli_flag,
    env_var_name,
    resolve_config,
)

KEYS = [
    ConfigKey("repo.visibility", default="public repo"),
    ConfigKey("log.level", default="info"),
    ConfigKey("workers", type="int", default=2),
    ConfigKey("timeout", type="float", default=30.0),
    ConfigKey("dry_run", type="bool", default=False),
    ConfigKey("labels", type="list", default=("Graded",)),
]


class TestNaming(unittest.TestCase):
    def test_env_var_name(self) -> None:
        self.assertEqual(env_var_name("log.level"), "LOG_LEVEL")
        self.assertEqual(env_var_name("dry_run", "APP_"), "APP_DRY_RUN")

    def test_cli_flag(self) -> None:
        self.assertEqual(cli_flag("log.level"), "--log-level")
        self.assertEqual(cli_flag("dry_run"), "--dry-run")


class TestPrecedence(unittest.TestCase):
    def test_defaults_only(self) -> None:
        config = resolve_config(KEYS)
        self.assertEqual(
            config.as_dict(),
            {
                "dry_run": False,
                "labels": ("Graded",),
                "log.level": "info",
                "repo.visibility": "public repo",
                "timeout": 30.0,
                "workers": 2,
            },
        )
        entry = config.entry("workers")
        self.assertEqual((entry.source, entry.origin, entry.overridden), ("default", "<default>", ()))

    def test_each_layer_overrides_the_one_below(self) -> None:
        config = resolve_config(
            KEYS,
            files=[("base.json", {"log": {"level": "warning"}, "workers": 4})],
            environ={"APP_LOG_LEVEL": "error", "UNRELATED": "x"},
            argv=["--log-level", "debug"],
            env_prefix="APP_",
        )
        self.assertEqual(
            config.entry("log.level"),
            ResolvedValue(
                "log.level",
                "debug",
                "cli",
                "--log-level",
                (
                    Layer("default", "<default>", "info"),
                    Layer("file", "base.json", "warning"),
                    Layer("env", "APP_LOG_LEVEL", "error"),
                ),
            ),
        )
        self.assertEqual(config["workers"], 4)
        self.assertEqual(config.entry("workers").source, "file")

    def test_later_file_wins(self) -> None:
        config = resolve_config(
            KEYS,
            files=[
                ("defaults.toml", {"repo": {"visibility": "public repo"}}),
                ("local.toml", {"repo.visibility": "private repo"}),
            ],
        )
        entry = config.entry("repo.visibility")
        self.assertEqual((entry.value, entry.origin), ("private repo", "local.toml"))
        self.assertEqual([layer.origin for layer in entry.overridden], ["<default>", "defaults.toml"])

    def test_env_beats_file_without_cli(self) -> None:
        config = resolve_config(KEYS, files=[("a", {"workers": 3})], environ={"WORKERS": "8"})
        self.assertEqual(config["workers"], 8)
        self.assertEqual(config.entry("workers").origin, "WORKERS")

    def test_empty_env_value_is_unset(self) -> None:
        config = resolve_config(KEYS, environ={"WORKERS": ""})
        self.assertEqual(config.entry("workers").source, "default")

    def test_explicit_env_name(self) -> None:
        keys = [ConfigKey("token", env="REPO_TOKEN")]
        config = resolve_config(keys, environ={"TOKEN": "ignored", "REPO_TOKEN": "hunter2"})
        self.assertEqual(config["token"], "hunter2")

    def test_unset_key_without_default(self) -> None:
        config = resolve_config([ConfigKey("owner")])
        self.assertIsNone(config["owner"])
        self.assertEqual(config.entry("owner").origin, "<unset>")

    def test_explain_and_mapping_protocol(self) -> None:
        config = resolve_config(KEYS[:2], argv=["--log-level=debug"])
        self.assertEqual(
            config.explain(),
            [
                "log.level = 'debug'  [cli: --log-level]",
                "repo.visibility = 'public repo'  [default: <default>]",
            ],
        )
        self.assertEqual(list(config), ["log.level", "repo.visibility"])
        self.assertIn("log.level", config)
        self.assertNotIn("workers", config)
        with self.assertRaises(KeyError):
            config.entry("workers")

    def test_deterministic(self) -> None:
        kwargs = {
            "files": [("a", {"workers": 5, "labels": ["x", "y"]})],
            "environ": {"DRY_RUN": "yes"},
            "argv": ["--timeout=1.5"],
        }
        self.assertEqual(resolve_config(KEYS, **kwargs), resolve_config(list(reversed(KEYS)), **kwargs))


class TestCoercion(unittest.TestCase):
    def test_string_values_are_coerced(self) -> None:
        config = resolve_config(
            KEYS,
            environ={"WORKERS": " 16 ", "TIMEOUT": "2.5", "DRY_RUN": "On", "LABELS": "a, b,,c"},
        )
        self.assertEqual(config["workers"], 16)
        self.assertEqual(config["timeout"], 2.5)
        self.assertIs(config["dry_run"], True)
        self.assertEqual(config["labels"], ("a", "b", "c"))

    def test_native_file_values(self) -> None:
        config = resolve_config(
            KEYS, files=[("f", {"timeout": 5, "dry_run": True, "labels": ["Graded", "ops"]})]
        )
        self.assertEqual(config["timeout"], 5.0)
        self.assertIsInstance(config["timeout"], float)
        self.assertIs(config["dry_run"], True)
        self.assertEqual(config["labels"], ("Graded", "ops"))

    def test_invalid_values(self) -> None:
        cases = [
            {"environ": {"WORKERS": "many"}},
            {"environ": {"WORKERS": "1.5"}},
            {"environ": {"TIMEOUT": "nan"}},
            {"environ": {"TIMEOUT": "inf"}},
            {"environ": {"DRY_RUN": "maybe"}},
            {"files": [("f", {"workers": True})]},
            {"files": [("f", {"workers": 1.0})]},
            {"files": [("f", {"timeout": False})]},
            {"files": [("f", {"log.level": 3})]},
            {"files": [("f", {"labels": ["ok", 1]})]},
            {"files": [("f", {"dry_run": 1})]},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ConfigError):
                resolve_config(KEYS, **kwargs)

    def test_error_names_origin(self) -> None:
        with self.assertRaisesRegex(ConfigError, r"^ci\.json:workers: cannot read 'x' as int"):
            resolve_config(KEYS, files=[("ci.json", {"workers": "x"})])

    def test_invalid_default(self) -> None:
        with self.assertRaisesRegex(ConfigError, "default"):
            resolve_config([ConfigKey("workers", type="int", default="two")])


class TestCommandLine(unittest.TestCase):
    def test_bool_flags(self) -> None:
        self.assertIs(resolve_config(KEYS, argv=["--dry-run"])["dry_run"], True)
        self.assertIs(resolve_config(KEYS, argv=["--dry-run=false"])["dry_run"], False)
        config = resolve_config(KEYS, environ={"DRY_RUN": "1"}, argv=["--no-dry-run"])
        self.assertIs(config["dry_run"], False)
        self.assertEqual(config.entry("dry_run").origin, "--no-dry-run")

    def test_repeated_flag_last_wins(self) -> None:
        config = resolve_config(KEYS, argv=["--workers", "1", "--workers=9"])
        self.assertEqual(config["workers"], 9)
        self.assertEqual(config.entry("workers").overridden[-1], Layer("cli", "--workers", 1))

    def test_value_may_start_with_dashes(self) -> None:
        self.assertEqual(resolve_config(KEYS, argv=["--log-level", "--x"])["log.level"], "--x")

    def test_invalid_arguments(self) -> None:
        cases = [
            (["positional"], "unexpected"),
            (["--"], "unexpected"),
            (["-w", "1"], "unexpected"),
            (["--unknown=1"], "unknown flag"),
            (["--workers"], "needs a value"),
            (["--no-workers"], "only valid"),
            (["--no-dry-run=true"], "only valid"),
        ]
        for argv, message in cases:
            with self.subTest(argv=argv), self.assertRaisesRegex(ConfigError, message):
                resolve_config(KEYS, argv=argv)


class TestFilesAndRequired(unittest.TestCase):
    def test_unknown_file_key(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown key 'colour' in config file 'f'"):
            resolve_config(KEYS, files=[("f", {"colour": "red"})])
        config = resolve_config(KEYS, files=[("f", {"colour": "red"})], strict=False)
        self.assertNotIn("colour", config)

    def test_file_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ConfigError, "must be a mapping"):
            resolve_config(KEYS, files=[("f", ["workers"])])  # type: ignore[list-item]

    def test_file_with_non_string_key(self) -> None:
        with self.assertRaisesRegex(ConfigError, "invalid key"):
            resolve_config(KEYS, files=[("f", {1: "x"})])  # type: ignore[dict-item]

    def test_required_keys(self) -> None:
        keys = [ConfigKey("owner", required=True), ConfigKey("api.url", required=True), ConfigKey("x")]
        with self.assertRaisesRegex(ConfigError, r"^missing required keys: api\.url, owner$"):
            resolve_config(keys)
        config = resolve_config(keys, environ={"OWNER": "The Ormas team"}, argv=["--api-url", "u"])
        self.assertEqual(config["owner"], "The Ormas team")


class TestKeyDeclarations(unittest.TestCase):
    def test_invalid_declarations(self) -> None:
        cases = [
            ([ConfigKey("Bad")], "invalid key name"),
            ([ConfigKey("a..b")], "invalid key name"),
            ([ConfigKey("")], "invalid key name"),
            ([ConfigKey("a", type="dict")], "unsupported type"),
            ([ConfigKey("a"), ConfigKey("a")], "duplicate key"),
            ([ConfigKey("a"), ConfigKey("a.b")], "conflicts"),
            ([ConfigKey("a.b"), ConfigKey("a_b")], "share environment variable"),
            ([ConfigKey("a", env="1BAD")], "invalid environment variable"),
            (["a"], "expected ConfigKey"),
        ]
        for keys, message in cases:
            with self.subTest(keys=keys), self.assertRaisesRegex(ConfigError, message):
                resolve_config(keys)  # type: ignore[arg-type]

    def test_shared_flag(self) -> None:
        keys = [ConfigKey("a.b", env="A"), ConfigKey("a_b", env="B")]
        with self.assertRaisesRegex(ConfigError, "share flag '--a-b'"):
            resolve_config(keys)


if __name__ == "__main__":
    unittest.main()
