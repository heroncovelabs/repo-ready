# Contributing

Contributions are welcome via pull request. Keep runtime code standard-library only (Python 3.11+), include focused regression tests, and ensure both `python -m pytest -q` and `PYTHONPATH=src python -m unittest discover -s tests -v` pass cleanly offline.

## CLI contract

Changes must preserve the documented interface:

```
repo-ready check [--repeat N] [--format text|markdown|json] [--emit-contract]
```

- `--format` defaults to `text`; invalid values exit with `2`.
- `--repeat` requires an integer >= 2; anything else exits with `2`.
- `--help` exits with `0`.
- Exit codes: `0` for clean / `PASS` / `SKIP`-only reports, `1` for any `WARN` or `FAIL`, `2` for usage or runtime errors. The mapping lives in `src/repo_ready/report.py`.
- `--format json` must write exactly one parseable JSON document to stdout.

## Product promise

`repo-ready` is local-first with zero telemetry and zero upload. Do not add network, analytics, or telemetry code, and never import or execute code from the checked repository during argument parsing or the default static check.

Reports must stay deterministic: sort by stable identifiers, use repository-relative POSIX paths, and never include timestamps, random IDs, host absolute paths, or environment values.

## Tests

Tests use stdlib `unittest.TestCase` so they run under both pytest and unittest:

```
python -m pytest -q
PYTHONPATH=src python -m unittest discover -s tests -v
```

Maintained by **The Ormas team**.
