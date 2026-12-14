# repo-ready

Find out whether another engineer—or an automated engineering workflow—can reliably run your tests and verify a change.

`repo-ready` is a free, local-first, MIT-licensed Python CLI with zero runtime dependencies outside the Python standard library. It requires no account, telemetry, or repository upload.

## Local-first promise

- **Local-first:** everything runs on your machine, against your working copy.
- **Zero telemetry:** `repo-ready` contains no analytics, tracking, or network code.
- **Zero upload:** your repository and reports never leave your machine.
- The default static check never imports or executes code from the repository being checked.

## Usage

```
repo-ready check [PATH] [--repeat N] [--format text|markdown|json] [--emit-contract]
```

`PATH` is the repository root to check and defaults to the current directory. You can also run `python -m repo_ready check ...`.

| Option | Description |
| --- | --- |
| `PATH` | Repository root to check. Defaults to `.`. A missing path or a path that is not a directory exits with code `2`. |
| `--repeat N` | Run the discovered test command `N` times (`N` must be an integer >= 2) to detect flakiness. Each run happens in a fresh temporary copy of the repository. |
| `--format text\|markdown\|json` | Output format. Defaults to `text`. `json` writes a single JSON document to stdout with no surrounding prose. |
| `--emit-contract` | Include a bounded verification contract in the report. |

### What `check` does

By default `check` is fully static. It never runs a subprocess and never imports code from the repository. It:

1. detects Python (`pyproject.toml`, `requirements*.lock`) and Node (`package.json`, `package-lock.json`, `pnpm-lock.yaml`) projects at the repository root;
2. discovers root-level test commands (`python -m pytest -q`, `python -m unittest discover -s tests -v`, `npm test`, `pnpm test`) without running them;
3. checks that dependency lock files exist and match their manifests;
4. scans test files for network references and undocumented environment variables.

`--repeat N` is the only option that runs anything. It runs the test command only when exactly one command was discovered. The command is split with `shlex` and never run through a shell, and a leading `python`/`python3` is replaced with the interpreter running `repo-ready`. When no command or several competing commands are found, nothing is run and a `repeat.not_run` WARN finding explains why.

### Verification contract

`--emit-contract` adds a flat, sorted, string-valued contract to the report with these keys: `ecosystem`, `lock_files` (comma-joined repository-relative paths, or `none`), `network_mode` (`none`), `repeat_runs` (the `--repeat` count, or `none`), `schema_version` (`0.1`) and `verify_command`. The contract is emitted, with a `contract.emitted` PASS finding, only when exactly one test command was discovered and nothing blocks it. Otherwise `repo-ready` does not guess a command:

- `contract.unavailable` (WARN): no test command, or several competing test commands, were discovered.
- `contract.blocked` (FAIL): a FAIL finding, a missing lock file or an invalid manifest blocks the contract.

Reports are deterministic: findings are sorted by stable identifiers, paths are repository-relative POSIX paths, and reports contain no timestamps, random IDs, host absolute paths, or environment values.

### Example

```
$ repo-ready check --repeat 2 --emit-contract
repo-ready report (schema 0.1)
status: PASS
projects:
  .
test commands:
  python -m unittest discover -s tests -v
findings:
  [PASS] contract.emitted: verification contract emitted for 'python -m unittest discover -s tests -v'
    evidence: requirements.lock
    evidence: tests/test_ok.py
  [PASS] dependency.lock_ok: requirements*.lock entries are exact pins
    evidence: pyproject.toml
    evidence: requirements.lock
  [PASS] repeat.consistency_observed: all runs exited zero with matching normalized output; this observes consistency for these runs only and does not prove determinism
repeat: python -m unittest discover -s tests -v: 2/2 passed, 0 failed (flaky: no)
contract:
  ecosystem: python
  lock_files: requirements.lock
  network_mode: none
  repeat_runs: 2
  schema_version: 0.1
  verify_command: python -m unittest discover -s tests -v
```

Example output by The Ormas team.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean: only `PASS` or `SKIP` findings (or none). |
| `1` | At least one `WARN` or `FAIL` finding. |
| `2` | Usage error (for example an invalid `--format` or `--repeat` value), a missing or non-directory `PATH`, a test command that could not be started under `--repeat`, or a runtime error in `repo-ready` itself. |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

Maintained by **The Ormas team**.
