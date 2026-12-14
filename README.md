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
repo-ready check [--repeat N] [--format text|markdown|json] [--emit-contract]
```

Run it from the repository root (or use `python -m repo_ready check ...`).

| Option | Description |
| --- | --- |
| `--repeat N` | Repeat the test command `N` times to detect flakiness. `N` must be an integer >= 2. |
| `--format text\|markdown\|json` | Output format. Defaults to `text`. `json` writes a single JSON document to stdout with no surrounding prose. |
| `--emit-contract` | Include a bounded verification contract in the report. |

Reports are deterministic: findings are sorted by stable identifiers, paths are repository-relative POSIX paths, and reports contain no timestamps, random IDs, host absolute paths, or environment values.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean: only `PASS` or `SKIP` findings (or none). |
| `1` | At least one `WARN` or `FAIL` finding. |
| `2` | Usage error (for example an invalid `--format` or `--repeat` value) or a runtime error in `repo-ready` itself. |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

Maintained by **The Ormas team**.
