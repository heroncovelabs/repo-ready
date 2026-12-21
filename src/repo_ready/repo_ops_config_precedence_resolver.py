"""Resolve layered configuration values with provenance.

Pure standard library.  :func:`resolve_config` merges four layers, lowest to
highest precedence:

1. ``default``: the :attr:`ConfigKey.default` of each declared key;
2. ``file``: already parsed config file mappings, applied in the order given
   so a later file overrides an earlier one.  Nested mappings are flattened
   to dotted keys (``{"log": {"level": "info"}}`` sets ``log.level``);
3. ``env``: environment variables, named ``PREFIX`` + the upper-cased key with
   dots replaced by underscores (``log.level`` -> ``APP_LOG_LEVEL``) unless
   :attr:`ConfigKey.env` names one explicitly.  Empty values count as unset;
4. ``cli``: command line flags, ``--log-level=debug`` or ``--log-level debug``;
   boolean keys also accept bare ``--flag`` and ``--no-flag``.  A repeated
   flag takes its last value.

Every :class:`ResolvedValue` records which layer won, where that value came
from (file label, variable name or flag) and the lower layers it shadowed, so
a public repo or private repo can explain each effective setting.  String
input is coerced to the declared type; anything that cannot be coerced, any
unknown key or flag, and any required key left unset raises
:class:`ConfigError`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "SOURCES",
    "VALUE_TYPES",
    "ConfigError",
    "ConfigKey",
    "Layer",
    "ResolvedConfig",
    "ResolvedValue",
    "cli_flag",
    "env_var_name",
    "resolve_config",
]

#: Layer names, lowest to highest precedence.
SOURCES: tuple[str, ...] = ("default", "file", "env", "cli")

#: Supported value types for :attr:`ConfigKey.type`.
VALUE_TYPES: tuple[str, ...] = ("str", "int", "float", "bool", "list")

_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")
_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


class ConfigError(ValueError):
    """Raised for an invalid key declaration or an invalid configuration value."""


@dataclass(frozen=True)
class ConfigKey:
    """Declaration of one configuration key.

    ``name`` is a lower-case dotted identifier such as ``log.level``.  A
    ``default`` of ``None`` means the key has no default value.
    """

    name: str
    type: str = "str"
    default: object = None
    required: bool = False
    env: str | None = None


@dataclass(frozen=True)
class Layer:
    """One value offered for a key by a single source."""

    source: str
    origin: str
    value: object


@dataclass(frozen=True)
class ResolvedValue:
    """The effective value of a key and how it was chosen.

    ``overridden`` lists the shadowed layers, lowest precedence first.
    """

    key: str
    value: object
    source: str
    origin: str
    overridden: tuple[Layer, ...] = ()


@dataclass(frozen=True)
class ResolvedConfig:
    """Resolved values keyed by key name, in sorted key order."""

    entries: tuple[ResolvedValue, ...]

    def __getitem__(self, key: str) -> object:
        return self.entry(key).value

    def __contains__(self, key: object) -> bool:
        return any(entry.key == key for entry in self.entries)

    def __iter__(self) -> Iterator[str]:
        return (entry.key for entry in self.entries)

    def entry(self, key: str) -> ResolvedValue:
        """Return the :class:`ResolvedValue` for ``key``."""
        for entry in self.entries:
            if entry.key == key:
                return entry
        raise KeyError(key)

    def as_dict(self) -> dict[str, object]:
        """Return a plain ``{key: value}`` mapping."""
        return {entry.key: entry.value for entry in self.entries}

    def explain(self) -> list[str]:
        """Return one ``key = value  [source: origin]`` line per key."""
        return [
            f"{entry.key} = {entry.value!r}  [{entry.source}: {entry.origin}]"
            for entry in self.entries
        ]


def env_var_name(key: str, prefix: str = "") -> str:
    """Return the default environment variable name for ``key``."""
    return prefix + key.replace(".", "_").upper()


def cli_flag(key: str) -> str:
    """Return the command line flag for ``key`` (``log.level`` -> ``--log-level``)."""
    return "--" + key.replace(".", "-").replace("_", "-")


def resolve_config(
    keys: Sequence[ConfigKey],
    *,
    files: Sequence[tuple[str, Mapping[str, object]]] = (),
    environ: Mapping[str, str] | None = None,
    argv: Sequence[str] = (),
    env_prefix: str = "",
    strict: bool = True,
) -> ResolvedConfig:
    """Resolve ``keys`` across defaults, ``files``, ``environ`` and ``argv``.

    ``files`` holds ``(label, mapping)`` pairs; the label is reported as the
    origin.  With ``strict`` (the default) unknown file keys raise
    :class:`ConfigError`; otherwise they are ignored.  Unknown flags always
    raise.  ``environ`` defaults to no environment at all, keeping resolution
    deterministic; pass ``os.environ`` explicitly to read the process
    environment.
    """
    specs = _index_keys(keys)
    env_names = _env_names(specs, env_prefix)
    flags = _flags(specs)
    layers: dict[str, list[Layer]] = {name: [] for name in specs}

    for name, spec in specs.items():
        if spec.default is not None:
            value = _coerce(spec, spec.default, "default")
            layers[name].append(Layer("default", "<default>", value))

    for label, data in files:
        if not isinstance(data, Mapping):
            raise ConfigError(f"config file {label!r} must be a mapping, got {type(data).__name__}")
        for key, raw in _flatten(data, label):
            spec = specs.get(key)
            if spec is None:
                if strict:
                    raise ConfigError(f"unknown key {key!r} in config file {label!r}")
                continue
            layers[key].append(Layer("file", label, _coerce(spec, raw, f"{label}:{key}")))

    env = environ if environ is not None else {}
    for var, name in sorted(env_names.items()):
        raw = env.get(var)
        if raw:
            layers[name].append(Layer("env", var, _coerce(specs[name], raw, var)))

    for flag, name, raw in _parse_argv(argv, flags, specs):
        layers[name].append(Layer("cli", flag, _coerce(specs[name], raw, flag)))

    missing = sorted(name for name, spec in specs.items() if spec.required and not layers[name])
    if missing:
        raise ConfigError(f"missing required keys: {', '.join(missing)}")

    entries = []
    for name in sorted(specs):
        offered = layers[name]
        if offered:
            winner = offered[-1]
            entries.append(ResolvedValue(name, winner.value, winner.source, winner.origin, tuple(offered[:-1])))
        else:
            entries.append(ResolvedValue(name, None, "default", "<unset>"))
    return ResolvedConfig(tuple(entries))


def _index_keys(keys: Sequence[ConfigKey]) -> dict[str, ConfigKey]:
    specs: dict[str, ConfigKey] = {}
    for spec in keys:
        if not isinstance(spec, ConfigKey):
            raise ConfigError(f"expected ConfigKey, got {type(spec).__name__}")
        if not _KEY_RE.match(spec.name):
            raise ConfigError(f"invalid key name {spec.name!r}")
        if spec.type not in VALUE_TYPES:
            raise ConfigError(f"key {spec.name!r} has unsupported type {spec.type!r}")
        if spec.name in specs:
            raise ConfigError(f"duplicate key {spec.name!r}")
        specs[spec.name] = spec
    names = set(specs)
    for name in names:
        if any(other.startswith(name + ".") for other in names):
            raise ConfigError(f"key {name!r} conflicts with nested keys below it")
    return specs


def _env_names(specs: Mapping[str, ConfigKey], prefix: str) -> dict[str, str]:
    names: dict[str, str] = {}
    for name, spec in specs.items():
        var = spec.env if spec.env is not None else env_var_name(name, prefix)
        if not _ENV_RE.match(var):
            raise ConfigError(f"invalid environment variable name {var!r} for key {name!r}")
        if var in names:
            raise ConfigError(f"keys {names[var]!r} and {name!r} share environment variable {var!r}")
        names[var] = name
    return names


def _flags(specs: Mapping[str, ConfigKey]) -> dict[str, str]:
    flags: dict[str, str] = {}
    for name in specs:
        flag = cli_flag(name)
        if flag in flags:
            raise ConfigError(f"keys {flags[flag]!r} and {name!r} share flag {flag!r}")
        flags[flag] = name
    return flags


def _flatten(data: Mapping[str, object], label: str, prefix: str = "") -> Iterator[tuple[str, object]]:
    for key in sorted(data, key=str):
        if not isinstance(key, str) or not key:
            raise ConfigError(f"config file {label!r} has invalid key {key!r}")
        full = f"{prefix}{key}"
        value = data[key]
        if isinstance(value, Mapping):
            yield from _flatten(value, label, full + ".")
        else:
            yield full, value


def _parse_argv(
    argv: Sequence[str], flags: Mapping[str, str], specs: Mapping[str, ConfigKey]
) -> Iterator[tuple[str, str, object]]:
    index = 0
    while index < len(argv):
        arg = argv[index]
        index += 1
        if not isinstance(arg, str) or not arg.startswith("--") or arg == "--":
            raise ConfigError(f"unexpected command line argument {arg!r}")
        flag, has_value, value = arg.partition("=")
        if flag in flags:
            name = flags[flag]
            if has_value:
                yield flag, name, value
            elif specs[name].type == "bool":
                yield flag, name, True
            elif index < len(argv):
                yield flag, name, argv[index]
                index += 1
            else:
                raise ConfigError(f"flag {flag!r} needs a value")
        elif flag.startswith("--no-") and flags.get("--" + flag[5:]) is not None:
            name = flags["--" + flag[5:]]
            if specs[name].type != "bool" or has_value:
                raise ConfigError(f"flag {flag!r} is only valid without a value for a bool key")
            yield flag, name, False
        else:
            raise ConfigError(f"unknown flag {flag!r}")


def _coerce(spec: ConfigKey, raw: object, origin: str) -> object:
    def fail() -> ConfigError:
        return ConfigError(f"{origin}: cannot read {raw!r} as {spec.type} for key {spec.name!r}")

    if spec.type == "str":
        if not isinstance(raw, str):
            raise fail()
        return raw
    if spec.type == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.strip().lower() in _TRUE | _FALSE:
            return raw.strip().lower() in _TRUE
        raise fail()
    if spec.type == "int":
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            try:
                return int(raw.strip(), 10)
            except ValueError:
                raise fail() from None
        raise fail()
    if spec.type == "float":
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
        elif isinstance(raw, str):
            try:
                value = float(raw.strip())
            except ValueError:
                raise fail() from None
        else:
            raise fail()
        if not math.isfinite(value):
            raise fail()
        return value
    if isinstance(raw, str):
        return tuple(item.strip() for item in raw.split(",") if item.strip())
    if isinstance(raw, (list, tuple)) and all(isinstance(item, str) for item in raw):
        return tuple(raw)
    raise fail()
