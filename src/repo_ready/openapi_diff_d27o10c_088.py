"""Compare two OpenAPI 3.x documents and classify the changes as breaking.

Pure standard library.  :func:`compare_openapi` takes the base and the
candidate document (mappings, as returned by :func:`json.loads`) and returns
an :class:`OpenApiDiffReport` with one :class:`OpenApiChange` per difference
in the following subset of the spec:

- ``paths`` and the HTTP methods declared under each path;
- ``parameters`` (path-level ones are merged into each operation), keyed by
  ``in`` and ``name``, with their ``required`` flag and ``schema``;
- ``requestBody``: its ``required`` flag, its media types and the schemas
  under them;
- ``responses``: the status codes, the media types and the schemas under
  them;
- nested ``schema`` objects: ``type``, ``enum``, ``properties``,
  ``required`` and ``items``, recursively.

Local ``$ref`` pointers (``#/components/...``) are resolved on both sides.

Classification
--------------
Each change kind in :data:`CHANGE_KINDS` is either breaking or not; the
mapping is fixed, so :attr:`OpenApiChange.breaking` depends only on the kind.

Breaking: ``path_removed``, ``operation_removed``, ``parameter_added_required``,
``parameter_required``, ``request_body_added_required``,
``request_body_required``, ``media_type_removed``, ``type_changed``,
``enum_narrowed`` (a value removed, or an enum added where there was none),
``request_field_added_required``, ``request_field_required``,
``response_removed``, ``response_property_removed``.

Non-breaking: ``path_added``, ``operation_added``, ``parameter_added``,
``parameter_removed``, ``parameter_optional``, ``request_body_added``,
``request_body_removed``, ``request_body_optional``, ``media_type_added``,
``enum_widened`` (a value added, or the enum removed), ``request_field_added``,
``request_field_removed``, ``request_field_optional``, ``response_added``,
``response_property_added``.

Direction matters for schemas: a schema under a request (parameters and
request bodies) is an input, one under a response is an output.  Newly
required request fields are breaking; a response property that is no longer
guaranteed is not reported, and a removed response property is breaking.
Enum narrowing is breaking in both directions.

Changes are sorted by path, method, target, kind and detail, so the report
depends only on the content of the two documents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Kind of every change this module reports, mapped to whether it breaks clients.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_added_required": True,
    "parameter_added": False,
    "parameter_removed": False,
    "parameter_required": True,
    "parameter_optional": False,
    "request_body_added_required": True,
    "request_body_added": False,
    "request_body_removed": False,
    "request_body_required": True,
    "request_body_optional": False,
    "media_type_removed": True,
    "media_type_added": False,
    "type_changed": True,
    "enum_narrowed": True,
    "enum_widened": False,
    "request_field_added_required": True,
    "request_field_added": False,
    "request_field_removed": False,
    "request_field_required": True,
    "request_field_optional": False,
    "response_removed": True,
    "response_added": False,
    "response_property_removed": True,
    "response_property_added": False,
}

#: Kinds that break existing clients.
BREAKING_KINDS: frozenset[str] = frozenset(k for k, breaking in CHANGE_KINDS.items() if breaking)

#: Operation keys of a path item.
HTTP_METHODS: tuple[str, ...] = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` locates the change inside the operation, for example
    ``parameters[query:limit]``, ``responses[200].content[application/json]
    .schema.properties[id]``; it is ``None`` when the change is the path or
    the operation itself.  ``breaking`` is derived from ``kind``.
    """

    kind: str
    path: str
    method: str | None = None
    target: str | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in CHANGE_KINDS:
            raise ValueError(f"unknown change kind: {self.kind!r}")

    @property
    def breaking(self) -> bool:
        return CHANGE_KINDS[self.kind]

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method or "", self.target or "", self.kind, self.detail)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Return the changes from ``base`` to ``candidate``, sorted deterministically."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=OpenApiChange.sort_key))
    return OpenApiDiffReport(changes=changes)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def _add(self, kind: str, path: str, method: str | None = None,
             target: str | None = None, detail: str = "") -> None:
        self.changes.append(OpenApiChange(kind, path, method, target, detail))

    # -- documents and references ---------------------------------------

    def run(self) -> None:
        base_paths = _paths(self.base)
        candidate_paths = _paths(self.candidate)
        for path in sorted(base_paths.keys() - candidate_paths.keys()):
            self._add("path_removed", path)
        for path in sorted(candidate_paths.keys() - base_paths.keys()):
            self._add("path_added", path)
        for path in sorted(base_paths.keys() & candidate_paths.keys()):
            base_item = _resolve(self.base, base_paths[path])
            candidate_item = _resolve(self.candidate, candidate_paths[path])
            base_ops = _operations(base_item)
            candidate_ops = _operations(candidate_item)
            for method in sorted(base_ops.keys() - candidate_ops.keys()):
                self._add("operation_removed", path, method)
            for method in sorted(candidate_ops.keys() - base_ops.keys()):
                self._add("operation_added", path, method)
            for method in sorted(base_ops.keys() & candidate_ops.keys()):
                self._diff_operation(
                    path,
                    method,
                    self._merged_parameters(self.base, base_item, base_ops[method]),
                    self._merged_parameters(self.candidate, candidate_item, candidate_ops[method]),
                    self._resolve_op(self.base, base_ops[method]),
                    self._resolve_op(self.candidate, candidate_ops[method]),
                )


    def _resolve_op(self, document: Mapping, node: object) -> Mapping:
        resolved = _resolve(document, node)
        return resolved if isinstance(resolved, Mapping) else {}

    def _merged_parameters(self, document: Mapping, path_item: object,
                           operation: object) -> dict[tuple[str, str], tuple[bool, object]]:
        """Return ``{(in, name): (required, schema)}``; operation parameters override path ones."""
        merged: dict[tuple[str, str], tuple[bool, object]] = {}
        sources = []
        if isinstance(path_item, Mapping):
            sources.append(path_item.get("parameters"))
        sources.append(self._resolve_op(document, operation).get("parameters"))
        for source in sources:
            if not isinstance(source, list):
                continue
            for raw in source:
                param = self._resolve_op(document, raw)
                name = param.get("name")
                location = param.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    continue
                required = location == "path" or bool(param.get("required", False))
                merged[(location, name)] = (required, param.get("schema", {}))
        return merged

    # -- operations ------------------------------------------------------

    def _diff_operation(self, path: str, method: str, base_params: dict, candidate_params: dict,
                        base_op: Mapping, candidate_op: Mapping) -> None:
        for key in sorted(base_params.keys() - candidate_params.keys()):
            self._add("parameter_removed", path, method, _param_target(key))
        for key in sorted(candidate_params.keys() - base_params.keys()):
            required = candidate_params[key][0]
            self._add("parameter_added_required" if required else "parameter_added",
                      path, method, _param_target(key))
        for key in sorted(base_params.keys() & candidate_params.keys()):
            base_required, base_schema = base_params[key]
            candidate_required, candidate_schema = candidate_params[key]
            target = _param_target(key)
            if candidate_required and not base_required:
                self._add("parameter_required", path, method, target)
            elif base_required and not candidate_required:
                self._add("parameter_optional", path, method, target)
            self._diff_schema(
                base_schema, candidate_schema, target + ".schema", "request",
                path, method, frozenset(),
            )

        self._diff_request_body(path, method, base_op, candidate_op)
        self._diff_responses(path, method, base_op, candidate_op)

    def _diff_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        has_base = "requestBody" in base_op
        has_candidate = "requestBody" in candidate_op
        target = "requestBody"
        base_body = self._resolve_op(self.base, base_op.get("requestBody"))
        candidate_body = self._resolve_op(self.candidate, candidate_op.get("requestBody"))
        if has_base and not has_candidate:
            self._add("request_body_removed", path, method, target)
            return
        if has_candidate and not has_base:
            required = bool(candidate_body.get("required", False))
            self._add("request_body_added_required" if required else "request_body_added",
                      path, method, target)
            return
        if not has_base and not has_candidate:
            return
        base_required = bool(base_body.get("required", False))
        candidate_required = bool(candidate_body.get("required", False))
        if candidate_required and not base_required:
            self._add("request_body_required", path, method, target)
        elif base_required and not candidate_required:
            self._add("request_body_optional", path, method, target)
        self._diff_content(base_body, candidate_body, target, "request", path, method)

    def _diff_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = _mapping_of(base_op.get("responses"))
        candidate_responses = _mapping_of(candidate_op.get("responses"))
        for code in sorted(base_responses.keys() - candidate_responses.keys(), key=str):
            self._add("response_removed", path, method, f"responses[{code}]")
        for code in sorted(candidate_responses.keys() - base_responses.keys(), key=str):
            self._add("response_added", path, method, f"responses[{code}]")
        for code in sorted(base_responses.keys() & candidate_responses.keys(), key=str):
            target = f"responses[{code}]"
            base_response = self._resolve_op(self.base, base_responses[code])
            candidate_response = self._resolve_op(self.candidate, candidate_responses[code])
            self._diff_content(base_response, candidate_response, target, "response", path, method)

    def _diff_content(self, base_node: Mapping, candidate_node: Mapping, target: str,
                      direction: str, path: str, method: str) -> None:
        base_content = _mapping_of(base_node.get("content"))
        candidate_content = _mapping_of(candidate_node.get("content"))
        for media in sorted(base_content.keys() - candidate_content.keys(), key=str):
            self._add("media_type_removed", path, method, f"{target}.content[{media}]")
        for media in sorted(candidate_content.keys() - base_content.keys(), key=str):
            self._add("media_type_added", path, method, f"{target}.content[{media}]")
        for media in sorted(base_content.keys() & candidate_content.keys(), key=str):
            base_media = self._resolve_op(self.base, base_content[media])
            candidate_media = self._resolve_op(self.candidate, candidate_content[media])
            self._diff_schema(
                base_media.get("schema", {}),
                candidate_media.get("schema", {}),
                f"{target}.content[{media}].schema",
                direction, path, method, frozenset(),
            )

    # -- schemas ---------------------------------------------------------

    def _diff_schema(self, base_node: object, candidate_node: object, target: str, direction: str,
                     path: str, method: str, stack: frozenset) -> None:
        base_ref = base_node.get("$ref") if isinstance(base_node, Mapping) else None
        candidate_ref = candidate_node.get("$ref") if isinstance(candidate_node, Mapping) else None
        # Recursive schemas: stop once this pair of references is being compared.
        if base_ref is not None or candidate_ref is not None:
            pair = (base_ref, candidate_ref)
            if pair in stack:
                return
            stack = stack | {pair}
        base = self._resolve_op(self.base, base_node)
        candidate = self._resolve_op(self.candidate, candidate_node)

        base_type = base.get("type")
        candidate_type = candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self._add("type_changed", path, method, target,
                      f"{_dump(base_type)} -> {_dump(candidate_type)}")

        self._diff_enum(base, candidate, target, path, method)

        base_items = base.get("items")
        candidate_items = candidate.get("items")
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            self._diff_schema(base_items, candidate_items, target + ".items", direction,
                              path, method, stack)

        base_props = _mapping_of(base.get("properties"))
        candidate_props = _mapping_of(candidate.get("properties"))
        base_required = _required_names(base)
        candidate_required = _required_names(candidate)

        for name in sorted(base_props.keys() - candidate_props.keys(), key=str):
            if direction == "response":
                self._add("response_property_removed", path, method, _prop_target(target, name))
            else:
                self._add("request_field_removed", path, method, _prop_target(target, name))
        for name in sorted(candidate_props.keys() - base_props.keys(), key=str):
            prop_target = _prop_target(target, name)
            if direction == "response":
                self._add("response_property_added", path, method, prop_target)
            elif name in candidate_required:
                self._add("request_field_added_required", path, method, prop_target)
            else:
                self._add("request_field_added", path, method, prop_target)
        for name in sorted(base_props.keys() & candidate_props.keys(), key=str):
            prop_target = _prop_target(target, name)
            if direction == "request":
                if name in candidate_required and name not in base_required:
                    self._add("request_field_required", path, method, prop_target)
                elif name in base_required and name not in candidate_required:
                    self._add("request_field_optional", path, method, prop_target)
            self._diff_schema(base_props[name], candidate_props[name], prop_target, direction,
                              path, method, stack)

    def _diff_enum(self, base: Mapping, candidate: Mapping, target: str, path: str, method: str) -> None:
        base_enum = base.get("enum")
        candidate_enum = candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if base_enum is None:
            self._add("enum_narrowed", path, method, target, "enum added")
            return
        if candidate_enum is None:
            self._add("enum_widened", path, method, target, "enum removed")
            return
        base_values = {_dump(v): v for v in base_enum}
        candidate_values = {_dump(v): v for v in candidate_enum}
        removed = sorted(base_values.keys() - candidate_values.keys())
        added = sorted(candidate_values.keys() - base_values.keys())
        if removed:
            self._add("enum_narrowed", path, method, target, "removed " + ", ".join(removed))
        if added:
            self._add("enum_widened", path, method, target, "added " + ", ".join(added))


# -- module helpers ------------------------------------------------------


def _dump(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _mapping_of(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _paths(document: Mapping) -> Mapping:
    return _mapping_of(document.get("paths"))


def _operations(path_item: object) -> dict[str, object]:
    if not isinstance(path_item, Mapping):
        return {}
    return {method: path_item[method] for method in HTTP_METHODS if method in path_item}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers until a node without one is reached."""
    hops = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported: {ref!r}")
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long at {ref!r}")
        current: object = document
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, Mapping) or key not in current:
                raise ValueError(f"unresolvable $ref: {ref!r}")
            current = current[key]
        node = current
    return node


def _param_target(key: tuple[str, str]) -> str:
    return f"parameters[{key[0]}:{key[1]}]"


def _prop_target(target: str, name: object) -> str:
    return f"{target}.properties[{name}]"


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}
