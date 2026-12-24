"""Classify the changes between two OpenAPI 3.x documents as breaking or not.

Pure standard library.  :func:`compare_openapi` compares a ``base`` and a
``candidate`` document and returns an :class:`OpenApiDiff` holding sorted
:class:`Change` records and the ``has_breaking_changes`` gate verdict.

Breaking changes:

* ``path_removed``, ``operation_removed``, ``response_removed``
* ``required_parameter_added`` (new and required, or optional made required)
* ``request_body_required`` (new and required, or optional made required)
* ``required_property_added`` (a request field that is now required)
* ``enum_narrowed`` (a value is no longer allowed, or an ``enum`` was added)
* ``response_property_removed``, ``media_type_removed``

Non-breaking changes:

* ``path_added``, ``operation_added``, ``response_added``
* ``optional_parameter_added``, ``parameter_removed``,
  ``parameter_became_optional``
* ``request_body_added``, ``request_body_removed``
* ``optional_property_added``, ``request_property_removed``,
  ``response_property_added``
* ``enum_widened``, ``media_type_added``

The supported schema subset is ``properties``, ``required``, ``items``,
``additionalProperties``, ``enum``, ``allOf`` and local ``$ref``.  Other
keywords (such as ``type``, ``oneOf`` and ``anyOf``) are not compared.
Keywords next to a schema ``$ref`` apply together with the referenced schema,
as in OpenAPI 3.1; documents declaring ``openapi: 3.0.x`` ignore them.  As
OpenAPI specifies, ``readOnly`` properties are not treated as required in
requests.  Header parameter names are matched case-insensitively.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_EMPTY: Mapping = {}


@dataclass(frozen=True)
class Change:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element inside the operation, for example
    ``parameter.query.limit`` or ``response.200.application/json.items[].id``;
    it is empty for path and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records and the gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, what: str) -> Mapping:
    if node is None:
        return _EMPTY
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, what: str) -> Mapping:
    """Return the object ``node`` names, following local ``$ref`` pointers."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{what}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{what}: circular $ref {ref!r}")
        seen.add(ref)
        node = _lookup(document, ref, what)
    return _mapping(node, what)


def _lookup(document: Mapping, ref: str, what: str) -> object:
    """Return the node a local ``ref`` points at, without following it further."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{what}: unresolved $ref {ref!r}")
        node = node[token]
    return node


def _schema_parts(document: Mapping, nodes: list[object], what: str) -> dict[int, Mapping]:
    """Every schema object that applies to ``nodes``, keyed by identity.

    ``allOf`` members and ``$ref`` targets are included, as are the objects
    holding a ``$ref`` next to other keywords unless the document is 3.0.x.
    """
    siblings_apply = not str(document.get("openapi", "")).startswith("3.0")
    parts: dict[int, Mapping] = {}
    pending = list(nodes)
    while pending:
        node = pending.pop(0)
        if isinstance(node, bool):  # OpenAPI 3.1 boolean schema
            continue
        target = _resolve(document, node, what)  # rejects bad and circular refs
        found = [target]
        while siblings_apply and isinstance(node, Mapping) and "$ref" in node:
            found.append(node)
            node = _lookup(document, node["$ref"], what)
        for part in found:
            if id(part) in parts:
                continue
            parts[id(part)] = part
            members = part.get("allOf", [])
            if not isinstance(members, list):
                raise ValueError(f"{what}: 'allOf' must be an array")
            pending.extend(members)
    return parts


def _value_key(value: object) -> str:
    """A hashable, type-preserving key for an ``enum`` value."""
    return json.dumps(value, sort_keys=True, default=repr)


class _Schema:
    """The merged view of the schemas that apply at one position.

    ``allOf`` members are flattened into the list of parts.  Every part is a
    node of the source document, so their identities can detect recursion.
    """

    def __init__(self, document: Mapping, nodes: list[object], what: str) -> None:
        parts = _schema_parts(document, nodes, what)
        self.key = frozenset(parts)
        self.properties: dict[str, list[object]] = {}
        self.required: set[str] = set()
        self.items: list[object] = []
        self.additional: list[object] = []
        self.enum: dict[str, object] | None = None
        for part in parts.values():
            for name, child in _mapping(part.get("properties"), f"{what}: 'properties'").items():
                self.properties.setdefault(name, []).append(child)
            required = part.get("required", [])
            if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
                raise ValueError(f"{what}: 'required' must be an array of strings")
            self.required.update(required)
            if "items" in part:
                self.items.append(part["items"])
            if isinstance(part.get("additionalProperties"), Mapping):
                self.additional.append(part["additionalProperties"])
            if "enum" in part:
                values = part["enum"]
                if not isinstance(values, list):
                    raise ValueError(f"{what}: 'enum' must be an array")
                allowed = {_value_key(value): value for value in values}
                if self.enum is not None:
                    allowed = {k: v for k, v in allowed.items() if k in self.enum}
                self.enum = allowed

    def flagged(self, document: Mapping, flag: str, what: str) -> set[str]:
        """Names of the properties whose schema sets ``flag`` to ``true``."""
        return {
            name
            for name, nodes in self.properties.items()
            if any(
                part.get(flag) is True
                for part in _schema_parts(document, nodes, what).values()
            )
        }


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self,
        path: str,
        method: str | None,
        location: str,
        kind: str,
        breaking: bool,
        detail: str = "",
    ) -> None:
        route = path if method is None else f"{method.upper()} {path}"
        subject = f"{route} {location}" if location else route
        message = f"{subject}: {kind.replace('_', ' ')}{detail}"
        self.changes.append(Change(path, method, location, kind, breaking, message))

    def paths(self) -> None:
        old_paths = self._path_items(self.base, "base")
        new_paths = self._path_items(self.candidate, "candidate")
        for path in old_paths.keys() - new_paths.keys():
            self.add(path, None, "", "path_removed", True)
        for path in new_paths.keys() - old_paths.keys():
            self.add(path, None, "", "path_added", False)
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.path_item(path, old_paths[path], new_paths[path])

    @staticmethod
    def _path_items(document: Mapping, label: str) -> dict[str, Mapping]:
        paths = _mapping(document.get("paths"), f"{label}: 'paths'")
        return {
            path: _resolve(document, item, f"{label}: path item {path!r}")
            for path, item in paths.items()
            if not str(path).startswith("x-")
        }

    def path_item(self, path: str, old: Mapping, new: Mapping) -> None:
        for method in HTTP_METHODS:
            before, after = old.get(method), new.get(method)
            if before is None and after is None:
                continue
            if after is None:
                self.add(path, method, "", "operation_removed", True)
            elif before is None:
                self.add(path, method, "", "operation_added", False)
            else:
                before = _mapping(before, f"base: {method} {path}")
                after = _mapping(after, f"candidate: {method} {path}")
                self.parameters(path, method, (old, before), (new, after))
                self.request_body(path, method, before, after)
                self.responses(path, method, before, after)

    @staticmethod
    def _parameters(
        document: Mapping, levels: tuple[Mapping, Mapping], what: str
    ) -> dict[tuple[str, str], Mapping]:
        """Effective parameters: operation entries override path-level ones."""
        result: dict[tuple[str, str], Mapping] = {}
        for level in levels:
            declared = level.get("parameters", [])
            if not isinstance(declared, list):
                raise ValueError(f"{what}: 'parameters' must be an array")
            for entry in declared:
                parameter = _resolve(document, entry, what)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{what}: parameter needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                match = name.lower() if location == "header" else name
                result[(location, match)] = parameter
        return result

    def parameters(
        self,
        path: str,
        method: str,
        old_levels: tuple[Mapping, Mapping],
        new_levels: tuple[Mapping, Mapping],
    ) -> None:
        old = self._parameters(self.base, old_levels, f"base: {method} {path}")
        new = self._parameters(self.candidate, new_levels, f"candidate: {method} {path}")
        for key in sorted(old.keys() | new.keys()):
            spelling = new[key]["name"] if key in new else old[key]["name"]
            where = f"parameter.{key[0]}.{spelling}"
            if key not in new:
                self.add(path, method, where, "parameter_removed", False)
                continue
            is_required = key[0] == "path" or new[key].get("required") is True
            was_required = key in old and (key[0] == "path" or old[key].get("required") is True)
            if is_required and not was_required:
                self.add(path, method, where, "required_parameter_added", True)
            if key not in old:
                if not is_required:
                    self.add(path, method, where, "optional_parameter_added", False)
                continue
            if was_required and not is_required:
                self.add(path, method, where, "parameter_became_optional", False)
            self.schema(
                path, method, where, True,
                [old[key].get("schema", _EMPTY)], [new[key].get("schema", _EMPTY)], set(),
            )

    def request_body(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        had, has = "requestBody" in old, "requestBody" in new
        before = _resolve(self.base, old.get("requestBody"), f"base: {method} {path} requestBody")
        after = _resolve(
            self.candidate, new.get("requestBody"), f"candidate: {method} {path} requestBody"
        )
        if not has:
            if had:
                self.add(path, method, "request", "request_body_removed", False)
            return
        now_required = after.get("required") is True
        if now_required and before.get("required") is not True:
            self.add(path, method, "request", "request_body_required", True)
        if not had:
            if not now_required:
                self.add(path, method, "request", "request_body_added", False)
                return
            # A newly mandatory body: every field it requires is newly required.
            for media, content in self._content(after, f"{method} {path} requestBody").items():
                self.schema(
                    path, method, f"request.{media}", True,
                    [_EMPTY], [content.get("schema", _EMPTY)], set(),
                )
            return
        self.content(path, method, "request", True, before, after)

    def responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        old_responses = self._responses(old, f"base: {method} {path}")
        new_responses = self._responses(new, f"candidate: {method} {path}")
        for status in sorted(old_responses.keys() | new_responses.keys()):
            where = f"response.{status}"
            if status not in new_responses:
                self.add(path, method, where, "response_removed", True)
            elif status not in old_responses:
                self.add(path, method, where, "response_added", False)
            else:
                what = f"{method} {path} {where}"
                self.content(
                    path, method, where, False,
                    _resolve(self.base, old_responses[status], f"base: {what}"),
                    _resolve(self.candidate, new_responses[status], f"candidate: {what}"),
                )

    @staticmethod
    def _responses(operation: Mapping, what: str) -> dict[str, object]:
        responses = _mapping(operation.get("responses"), f"{what}: 'responses'")
        return {
            str(status): response
            for status, response in responses.items()
            if not str(status).startswith("x-")
        }

    @staticmethod
    def _content(holder: Mapping, what: str) -> dict[str, Mapping]:
        content = _mapping(holder.get("content"), f"{what}: 'content'")
        return {
            media: _mapping(content[media], f"{what}: media type {media!r}")
            for media in sorted(content)
        }

    def content(
        self,
        path: str,
        method: str,
        where: str,
        request: bool,
        old: Mapping,
        new: Mapping,
    ) -> None:
        before = self._content(old, f"base: {method} {path} {where}")
        after = self._content(new, f"candidate: {method} {path} {where}")
        for media in sorted(before.keys() | after.keys()):
            location = f"{where}.{media}"
            if media not in after:
                self.add(path, method, location, "media_type_removed", True)
            elif media not in before:
                self.add(path, method, location, "media_type_added", False)
            else:
                self.schema(
                    path, method, location, request,
                    [before[media].get("schema", _EMPTY)],
                    [after[media].get("schema", _EMPTY)],
                    set(),
                )

    def schema(
        self,
        path: str,
        method: str,
        where: str,
        request: bool,
        old_nodes: list[object],
        new_nodes: list[object],
        ancestors: set[tuple[frozenset[int], frozenset[int]]],
    ) -> None:
        what = f"{method} {path} {where}"
        old = _Schema(self.base, old_nodes, f"base: {what}")
        new = _Schema(self.candidate, new_nodes, f"candidate: {what}")
        pair = (old.key, new.key)
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}

        self.enum(path, method, where, old.enum, new.enum)

        if request:
            old_required = old.required - old.flagged(self.base, "readOnly", what)
            new_required = new.required - new.flagged(self.candidate, "readOnly", what)
            for name in sorted(new_required - old_required):
                self.add(path, method, f"{where}.{name}", "required_property_added", True)
        for name in sorted(old.properties.keys() - new.properties.keys()):
            kind = "request_property_removed" if request else "response_property_removed"
            self.add(path, method, f"{where}.{name}", kind, not request)
        for name in sorted(new.properties.keys() - old.properties.keys()):
            if not request:
                self.add(path, method, f"{where}.{name}", "response_property_added", False)
            elif name not in new_required:
                self.add(path, method, f"{where}.{name}", "optional_property_added", False)

        children = [
            (f"{where}.{name}", old.properties[name], new.properties[name])
            for name in sorted(old.properties.keys() & new.properties.keys())
        ]
        children.append((f"{where}[]", old.items, new.items))
        children.append((f"{where}.*", old.additional, new.additional))
        for location, before, after in children:
            if before or after:
                self.schema(path, method, location, request, before, after, ancestors)

    def enum(
        self,
        path: str,
        method: str,
        where: str,
        old: dict[str, object] | None,
        new: dict[str, object] | None,
    ) -> None:
        if old is None:
            if new is not None:
                allowed = ", ".join(sorted(new))
                self.add(path, method, where, "enum_narrowed", True, f" to [{allowed}]")
            return
        if new is None:
            self.add(path, method, where, "enum_widened", False, " (enum removed)")
            return
        removed = ", ".join(sorted(old.keys() - new.keys()))
        added = ", ".join(sorted(new.keys() - old.keys()))
        if removed:
            self.add(path, method, where, "enum_narrowed", True, f" (removed [{removed}])")
        if added:
            self.add(path, method, where, "enum_widened", False, f" (added [{added}])")


def _sort_key(change: Change) -> tuple[str, int, str, str, str]:
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.paths()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
