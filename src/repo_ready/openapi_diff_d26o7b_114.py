"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document (both plain mappings, as returned by
:func:`json.loads`) and reports one :class:`ApiChange` per difference in:

* paths and HTTP methods (removed is breaking, added is not);
* parameters, identified by location (``in``) and name (a new required
  parameter, or an optional one becoming required, is breaking);
* request bodies (becoming required is breaking) and their media types;
* response status codes (removed is breaking, added is not) and media types;
* the schemas of parameters, request bodies and responses, recursively
  through ``properties`` and array ``items``.

Schema changes are judged by the direction data flows.  In a request a new
required field, an optional field becoming required, a changed ``type`` and
a narrowed ``enum`` break clients; new optional fields, removed fields and
widened enums do not.  In a response a removed property, a required property
becoming optional, a changed ``type`` and a widened ``enum`` break clients;
added properties and narrowed enums do not.

Local ``$ref`` pointers (``#/components/...``) are resolved against the
document that holds them; recursive schemas are compared once per pair of
references.

Each change has a ``target`` naming where it happened, for example
``parameter:query:limit``, ``request:application/json.address.city`` or
``response:200:application/json.items[].id``.  Changes are sorted by path,
method in :data:`HTTP_METHODS` order (path-level changes first), target and
kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_EMPTY: Mapping[str, Any] = {}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a change to a
    whole path.  ``target`` is ``""`` for path and method changes.
    """

    path: str
    method: str
    target: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents and the resulting gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Return the sorted changes from ``base`` to ``candidate``."""
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiff(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )


def _sort_key(change: ApiChange) -> tuple[str, int, str, str]:
    return (change.path, _METHOD_ORDER.get(change.method, -1), change.target, change.kind)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else _EMPTY


def _resolve(document: Mapping[str, Any], node: Any) -> tuple[Mapping[str, Any], str | None]:
    """Follow local ``$ref`` pointers; return the target and the last reference."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return _EMPTY, ref
        seen.add(ref)
        node = document
        for part in ref[2:].split("/"):
            node = _mapping(node).get(part.replace("~1", "/").replace("~0", "~"))
    return _mapping(node), ref


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def _emit(
        self, path: str, method: str, target: str, kind: str, breaking: bool, detail: str
    ) -> None:
        self.changes.append(ApiChange(path, method, target, kind, breaking, detail))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - cand_paths.keys():
            self._emit(path, "", "", "path_removed", True, f"path {path} was removed")
        for path in cand_paths.keys() - base_paths.keys():
            self._emit(path, "", "", "path_added", False, f"path {path} was added")
        for path in base_paths.keys() & cand_paths.keys():
            self._compare_path_item(
                path,
                _resolve(self.base, base_paths[path])[0],
                _resolve(self.candidate, cand_paths[path])[0],
            )

    def _compare_path_item(
        self, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]
    ) -> None:
        for method in HTTP_METHODS:
            if method in base_item and method not in cand_item:
                self._emit(path, method, "", "method_removed", True, f"{method.upper()} was removed")
            elif method in cand_item and method not in base_item:
                self._emit(path, method, "", "method_added", False, f"{method.upper()} was added")
            elif method in base_item:
                self._compare_operation(path, method, base_item, cand_item)

    def _compare_operation(
        self, path: str, method: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]
    ) -> None:
        base_op = _mapping(base_item[method])
        cand_op = _mapping(cand_item[method])
        self._compare_parameters(
            path,
            method,
            _parameters(self.base, base_item, base_op),
            _parameters(self.candidate, cand_item, cand_op),
        )

        base_body = _resolve(self.base, base_op.get("requestBody"))[0]
        cand_body = _resolve(self.candidate, cand_op.get("requestBody"))[0]
        if cand_body.get("required") is True and base_body.get("required") is not True:
            self._emit(
                path, method, "request", "request_body_became_required", True,
                "request body is now required",
            )
        self._compare_content(
            path, method, "request", base_body.get("content"), cand_body.get("content"), True
        )

        base_responses = {str(code): r for code, r in _mapping(base_op.get("responses")).items()}
        cand_responses = {str(code): r for code, r in _mapping(cand_op.get("responses")).items()}
        for code in base_responses.keys() - cand_responses.keys():
            self._emit(
                path, method, f"response:{code}", "response_removed", True,
                f"response {code} was removed",
            )
        for code in cand_responses.keys() - base_responses.keys():
            self._emit(
                path, method, f"response:{code}", "response_added", False,
                f"response {code} was added",
            )
        for code in base_responses.keys() & cand_responses.keys():
            self._compare_content(
                path,
                method,
                f"response:{code}",
                _resolve(self.base, base_responses[code])[0].get("content"),
                _resolve(self.candidate, cand_responses[code])[0].get("content"),
                False,
            )

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping[str, Any]],
        cand_params: dict[tuple[str, str], Mapping[str, Any]],
    ) -> None:
        for key in base_params.keys() - cand_params.keys():
            self._emit(
                path, method, _parameter_target(key), "parameter_removed", False,
                f"{key[0]} parameter {key[1]} was removed",
            )
        for key in cand_params.keys() - base_params.keys():
            required = _is_required(cand_params[key])
            self._emit(
                path, method, _parameter_target(key), "parameter_added", required,
                f"{'required' if required else 'optional'} {key[0]} parameter {key[1]} was added",
            )
        for key in base_params.keys() & cand_params.keys():
            target = _parameter_target(key)
            was_required = _is_required(base_params[key])
            now_required = _is_required(cand_params[key])
            if now_required and not was_required:
                self._emit(
                    path, method, target, "parameter_became_required", True,
                    f"{key[0]} parameter {key[1]} is now required",
                )
            elif was_required and not now_required:
                self._emit(
                    path, method, target, "parameter_became_optional", False,
                    f"{key[0]} parameter {key[1]} is now optional",
                )
            self._compare_schema(
                path,
                method,
                target,
                base_params[key].get("schema"),
                cand_params[key].get("schema"),
                True,
                frozenset(),
            )

    def _compare_content(
        self, path: str, method: str, prefix: str, base_content: Any, cand_content: Any,
        request: bool,
    ) -> None:
        base_media = _mapping(base_content)
        cand_media = _mapping(cand_content)
        for media in base_media.keys() - cand_media.keys():
            self._emit(
                path, method, f"{prefix}:{media}", "media_type_removed", True,
                f"{prefix} media type {media} was removed",
            )
        for media in cand_media.keys() - base_media.keys():
            self._emit(
                path, method, f"{prefix}:{media}", "media_type_added", False,
                f"{prefix} media type {media} was added",
            )
        for media in base_media.keys() & cand_media.keys():
            self._compare_schema(
                path,
                method,
                f"{prefix}:{media}",
                _mapping(base_media[media]).get("schema"),
                _mapping(cand_media[media]).get("schema"),
                request,
                frozenset(),
            )

    def _compare_schema(
        self,
        path: str,
        method: str,
        target: str,
        base_node: Any,
        cand_node: Any,
        request: bool,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        base_schema, base_ref = _resolve(self.base, base_node)
        cand_schema, cand_ref = _resolve(self.candidate, cand_node)
        if base_ref is not None and cand_ref is not None:
            if (base_ref, cand_ref) in seen:
                return
            seen = seen | {(base_ref, cand_ref)}

        base_type = base_schema.get("type")
        cand_type = cand_schema.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._emit(
                path, method, target, "type_changed", True,
                f"type changed from {base_type!r} to {cand_type!r}",
            )
            return

        self._compare_enum(path, method, target, base_schema, cand_schema, request)

        base_props = _mapping(base_schema.get("properties"))
        cand_props = _mapping(cand_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        cand_required = set(cand_schema.get("required") or ())
        for name in base_props.keys() - cand_props.keys():
            self._emit(
                path, method, f"{target}.{name}", "property_removed", not request,
                f"property {name} was removed",
            )
        for name in cand_props.keys() - base_props.keys():
            required = name in cand_required
            self._emit(
                path, method, f"{target}.{name}", "property_added", request and required,
                f"{'required' if required else 'optional'} property {name} was added",
            )
        for name in base_props.keys() & cand_props.keys():
            child = f"{target}.{name}"
            if name in cand_required and name not in base_required:
                self._emit(
                    path, method, child, "property_became_required", request,
                    f"property {name} is now required",
                )
            elif name in base_required and name not in cand_required:
                self._emit(
                    path, method, child, "property_became_optional", not request,
                    f"property {name} is now optional",
                )
            self._compare_schema(
                path, method, child, base_props[name], cand_props[name], request, seen
            )

        if "items" in base_schema and "items" in cand_schema:
            self._compare_schema(
                path, method, f"{target}[]", base_schema["items"], cand_schema["items"],
                request, seen,
            )

    def _compare_enum(
        self,
        path: str,
        method: str,
        target: str,
        base_schema: Mapping[str, Any],
        cand_schema: Mapping[str, Any],
        request: bool,
    ) -> None:
        base_enum = base_schema.get("enum")
        cand_enum = cand_schema.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if cand_enum is not None and (
            base_enum is None or any(value not in cand_enum for value in base_enum)
        ):
            removed = "any value" if base_enum is None else _values(
                [value for value in base_enum if value not in cand_enum]
            )
            self._emit(
                path, method, target, "enum_narrowed", request, f"enum no longer accepts {removed}"
            )
        if base_enum is not None and (
            cand_enum is None or any(value not in base_enum for value in cand_enum)
        ):
            added = "any value" if cand_enum is None else _values(
                [value for value in cand_enum if value not in base_enum]
            )
            self._emit(
                path, method, target, "enum_widened", not request, f"enum now allows {added}"
            )


def _parameters(
    document: Mapping[str, Any], item: Mapping[str, Any], operation: Mapping[str, Any]
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Path-level parameters overridden by the operation's, keyed by (in, name)."""
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
        param = _resolve(document, raw)[0]
        if "name" in param and "in" in param:
            params[(str(param["in"]), str(param["name"]))] = param
    return params


def _is_required(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _parameter_target(key: tuple[str, str]) -> str:
    return f"parameter:{key[0]}:{key[1]}"


def _values(values: list[Any]) -> str:
    return ", ".join(repr(value) for value in values)
