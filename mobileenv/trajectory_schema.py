"""draftvm.rl.trajectory.v1's one schema file (schemas/trajectory_v1.json) read two ways, as a JSON Schema check and as
the Parquet file's Arrow schema, the canonical JSON whose SHA-256 names a replay manifest on any host, and the
accessibility tree as both exports write it.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from redaction import redact

HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "schemas" / "trajectory_v1.json"
SCHEMA_VERSION = "draftvm.rl.trajectory.v1"


# ---------------------------------------------------------------------------------------------------------------------
# Canonical JSON and the replay manifest's hash


def canonical_json(obj: Any) -> str:
    """Sorted keys, no spaces, UTF-8 kept: the same value is the same text on any host and any Python."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def json_lines(text: str) -> list[Any]:
    """JSON Lines read back. Never str.splitlines(): it also breaks at a U+2028, which a label can hold."""
    return [json.loads(line) for line in text.split("\n") if line]


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


_redact = functools.lru_cache(maxsize=4096)(redact)  # a screen's labels repeat in every tree


def redact_tree(tree: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The tree with each label, value and id through redact(), and no value at all from a password field."""
    out = []
    for e in tree:
        e = {**e, **{k: _redact(str(e.get(k, ""))) for k in ("id", "label", "value")}}
        if "Secure" in str(e.get("role", "")):
            e["value"] = ""
        out.append(e)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The schema: one file for the JSON Schema check and the Arrow schema


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


_ARROW = {"string": "string", "int64": "int64", "float64": "float64", "bool": "bool_"}


def arrow_schema(schema: Mapping[str, Any] | None = None):
    """The Parquet schema, field for field from the JSON Schema's x-arrow, in its order; required fields not nullable."""
    import pyarrow as pa

    schema = schema or load_schema()
    required = set(schema["required"])
    fields = []
    for name, spec in schema["properties"].items():
        fields.append(pa.field(name, getattr(pa, _ARROW[spec["x-arrow"]])(), nullable=name not in required))
    return pa.schema(fields, metadata={b"schema_version": SCHEMA_VERSION.encode()})


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list,
          "null": type(None)}


def validate(value: Any, schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """The errors of value against the JSON Schema subset this repo's schemas use: type (and unions), const, enum,
    required, properties with additionalProperties false, minimum, maximum, minLength, pattern. [] is valid."""
    errs: list[str] = []
    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: must be one of {schema['enum']}")
    types = schema.get("type")
    if types is not None:
        names = types if isinstance(types, list) else [types]
        ok = any(isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
                 for t in names)
        if not ok:
            return errs + [f"{path}: must be {' or '.join(names)}, not {type(value).__name__}"]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            errs.append(f"{path}: must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: above {schema['maximum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errs.append(f"{path}: shorter than {schema['minLength']}")
        if "pattern" in schema:
            pat = schema["pattern"][:-1] + r"\Z" if schema["pattern"].endswith("$") else schema["pattern"]
            if not re.search(pat, value):
                errs.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}: missing {k}")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                errs.extend(validate(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unknown field {k}")
    return errs
