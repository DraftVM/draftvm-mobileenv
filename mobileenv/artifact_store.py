"""Where an episode's artifacts go: the bundle's own folder, or an S3 bucket. A store answers each put with the URI
the trajectory rows point at.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

class ArtifactStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> str: ...


def _check_key(key: str) -> str:
    parts = key.split("/")
    if not key or key.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"artifact key {key!r} is not a plain relative path")
    return key


class LocalArtifactStore:
    """Artifacts under <bundle>/artifacts/, named by URIs relative to the bundle so it can be moved whole."""

    def __init__(self, bundle: Path | str):
        self.bundle = Path(bundle)

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        rel = Path("artifacts") / _check_key(key)
        path = self.bundle / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return rel.as_posix()


class S3ArtifactStore:
    """Artifacts in a bucket under prefix; credentials come from the AWS SDK's own chain, never from here."""

    def __init__(self, bucket: str, prefix: str = "", client: Any = None):
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
            raise ValueError(f"not an S3 bucket name: {bucket!r}")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is None:
            import boto3  # an optional dependency: only an S3 bundle needs it

            client = boto3.client("s3")
        self.client = client

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        full = "/".join(p for p in (self.prefix, _check_key(key)) if p)
        self.client.put_object(Bucket=self.bucket, Key=full, Body=data, ContentType=content_type)
        return f"s3://{self.bucket}/{full}"


def store_for(target: str, bundle: Path) -> ArtifactStore:
    """`local` (the bundle's own folder) or `s3://bucket/prefix`."""
    if target in ("", "local"):
        return LocalArtifactStore(bundle)
    m = re.fullmatch(r"s3://([^/]+)/?(.*)", target)
    if not m:
        raise ValueError("artifacts: local or s3://bucket/prefix")
    return S3ArtifactStore(m.group(1), m.group(2))
